import os
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Generator
from dataclasses import dataclass

from .base import BaseLLM, LLMResponse


try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class LocalLLM(BaseLLM):
    def __init__(
        self,
        model_path: str,
        model_type: str = "llama_cpp",
        context_window: int = 4096,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
        n_threads: int = 4,
        use_gpu: bool = True,
        gpu_layers: int = -1,
        **kwargs,
    ):
        self.model_path = model_path
        self.model_type = model_type.lower()
        self._context_window = context_window
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._top_k = top_k
        self._repeat_penalty = repeat_penalty
        self._n_threads = n_threads
        self._use_gpu = use_gpu
        self._gpu_layers = gpu_layers
        self.kwargs = kwargs
        
        self._model: Optional[Any] = None
        self._tokenizer: Optional[Any] = None
        self._model_name: str = Path(model_path).stem
        
        self._initialize_model()
    
    def _initialize_model(self):
        if self.model_type == "llama_cpp":
            if not LLAMA_CPP_AVAILABLE:
                raise ImportError(
                    "llama-cpp-python is not installed. Install with: "
                    "pip install llama-cpp-python"
                )
            self._init_llama_cpp()
        elif self.model_type == "huggingface" or self.model_type == "transformers":
            if not TRANSFORMERS_AVAILABLE:
                raise ImportError(
                    "transformers is not installed. Install with: "
                    "pip install transformers torch"
                )
            self._init_huggingface()
        else:
            raise ValueError(
                f"Unsupported model type: {self.model_type}. "
                f"Supported types: llama_cpp, huggingface"
            )
    
    def _init_llama_cpp(self):
        model_kwargs = {
            "model_path": self.model_path,
            "n_ctx": self._context_window,
            "n_threads": self._n_threads,
            "verbose": False,
        }
        
        if self._use_gpu and self._gpu_layers != 0:
            model_kwargs["n_gpu_layers"] = self._gpu_layers
        
        self._model = Llama(**model_kwargs)
    
    def _init_huggingface(self):
        device = "cuda" if self._use_gpu and torch.cuda.is_available() else "cpu"
        
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        
        model_kwargs = {}
        if self._use_gpu and torch.cuda.is_available():
            model_kwargs["device_map"] = "auto"
        
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            **model_kwargs,
        )
        
        if device == "cuda" and "device_map" not in model_kwargs:
            self._model = self._model.to(device)
        
        self._model.eval()
    
    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs,
    ) -> LLMResponse:
        max_tokens = max_tokens or self._max_tokens
        temperature = temperature if temperature is not None else self._temperature
        
        if self.model_type == "llama_cpp":
            return self._generate_llama_cpp(prompt, max_tokens, temperature, **kwargs)
        else:
            return self._generate_huggingface(prompt, max_tokens, temperature, **kwargs)
    
    def _generate_llama_cpp(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        **kwargs,
    ) -> LLMResponse:
        output = self._model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=self._top_p,
            top_k=self._top_k,
            repeat_penalty=self._repeat_penalty,
            echo=False,
            **kwargs,
        )
        
        text = output["choices"][0]["text"]
        usage = output.get("usage", {})
        
        return LLMResponse(
            text=text,
            model=self._model_name,
            tokens_used=usage.get("total_tokens", 0),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            finish_reason=output["choices"][0].get("finish_reason"),
        )
    
    def _generate_huggingface(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        **kwargs,
    ) -> LLMResponse:
        device = "cuda" if self._use_gpu and torch.cuda.is_available() else "cpu"
        
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self._context_window - max_tokens,
        )
        
        if device == "cuda":
            inputs = {k: v.to(device) for k, v in inputs.items()}
        
        prompt_tokens = inputs["input_ids"].shape[1]
        
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=self._top_p,
                top_k=self._top_k,
                repetition_penalty=self._repeat_penalty,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
                **kwargs,
            )
        
        completion_tokens = outputs.shape[1] - prompt_tokens
        
        generated_text = self._tokenizer.decode(
            outputs[0][prompt_tokens:],
            skip_special_tokens=True,
        )
        
        return LLMResponse(
            text=generated_text,
            model=self._model_name,
            tokens_used=prompt_tokens + completion_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    
    def generate_stream(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs,
    ) -> Generator[str, None, None]:
        max_tokens = max_tokens or self._max_tokens
        temperature = temperature if temperature is not None else self._temperature
        
        if self.model_type == "llama_cpp":
            yield from self._stream_llama_cpp(prompt, max_tokens, temperature, **kwargs)
        else:
            yield from self._stream_huggingface(prompt, max_tokens, temperature, **kwargs)
    
    def _stream_llama_cpp(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        **kwargs,
    ) -> Generator[str, None, None]:
        for output in self._model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=self._top_p,
            top_k=self._top_k,
            repeat_penalty=self._repeat_penalty,
            echo=False,
            stream=True,
            **kwargs,
        ):
            if "choices" in output and len(output["choices"]) > 0:
                delta = output["choices"][0].get("delta", {})
                text = delta.get("text", "")
                if text:
                    yield text
    
    def _stream_huggingface(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        **kwargs,
    ) -> Generator[str, None, None]:
        from transformers import TextIteratorStreamer
        import threading
        
        device = "cuda" if self._use_gpu and torch.cuda.is_available() else "cpu"
        
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self._context_window - max_tokens,
        )
        
        if device == "cuda":
            inputs = {k: v.to(device) for k, v in inputs.items()}
        
        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        
        generation_kwargs = {
            **inputs,
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "top_p": self._top_p,
            "top_k": self._top_k,
            "repetition_penalty": self._repeat_penalty,
            "do_sample": temperature > 0,
            "pad_token_id": self._tokenizer.eos_token_id,
            "streamer": streamer,
            **kwargs,
        }
        
        thread = threading.Thread(target=self._model.generate, kwargs=generation_kwargs)
        thread.start()
        
        for text in streamer:
            if text:
                yield text
        
        thread.join()
    
    def get_token_count(self, text: str) -> int:
        if self.model_type == "llama_cpp":
            return len(self._model.tokenize(text.encode("utf-8")))
        elif self._tokenizer is not None:
            return len(self._tokenizer.encode(text))
        else:
            return len(text) // 4
    
    @property
    def model_name(self) -> str:
        return self._model_name
    
    @property
    def context_window(self) -> int:
        return self._context_window
    
    @property
    def available_models(self) -> List[str]:
        return [
            "llama-2-7b",
            "llama-2-13b",
            "llama-3-8b",
            "mistral-7b",
            "qwen-7b",
            "yi-7b",
        ]
