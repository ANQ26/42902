import os
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
import numpy as np


try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class EmbeddingEngine:
    SUPPORTED_MODELS = [
        "BAAI/bge-small-zh-v1.5",
        "BAAI/bge-base-zh-v1.5",
        "BAAI/bge-large-zh-v1.5",
        "all-MiniLM-L6-v2",
        "all-mpnet-base-v2",
        "paraphrase-multilingual-MiniLM-L12-v2",
        "text2vec-base-chinese",
    ]
    
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        model_path: Optional[str] = None,
        device: str = "auto",
        normalize_embeddings: bool = True,
        **kwargs,
    ):
        self.model_name = model_name
        self.model_path = model_path
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self.kwargs = kwargs
        
        self._model: Optional[Any] = None
        self._tokenizer: Optional[Any] = None
        self._dimension: Optional[int] = None
        
        self._initialize_engine()
    
    def _initialize_engine(self):
        if self.device == "auto":
            self.device = "cuda" if self._has_cuda() else "cpu"
        
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self._init_sentence_transformers()
        elif TRANSFORMERS_AVAILABLE:
            self._init_transformers()
        else:
            raise ImportError(
                "Embedding requires either sentence-transformers or transformers. "
                "Install with: pip install sentence-transformers transformers torch"
            )
    
    def _has_cuda(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False
    
    def _init_sentence_transformers(self):
        model_path = self.model_path or self.model_name
        
        self._model = SentenceTransformer(
            model_path,
            device=self.device,
        )
        
        sample_embedding = self._model.encode(["test"])
        self._dimension = sample_embedding.shape[1]
    
    def _init_transformers(self):
        model_path = self.model_path or self.model_name
        
        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._model = AutoModel.from_pretrained(model_path)
        
        if self.device == "cuda":
            self._model = self._model.to("cuda")
        
        self._model.eval()
        
        with torch.no_grad():
            inputs = self._tokenizer(
                ["test"],
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            if self.device == "cuda":
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            outputs = self._model(**inputs)
            sample_embedding = self._mean_pooling(outputs, inputs["attention_mask"])
            self._dimension = sample_embedding.shape[1]
    
    def _mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress: bool = False,
        **kwargs,
    ) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        
        if SENTENCE_TRANSFORMERS_AVAILABLE and isinstance(self._model, SentenceTransformer):
            embeddings = self._model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=self.normalize_embeddings,
                **kwargs,
            )
        else:
            embeddings = self._encode_with_transformers(texts, batch_size)
        
        if isinstance(embeddings, list):
            embeddings = np.array(embeddings)
        
        return embeddings
    
    def _encode_with_transformers(self, texts: List[str], batch_size: int) -> np.ndarray:
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            inputs = self._tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512,
            )
            
            if self.device == "cuda":
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self._model(**inputs)
                embeddings = self._mean_pooling(outputs, inputs["attention_mask"])
                
                if self.normalize_embeddings:
                    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                
                embeddings = embeddings.cpu().numpy()
                all_embeddings.append(embeddings)
        
        return np.vstack(all_embeddings)
    
    def encode_query(
        self,
        query: str,
        **kwargs,
    ) -> np.ndarray:
        if self.model_name.startswith("BAAI/bge"):
            query = f"为这个句子生成表示以用于检索相关文章：{query}"
        
        return self.encode(query, **kwargs)
    
    @property
    def dimension(self) -> int:
        return self._dimension
    
    @property
    def available_models(self) -> List[str]:
        return self.SUPPORTED_MODELS
