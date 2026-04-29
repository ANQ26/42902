import re
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass, field

from ..parsers.base import Document, Page
from ..parsers.pdf_parser import PDFParser


try:
    from sumy.parsers.plaintext import PlaintextParser
    from sumy.nlp.tokenizers import Tokenizer
    from sumy.summarizers.lsa import LsaSummarizer
    from sumy.summarizers.luhn import LuhnSummarizer
    from sumy.summarizers.lex_rank import LexRankSummarizer
    SUMY_AVAILABLE = True
except ImportError:
    SUMY_AVAILABLE = False


@dataclass
class SummaryResult:
    summary: str
    original_text: str
    sentences: List[str] = field(default_factory=list)
    key_points: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": self.summary,
            "original_text_length": len(self.original_text),
            "summary_length": len(self.summary),
            "sentences": self.sentences,
            "key_points": self.key_points,
            "metadata": self.metadata,
        }


class DocumentSummarizer:
    SUMMARIZATION_METHODS = ["lsa", "luhn", "lexrank", "extractive"]
    
    def __init__(
        self,
        method: str = "lsa",
        language: str = "chinese",
        llm_service: Optional[Any] = None,
        **kwargs,
    ):
        self.method = method.lower()
        self.language = language
        self.llm_service = llm_service
        self.kwargs = kwargs
        
        self._tokenizer: Optional[Any] = None
        self._summarizer: Optional[Any] = None
    
    def summarize(
        self,
        input_data: Union[str, Path, Document],
        max_sentences: int = 5,
        max_length: Optional[int] = None,
        **kwargs,
    ) -> SummaryResult:
        if isinstance(input_data, (str, Path)):
            document = self._load_document(input_data)
        else:
            document = input_data
        
        full_text = document.full_text
        
        if not full_text or len(full_text.strip()) == 0:
            return SummaryResult(
                summary="",
                original_text="",
                metadata={"error": "No text content found"},
            )
        
        if self.llm_service:
            return self._summarize_with_llm(full_text, max_sentences, max_length, **kwargs)
        
        if SUMY_AVAILABLE:
            return self._summarize_with_sumy(full_text, max_sentences, max_length)
        
        return self._summarize_extractive(full_text, max_sentences, max_length)
    
    def _load_document(self, file_path: Union[str, Path]) -> Document:
        path = Path(file_path)
        file_ext = path.suffix.lower()
        
        if file_ext == ".pdf":
            parser = PDFParser()
            return parser.parse(str(path))
        else:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            
            document = Document(
                file_path=str(path),
                file_name=path.name,
                file_type=file_ext,
                file_size=path.stat().st_size,
                num_pages=1,
            )
            
            from ..parsers.base import Page
            page = Page(page_number=1, text=content)
            document.pages.append(page)
            
            return document
    
    def _summarize_with_sumy(
        self,
        text: str,
        max_sentences: int,
        max_length: Optional[int],
    ) -> SummaryResult:
        parser = PlaintextParser.from_string(text, Tokenizer(self.language))
        
        if self.method == "lsa":
            self._summarizer = LsaSummarizer()
        elif self.method == "luhn":
            self._summarizer = LuhnSummarizer()
        elif self.method == "lexrank":
            self._summarizer = LexRankSummarizer()
        else:
            self._summarizer = LsaSummarizer()
        
        sentences = self._summarizer(parser.document, max_sentences)
        summary_sentences = [str(sentence) for sentence in sentences]
        summary = " ".join(summary_sentences)
        
        if max_length and len(summary) > max_length:
            summary = summary[:max_length] + "..."
        
        key_points = self._extract_key_points(text, summary_sentences)
        
        return SummaryResult(
            summary=summary,
            original_text=text,
            sentences=summary_sentences,
            key_points=key_points,
            metadata={
                "method": self.method,
                "language": self.language,
                "num_sentences": len(summary_sentences),
            },
        )
    
    def _summarize_extractive(
        self,
        text: str,
        max_sentences: int,
        max_length: Optional[int],
    ) -> SummaryResult:
        sentences = self._split_sentences(text)
        
        if len(sentences) <= max_sentences:
            summary = " ".join(sentences)
            return SummaryResult(
                summary=summary,
                original_text=text,
                sentences=sentences,
                key_points=sentences[:max_sentences],
                metadata={"method": "extractive"},
            )
        
        sentence_scores = {}
        word_freq = self._calculate_word_frequency(text)
        
        for i, sentence in enumerate(sentences):
            score = 0
            words = sentence.lower().split()
            for word in words:
                if word in word_freq:
                    score += word_freq[word]
            
            if i < 3:
                score *= 1.2
            if i > len(sentences) - 3:
                score *= 1.1
            
            sentence_scores[i] = score
        
        sorted_indices = sorted(sentence_scores.keys(), key=lambda k: sentence_scores[k], reverse=True)
        top_indices = sorted(sorted_indices[:max_sentences])
        
        summary_sentences = [sentences[i] for i in top_indices]
        summary = " ".join(summary_sentences)
        
        if max_length and len(summary) > max_length:
            summary = summary[:max_length] + "..."
        
        key_points = self._extract_key_points(text, summary_sentences)
        
        return SummaryResult(
            summary=summary,
            original_text=text,
            sentences=summary_sentences,
            key_points=key_points,
            metadata={
                "method": "extractive",
                "language": self.language,
                "num_sentences": len(summary_sentences),
            },
        )
    
    def _summarize_with_llm(
        self,
        text: str,
        max_sentences: int,
        max_length: Optional[int],
        **kwargs,
    ) -> SummaryResult:
        max_length = max_length or 1000
        
        text_preview = text[:8000] if len(text) > 8000 else text
        
        prompt = f"""请为以下文本生成一个简洁的摘要，要求不超过 {max_sentences} 句话，字数控制在 {max_length} 字以内。

原文：
{text_preview}

摘要："""
        
        response = self.llm_service.generate(prompt, max_tokens=max_length, **kwargs)
        
        summary = response.text.strip()
        
        key_points = self._extract_key_points(text, [summary])
        
        return SummaryResult(
            summary=summary,
            original_text=text,
            sentences=self._split_sentences(summary),
            key_points=key_points,
            metadata={
                "method": "llm",
                "model": response.model,
                "tokens_used": response.tokens_used,
            },
        )
    
    def _split_sentences(self, text: str) -> List[str]:
        text = text.replace("\n", " ")
        
        sentences = re.split(r'(?<=[。！？.!?])\s*', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def _calculate_word_frequency(self, text: str) -> Dict[str, float]:
        import collections
        
        words = text.lower().split()
        word_freq = collections.Counter(words)
        
        max_freq = max(word_freq.values()) if word_freq else 1
        
        return {word: freq / max_freq for word, freq in word_freq.items()}
    
    def _extract_key_points(self, text: str, summary_sentences: List[str]) -> List[str]:
        key_points = []
        
        numbers = re.findall(r'\d+(?:\.\d+)?(?:%|％)?', text)
        if numbers:
            unique_numbers = list(set(numbers))
            if len(unique_numbers) > 0:
                key_points.append(f"包含关键数字: {', '.join(unique_numbers[:5])}")
        
        quoted = re.findall(r'"([^"]*)"', text)
        if quoted:
            unique_quoted = list(set(quoted))
            if len(unique_quoted) > 0:
                key_points.append(f"包含引用内容: {unique_quoted[0][:50]}...")
        
        return key_points
    
    def summarize_by_section(
        self,
        document: Document,
        **kwargs,
    ) -> Dict[str, SummaryResult]:
        results = {}
        
        for i, page in enumerate(document.pages):
            if page.text and len(page.text.strip()) > 0:
                summary = self.summarize(
                    Document(
                        file_path=document.file_path,
                        file_name=document.file_name,
                        file_type=document.file_type,
                        file_size=document.file_size,
                        num_pages=1,
                        pages=[page],
                    ),
                    **kwargs,
                )
                results[f"page_{i + 1}"] = summary
        
        return results
