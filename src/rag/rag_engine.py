import time
import uuid
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Generator
from dataclasses import dataclass, field

from .base import VectorDocument, SearchResult, BaseVectorStore
from .embedding import EmbeddingEngine
from ..parsers.base import Document, TextChunk
from ..parsers.pdf_parser import PDFParser
from ..parsers.image_parser import ImageParser
from ..ocr.ocr_engine import OCREngine


@dataclass
class RAGResponse:
    answer: str
    sources: List[VectorDocument]
    query: str
    response_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
            "query": self.query,
            "response_time": self.response_time,
            "metadata": self.metadata,
        }


class RAGEngine:
    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedding_engine: Optional[EmbeddingEngine] = None,
        llm_service: Optional[Any] = None,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        top_k: int = 5,
        rerank_top_k: int = 3,
        **kwargs,
    ):
        self.vector_store = vector_store
        self.embedding_engine = embedding_engine or EmbeddingEngine()
        self.llm_service = llm_service
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k
        self.kwargs = kwargs
        
        self._pdf_parser: Optional[PDFParser] = None
        self._image_parser: Optional[ImageParser] = None
        self._ocr_engine: Optional[OCREngine] = None
    
    def add_document(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> List[str]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_ext = path.suffix.lower()
        
        document = None
        
        if file_ext == ".pdf":
            if self._pdf_parser is None:
                self._pdf_parser = PDFParser(
                    use_ocr=True,
                    ocr_engine=self._get_ocr_engine(),
                )
            document = self._pdf_parser.parse(file_path, **kwargs)
        elif file_ext in [".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"]:
            if self._image_parser is None:
                self._image_parser = ImageParser(
                    use_ocr=True,
                    ocr_engine=self._get_ocr_engine(),
                )
            document = self._image_parser.parse(file_path, **kwargs)
        else:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            document = Document(
                file_path=file_path,
                file_name=path.name,
                file_type=file_ext,
                file_size=path.stat().st_size,
                num_pages=1,
            )
            
            from ..parsers.base import Page
            page = Page(page_number=1, text=content)
            document.pages.append(page)
        
        return self._add_document_to_index(document, metadata)
    
    def add_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        doc_id: Optional[str] = None,
    ) -> List[str]:
        chunks = self._split_text(text)
        
        base_metadata = metadata or {}
        
        vector_docs = []
        for i, chunk in enumerate(chunks):
            chunk_metadata = base_metadata.copy()
            chunk_metadata["chunk_index"] = i
            chunk_metadata["total_chunks"] = len(chunks)
            
            if doc_id:
                chunk_id = f"{doc_id}_{i}"
            else:
                chunk_id = str(uuid.uuid4())
            
            vector_doc = VectorDocument(
                id=chunk_id,
                text=chunk,
                metadata=chunk_metadata,
            )
            vector_docs.append(vector_doc)
        
        embeddings = self.embedding_engine.encode([v.text for v in vector_docs])
        for i, vec_doc in enumerate(vector_docs):
            vec_doc.vector = embeddings[i]
        
        return self.vector_store.add_documents(vector_docs, embeddings)
    
    def _add_document_to_index(
        self,
        document: Document,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        chunks = document.get_chunks(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        
        if not chunks:
            return []
        
        base_metadata = metadata or {}
        base_metadata["file_name"] = document.file_name
        base_metadata["file_path"] = document.file_path
        base_metadata["file_type"] = document.file_type
        if document.title:
            base_metadata["title"] = document.title
        
        vector_docs = []
        for i, chunk in enumerate(chunks):
            chunk_metadata = base_metadata.copy()
            chunk_metadata["chunk_index"] = i
            chunk_metadata["total_chunks"] = len(chunks)
            if chunk.page_number:
                chunk_metadata["page_number"] = chunk.page_number
            
            chunk_id = f"{document.file_name}_{i}"
            
            vector_doc = VectorDocument(
                id=chunk_id,
                text=chunk.text,
                metadata=chunk_metadata,
            )
            vector_docs.append(vector_doc)
        
        embeddings = self.embedding_engine.encode([v.text for v in vector_docs])
        for i, vec_doc in enumerate(vector_docs):
            vec_doc.vector = embeddings[i]
        
        return self.vector_store.add_documents(vector_docs, embeddings)
    
    def _split_text(self, text: str) -> List[str]:
        if not text or len(text.strip()) == 0:
            return []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            
            if end < len(text):
                last_period = text.rfind(".", start, end)
                last_newline = text.rfind("\n", start, end)
                if last_period > start + self.chunk_size // 2:
                    end = last_period + 1
                elif last_newline > start + self.chunk_size // 2:
                    end = last_newline + 1
            
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(chunk_text)
            
            start = end - self.chunk_overlap
            if start < 0:
                start = 0
            if start >= len(text) - 1:
                break
        
        return chunks
    
    def _get_ocr_engine(self) -> OCREngine:
        if self._ocr_engine is None:
            self._ocr_engine = OCREngine()
        return self._ocr_engine
    
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> SearchResult:
        k = top_k or self.top_k
        
        query_embedding = self.embedding_engine.encode_query(query)
        
        result = self.vector_store.search(
            query_embedding,
            top_k=k,
            filter_metadata=filter_metadata,
        )
        
        return result
    
    def query(
        self,
        query: str,
        top_k: Optional[int] = None,
        rerank: bool = True,
        stream: bool = False,
        **kwargs,
    ) -> Union[RAGResponse, Generator[str, None, None]]:
        start_time = time.time()
        
        search_result = self.search(query, top_k=top_k)
        sources = search_result.documents
        
        if rerank and len(sources) > self.rerank_top_k:
            sources = sources[:self.rerank_top_k]
        
        context = self._build_context(sources)
        
        if self.llm_service:
            prompt = self._build_prompt(query, context)
            
            if stream:
                return self._stream_llm_response(prompt, sources, query, start_time)
            else:
                answer = self.llm_service.generate(prompt, **kwargs)
        else:
            answer = self._generate_fallback_answer(query, sources)
        
        response_time = time.time() - start_time
        
        return RAGResponse(
            answer=answer,
            sources=sources,
            query=query,
            response_time=response_time,
            metadata={
                "num_sources": len(sources),
                "context_length": len(context),
            },
        )
    
    def _build_context(self, sources: List[VectorDocument]) -> str:
        context_parts = []
        
        for i, source in enumerate(sources):
            metadata_str = ""
            if source.metadata:
                metadata_parts = []
                if "page_number" in source.metadata:
                    metadata_parts.append(f"第 {source.metadata['page_number']} 页")
                if "file_name" in source.metadata:
                    metadata_parts.append(source.metadata["file_name"])
                if metadata_parts:
                    metadata_str = f" ({', '.join(metadata_parts)})"
            
            context_parts.append(
                f"[来源 {i + 1}{metadata_str}]\n{source.text}"
            )
        
        return "\n\n---\n\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:
        prompt = f"""请基于以下提供的上下文信息回答用户的问题。如果上下文信息中没有答案，请如实回答"我无法根据提供的信息回答这个问题"。

上下文信息：
{context}

用户问题：{query}

回答："""
        
        return prompt
    
    def _generate_fallback_answer(self, query: str, sources: List[VectorDocument]) -> str:
        if not sources:
            return "未找到相关信息。请先添加文档到知识库。"
        
        answer_parts = [f"找到 {len(sources)} 个相关段落：\n"]
        
        for i, source in enumerate(sources[:3]):
            preview = source.text[:200] + "..." if len(source.text) > 200 else source.text
            metadata_str = ""
            if source.metadata.get("page_number"):
                metadata_str = f" (第 {source.metadata['page_number']} 页)"
            answer_parts.append(f"\n{i + 1}. {preview}{metadata_str}")
        
        return "\n".join(answer_parts)
    
    def _stream_llm_response(
        self,
        prompt: str,
        sources: List[VectorDocument],
        query: str,
        start_time: float,
    ) -> Generator[str, None, None]:
        if not self.llm_service or not hasattr(self.llm_service, "generate_stream"):
            response = self.query(query, stream=False)
            yield response.answer
            return
        
        full_response = ""
        for chunk in self.llm_service.generate_stream(prompt):
            full_response += chunk
            yield chunk
        
        response_time = time.time() - start_time
    
    def get_document_count(self) -> int:
        return self.vector_store.count()
    
    def clear_documents(self) -> None:
        self.vector_store.clear()
    
    def save_index(self, path: str) -> None:
        self.vector_store.save(path)
    
    def load_index(self, path: str) -> None:
        self.vector_store.load(path)
