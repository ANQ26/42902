from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union
from pathlib import Path
import numpy as np


@dataclass
class VectorDocument:
    id: str
    text: str
    vector: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "vector": self.vector.tolist() if self.vector is not None else None,
            "metadata": self.metadata,
            "score": self.score,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VectorDocument":
        vector = np.array(data["vector"]) if data.get("vector") is not None else None
        return cls(
            id=data["id"],
            text=data["text"],
            vector=vector,
            metadata=data.get("metadata", {}),
            score=data.get("score"),
        )


@dataclass
class SearchResult:
    documents: List[VectorDocument]
    query: str
    search_time: float = 0.0
    total_count: int = 0
    
    @property
    def best_match(self) -> Optional[VectorDocument]:
        return self.documents[0] if self.documents else None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "documents": [doc.to_dict() for doc in self.documents],
            "query": self.query,
            "search_time": self.search_time,
            "total_count": self.total_count,
        }


class BaseVectorStore(ABC):
    @abstractmethod
    def add_documents(
        self,
        documents: List[VectorDocument],
        embeddings: Optional[List[np.ndarray]] = None,
    ) -> List[str]:
        pass
    
    @abstractmethod
    def search(
        self,
        query: Union[str, np.ndarray],
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> SearchResult:
        pass
    
    @abstractmethod
    def get_document(self, doc_id: str) -> Optional[VectorDocument]:
        pass
    
    @abstractmethod
    def delete_document(self, doc_id: str) -> bool:
        pass
    
    @abstractmethod
    def update_document(self, doc_id: str, document: VectorDocument) -> bool:
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        pass
    
    @abstractmethod
    def count(self) -> int:
        pass
    
    @abstractmethod
    def clear(self) -> None:
        pass
