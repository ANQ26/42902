import time
import json
import uuid
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass, field, asdict

import numpy as np

from .base import BaseVectorStore, VectorDocument, SearchResult


try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class FAISSStore(BaseVectorStore):
    INDEX_TYPES = {
        "Flat": "IndexFlat",
        "L2": "IndexFlatL2",
        "IP": "IndexFlatIP",
        "IVFFlat": "IndexIVFFlat",
        "IVFPQ": "IndexIVFPQ",
        "HNSWFlat": "IndexHNSWFlat",
    }
    
    def __init__(
        self,
        dimension: int = 512,
        index_type: str = "L2",
        nlist: int = 100,
        nprobe: int = 10,
        m: int = 16,
        nbits: int = 8,
        store_path: Optional[str] = None,
        **kwargs,
    ):
        if not FAISS_AVAILABLE:
            raise ImportError(
                "FAISS is not installed. Install with: "
                "pip install faiss-cpu (for CPU) or "
                "pip install faiss-gpu (for GPU)"
            )
        
        self.dimension = dimension
        self.index_type = index_type
        self.nlist = nlist
        self.nprobe = nprobe
        self.m = m
        self.nbits = nbits
        self.store_path = store_path
        self.kwargs = kwargs
        
        self._index: Optional[Any] = None
        self._documents: Dict[str, VectorDocument] = {}
        self._id_to_idx: Dict[str, int] = {}
        self._idx_to_id: Dict[int, str] = {}
        self._next_idx: int = 0
        
        self._create_index()
        
        if store_path and Path(store_path).exists():
            self.load(store_path)
    
    def _create_index(self):
        if self.index_type == "Flat" or self.index_type == "L2":
            self._index = faiss.IndexFlatL2(self.dimension)
        elif self.index_type == "IP":
            self._index = faiss.IndexFlatIP(self.dimension)
        elif self.index_type == "IVFFlat":
            quantizer = faiss.IndexFlatL2(self.dimension)
            self._index = faiss.IndexIVFFlat(quantizer, self.dimension, self.nlist)
            self._index.nprobe = self.nprobe
        elif self.index_type == "IVFPQ":
            quantizer = faiss.IndexFlatL2(self.dimension)
            self._index = faiss.IndexIVFPQ(quantizer, self.dimension, self.nlist, self.m, self.nbits)
            self._index.nprobe = self.nprobe
        elif self.index_type == "HNSWFlat":
            self._index = faiss.IndexHNSWFlat(self.dimension, self.m)
        else:
            self._index = faiss.IndexFlatL2(self.dimension)
    
    def add_documents(
        self,
        documents: List[VectorDocument],
        embeddings: Optional[List[np.ndarray]] = None,
    ) -> List[str]:
        if not documents:
            return []
        
        if embeddings is None:
            embeddings = [doc.vector for doc in documents]
        elif len(embeddings) != len(documents):
            raise ValueError(
                f"Number of embeddings ({len(embeddings)}) must match "
                f"number of documents ({len(documents)})"
            )
        
        valid_vectors = []
        valid_documents = []
        added_ids = []
        
        for doc, vec in zip(documents, embeddings):
            if vec is None:
                continue
            
            if vec.ndim == 2:
                vec = vec.flatten()
            
            if vec.shape[0] != self.dimension:
                continue
            
            if not doc.id:
                doc.id = str(uuid.uuid4())
            
            doc.vector = vec
            valid_vectors.append(vec)
            valid_documents.append(doc)
            added_ids.append(doc.id)
        
        if not valid_vectors:
            return []
        
        vectors = np.array(valid_vectors, dtype=np.float32)
        
        if self.index_type in ["IVFFlat", "IVFPQ"] and not self._index.is_trained:
            if len(vectors) >= self.nlist:
                self._index.train(vectors)
        
        start_idx = self._next_idx
        self._index.add(vectors)
        
        for i, doc in enumerate(valid_documents):
            idx = start_idx + i
            self._documents[doc.id] = doc
            self._id_to_idx[doc.id] = idx
            self._idx_to_id[idx] = doc.id
        
        self._next_idx = start_idx + len(valid_vectors)
        
        return added_ids
    
    def search(
        self,
        query: Union[str, np.ndarray],
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> SearchResult:
        start_time = time.time()
        
        if isinstance(query, str):
            raise ValueError(
                "FAISSStore.search requires a numpy array as query. "
                "Use an embedding engine to convert text to vector first."
            )
        
        if query.ndim == 1:
            query = query.reshape(1, -1)
        
        query = query.astype(np.float32)
        
        actual_top_k = min(top_k, len(self._documents))
        if actual_top_k == 0:
            return SearchResult(
                documents=[],
                query="",
                search_time=time.time() - start_time,
                total_count=0,
            )
        
        distances, indices = self._index.search(query, actual_top_k)
        
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx == -1 or idx not in self._idx_to_id:
                continue
            
            doc_id = self._idx_to_id[idx]
            if doc_id not in self._documents:
                continue
            
            doc = self._documents[doc_id]
            
            if filter_metadata:
                match = True
                for key, value in filter_metadata.items():
                    if doc.metadata.get(key) != value:
                        match = False
                        break
                if not match:
                    continue
            
            doc_with_score = VectorDocument(
                id=doc.id,
                text=doc.text,
                vector=doc.vector,
                metadata=doc.metadata,
                score=float(dist),
            )
            results.append(doc_with_score)
            
            if len(results) >= top_k:
                break
        
        search_time = time.time() - start_time
        
        return SearchResult(
            documents=results,
            query="",
            search_time=search_time,
            total_count=len(results),
        )
    
    def get_document(self, doc_id: str) -> Optional[VectorDocument]:
        return self._documents.get(doc_id)
    
    def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self._documents:
            return False
        
        idx = self._id_to_idx.pop(doc_id, None)
        if idx is not None:
            self._idx_to_id.pop(idx, None)
        
        self._documents.pop(doc_id, None)
        
        return True
    
    def update_document(self, doc_id: str, document: VectorDocument) -> bool:
        if doc_id not in self._documents:
            return False
        
        if doc_id != document.id:
            document.id = doc_id
        
        self._documents[doc_id] = document
        
        if document.vector is not None and doc_id in self._id_to_idx:
            pass
        
        return True
    
    def save(self, path: str) -> None:
        store_path = Path(path)
        store_path.mkdir(parents=True, exist_ok=True)
        
        index_path = store_path / "index.faiss"
        faiss.write_index(self._index, str(index_path))
        
        docs_data = {
            doc_id: doc.to_dict()
            for doc_id, doc in self._documents.items()
        }
        
        metadata = {
            "dimension": self.dimension,
            "index_type": self.index_type,
            "nlist": self.nlist,
            "nprobe": self.nprobe,
            "next_idx": self._next_idx,
            "id_to_idx": self._id_to_idx,
            "idx_to_id": {str(k): v for k, v in self._idx_to_id.items()},
        }
        
        docs_path = store_path / "documents.json"
        with open(docs_path, "w", encoding="utf-8") as f:
            json.dump(docs_data, f, ensure_ascii=False, indent=2)
        
        meta_path = store_path / "metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    def load(self, path: str) -> None:
        store_path = Path(path)
        
        index_path = store_path / "index.faiss"
        if index_path.exists():
            self._index = faiss.read_index(str(index_path))
        
        docs_path = store_path / "documents.json"
        if docs_path.exists():
            with open(docs_path, "r", encoding="utf-8") as f:
                docs_data = json.load(f)
            
            self._documents = {
                doc_id: VectorDocument.from_dict(doc_data)
                for doc_id, doc_data in docs_data.items()
            }
        
        meta_path = store_path / "metadata.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            
            self.dimension = metadata.get("dimension", self.dimension)
            self.index_type = metadata.get("index_type", self.index_type)
            self.nlist = metadata.get("nlist", self.nlist)
            self.nprobe = metadata.get("nprobe", self.nprobe)
            self._next_idx = metadata.get("next_idx", 0)
            self._id_to_idx = metadata.get("id_to_idx", {})
            self._idx_to_id = {
                int(k): v for k, v in metadata.get("idx_to_id", {}).items()
            }
    
    def count(self) -> int:
        return len(self._documents)
    
    def clear(self) -> None:
        self._create_index()
        self._documents = {}
        self._id_to_idx = {}
        self._idx_to_id = {}
        self._next_idx = 0
