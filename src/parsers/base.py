from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pathlib import Path
from datetime import datetime


@dataclass
class TextChunk:
    text: str
    start_index: int
    end_index: int
    page_number: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Table:
    rows: List[List[str]]
    page_number: Optional[int] = None
    bbox: Optional[tuple] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def num_rows(self) -> int:
        return len(self.rows)
    
    @property
    def num_cols(self) -> int:
        return len(self.rows[0]) if self.rows else 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "rows": self.rows,
            "page_number": self.page_number,
            "bbox": self.bbox,
            "metadata": self.metadata,
        }
    
    def to_csv(self, delimiter: str = ",") -> str:
        lines = []
        for row in self.rows:
            escaped = [str(cell).replace('"', '""').replace("\n", " ") for cell in row]
            line = delimiter.join(f'"{cell}"' if delimiter in cell or '"' in cell else cell for cell in escaped)
            lines.append(line)
        return "\n".join(lines)


@dataclass
class Image:
    data: bytes
    format: str = "PNG"
    page_number: Optional[int] = None
    bbox: Optional[tuple] = None
    width: Optional[int] = None
    height: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": self.format,
            "page_number": self.page_number,
            "bbox": self.bbox,
            "width": self.width,
            "height": self.height,
            "metadata": self.metadata,
        }


@dataclass
class Page:
    page_number: int
    text: str = ""
    tables: List[Table] = field(default_factory=list)
    images: List[Image] = field(default_factory=list)
    width: Optional[float] = None
    height: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def has_text(self) -> bool:
        return len(self.text.strip()) > 0
    
    @property
    def has_tables(self) -> bool:
        return len(self.tables) > 0
    
    @property
    def has_images(self) -> bool:
        return len(self.images) > 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_number": self.page_number,
            "text": self.text,
            "tables": [t.to_dict() for t in self.tables],
            "images": [i.to_dict() for i in self.images],
            "width": self.width,
            "height": self.height,
            "metadata": self.metadata,
        }


@dataclass
class Document:
    file_path: str
    file_name: str
    file_type: str
    file_size: int
    num_pages: int = 0
    pages: List[Page] = field(default_factory=list)
    title: Optional[str] = None
    author: Optional[str] = None
    subject: Optional[str] = None
    keywords: List[str] = field(default_factory=list)
    created_at: Optional[datetime] = None
    modified_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)
    
    @property
    def all_tables(self) -> List[Table]:
        tables = []
        for page in self.pages:
            tables.extend(page.tables)
        return tables
    
    @property
    def all_images(self) -> List[Image]:
        images = []
        for page in self.pages:
            images.extend(page.images)
        return images
    
    def get_chunks(self, chunk_size: int = 512, chunk_overlap: int = 50) -> List[TextChunk]:
        chunks = []
        text = self.full_text
        
        if not text or len(text.strip()) == 0:
            return chunks
        
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            
            if end < len(text):
                last_period = text.rfind(".", start, end)
                last_newline = text.rfind("\n", start, end)
                if last_period > start + chunk_size // 2:
                    end = last_period + 1
                elif last_newline > start + chunk_size // 2:
                    end = last_newline + 1
            
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk = TextChunk(
                    text=chunk_text,
                    start_index=start,
                    end_index=end,
                    metadata={
                        "file_name": self.file_name,
                        "file_path": self.file_path,
                    },
                )
                chunks.append(chunk)
            
            start = end - chunk_overlap
            if start < 0:
                start = 0
            if start >= len(text) - 1:
                break
        
        return chunks
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "file_name": self.file_name,
            "file_type": self.file_type,
            "file_size": self.file_size,
            "num_pages": self.num_pages,
            "pages": [p.to_dict() for p in self.pages],
            "title": self.title,
            "author": self.author,
            "subject": self.subject,
            "keywords": self.keywords,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "modified_at": self.modified_at.isoformat() if self.modified_at else None,
            "metadata": self.metadata,
        }


class BaseParser(ABC):
    @abstractmethod
    def parse(self, file_path: str, **kwargs) -> Document:
        pass
    
    @abstractmethod
    def supports_format(self, file_extension: str) -> bool:
        pass
    
    def get_file_info(self, file_path: str) -> Dict[str, Any]:
        path = Path(file_path)
        return {
            "file_name": path.name,
            "file_type": path.suffix.lower(),
            "file_size": path.stat().st_size if path.exists() else 0,
        }
