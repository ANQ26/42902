import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List
import yaml


@dataclass
class VectorDBConfig:
    type: str = "faiss"
    path: str = "./data/vectors"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dim: int = 512
    index_type: str = "L2"
    nlist: int = 100
    nprobe: int = 10


@dataclass
class LLMConfig:
    type: str = "llama_cpp"
    model_path: str = "./models/llm"
    model_name: Optional[str] = None
    max_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 40
    repeat_penalty: float = 1.1
    context_window: int = 4096
    n_ctx: int = 4096
    n_threads: int = 4
    use_gpu: bool = True
    gpu_layers: int = -1


@dataclass
class OCRConfig:
    engine: str = "paddleocr"
    language: str = "ch"
    use_gpu: bool = True
    det_model_dir: Optional[str] = None
    rec_model_dir: Optional[str] = None
    cls_model_dir: Optional[str] = None
    use_angle_cls: bool = True
    det_db_thresh: float = 0.3
    det_db_box_thresh: float = 0.5
    det_db_unclip_ratio: float = 1.6


@dataclass
class OutputConfig:
    default_format: str = "json"
    output_dir: str = "./data/outputs"
    encoding: str = "utf-8"
    indent: int = 2


@dataclass
class DocumentConfig:
    supported_formats: List[str] = field(default_factory=lambda: [
        ".pdf", ".docx", ".doc", ".xlsx", ".xls", 
        ".jpg", ".jpeg", ".png", ".tiff", ".bmp",
        ".txt", ".md", ".markdown"
    ])
    chunk_size: int = 512
    chunk_overlap: int = 50
    max_file_size_mb: int = 100


@dataclass
class Settings:
    vector_db: VectorDBConfig = field(default_factory=VectorDBConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    document: DocumentConfig = field(default_factory=DocumentConfig)
    project_root: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent)
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "Settings":
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f)
        
        return cls(
            vector_db=VectorDBConfig(**config_data.get("vector_database", {})),
            llm=LLMConfig(**config_data.get("llm", {})),
            ocr=OCRConfig(**config_data.get("ocr", {})),
            output=OutputConfig(**config_data.get("output", {})),
            document=DocumentConfig(**config_data.get("document", {})),
        )
    
    def to_yaml(self, config_path: str) -> None:
        config_data = {
            "vector_database": {
                "type": self.vector_db.type,
                "path": self.vector_db.path,
                "embedding_model": self.vector_db.embedding_model,
                "embedding_dim": self.vector_db.embedding_dim,
                "index_type": self.vector_db.index_type,
                "nlist": self.vector_db.nlist,
                "nprobe": self.vector_db.nprobe,
            },
            "llm": {
                "type": self.llm.type,
                "model_path": self.llm.model_path,
                "model_name": self.llm.model_name,
                "max_tokens": self.llm.max_tokens,
                "temperature": self.llm.temperature,
                "top_p": self.llm.top_p,
                "top_k": self.llm.top_k,
                "repeat_penalty": self.llm.repeat_penalty,
                "context_window": self.llm.context_window,
                "n_ctx": self.llm.n_ctx,
                "n_threads": self.llm.n_threads,
                "use_gpu": self.llm.use_gpu,
                "gpu_layers": self.llm.gpu_layers,
            },
            "ocr": {
                "engine": self.ocr.engine,
                "language": self.ocr.language,
                "use_gpu": self.ocr.use_gpu,
                "det_model_dir": self.ocr.det_model_dir,
                "rec_model_dir": self.ocr.rec_model_dir,
                "cls_model_dir": self.ocr.cls_model_dir,
                "use_angle_cls": self.ocr.use_angle_cls,
                "det_db_thresh": self.ocr.det_db_thresh,
                "det_db_box_thresh": self.ocr.det_db_box_thresh,
                "det_db_unclip_ratio": self.ocr.det_db_unclip_ratio,
            },
            "output": {
                "default_format": self.output.default_format,
                "output_dir": self.output.output_dir,
                "encoding": self.output.encoding,
                "indent": self.output.indent,
            },
            "document": {
                "supported_formats": self.document.supported_formats,
                "chunk_size": self.document.chunk_size,
                "chunk_overlap": self.document.chunk_overlap,
                "max_file_size_mb": self.document.max_file_size_mb,
            },
        }
        
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(config_data, f, default_flow_style=False, allow_unicode=True)


_settings_instance: Optional[Settings] = None


def get_settings(config_path: Optional[str] = None) -> Settings:
    global _settings_instance
    
    if _settings_instance is None:
        if config_path and os.path.exists(config_path):
            _settings_instance = Settings.from_yaml(config_path)
        else:
            default_config = Path(__file__).parent.parent.parent / "config" / "config.yaml"
            if default_config.exists():
                _settings_instance = Settings.from_yaml(str(default_config))
            else:
                _settings_instance = Settings()
    
    return _settings_instance
