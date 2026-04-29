import os
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from dataclasses import dataclass, field

sys.path.insert(0, str(Path(__file__).parent))

from src.config.settings import Settings, get_settings
from src.parsers.pdf_parser import PDFParser
from src.parsers.image_parser import ImageParser
from src.ocr.ocr_engine import OCREngine
from src.vectorstore.faiss_store import FAISSStore
from src.vectorstore.embedding import EmbeddingEngine
from src.llm.local_llm import LocalLLM
from src.rag.rag_engine import RAGEngine, RAGResponse
from src.extractors.summarizer import DocumentSummarizer, SummaryResult
from src.extractors.structure_extractor import StructureExtractor, ExtractionResult
from src.exporters.exporter import DataExporter, ExportFormat
from src.parsers.base import Document


@dataclass
class SystemConfig:
    config_path: Optional[str] = None
    settings: Optional[Settings] = None
    
    vector_db_path: str = "./data/vectors"
    llm_model_path: Optional[str] = None
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    
    use_gpu: bool = True
    ocr_engine: str = "paddleocr"
    ocr_language: str = "ch"


class DocumentIntelligenceSystem:
    def __init__(
        self,
        config: Optional[SystemConfig] = None,
        config_path: Optional[str] = None,
        **kwargs,
    ):
        self.config = config or SystemConfig(config_path=config_path)
        
        if config_path:
            self.settings = Settings.from_yaml(config_path)
        else:
            self.settings = get_settings()
        
        self._pdf_parser: Optional[PDFParser] = None
        self._image_parser: Optional[ImageParser] = None
        self._ocr_engine: Optional[OCREngine] = None
        self._vector_store: Optional[FAISSStore] = None
        self._embedding_engine: Optional[EmbeddingEngine] = None
        self._llm: Optional[LocalLLM] = None
        self._rag_engine: Optional[RAGEngine] = None
        self._summarizer: Optional[DocumentSummarizer] = None
        self._structure_extractor: Optional[StructureExtractor] = None
        self._exporter: Optional[DataExporter] = None
        
        self._initialized_components: Dict[str, bool] = {}
        
        self._init_components(**kwargs)
    
    def _init_components(self, **kwargs):
        vector_db_path = kwargs.get("vector_db_path", self.config.vector_db_path)
        embedding_model = kwargs.get("embedding_model", self.config.embedding_model)
        use_gpu = kwargs.get("use_gpu", self.config.use_gpu)
        
        self._embedding_engine = EmbeddingEngine(
            model_name=embedding_model,
            device="cuda" if use_gpu else "cpu",
        )
        
        embedding_dim = self._embedding_engine.dimension
        
        self._vector_store = FAISSStore(
            dimension=embedding_dim,
            index_type=self.settings.vector_db.index_type,
            nlist=self.settings.vector_db.nlist,
            nprobe=self.settings.vector_db.nprobe,
            store_path=vector_db_path,
        )
        
        self._exporter = DataExporter(
            output_dir=self.settings.output.output_dir,
            encoding=self.settings.output.encoding,
            indent=self.settings.output.indent,
        )
    
    def _get_pdf_parser(self) -> PDFParser:
        if self._pdf_parser is None:
            self._pdf_parser = PDFParser(
                use_ocr=True,
                ocr_engine=self._get_ocr_engine(),
                backend="pymupdf",
            )
        return self._pdf_parser
    
    def _get_image_parser(self) -> ImageParser:
        if self._image_parser is None:
            self._image_parser = ImageParser(
                use_ocr=True,
                ocr_engine=self._get_ocr_engine(),
            )
        return self._image_parser
    
    def _get_ocr_engine(self) -> OCREngine:
        if self._ocr_engine is None:
            self._ocr_engine = OCREngine(
                engine=self.config.ocr_engine,
                language=self.config.ocr_language,
                use_gpu=self.config.use_gpu,
            )
        return self._ocr_engine
    
    def _get_rag_engine(self) -> RAGEngine:
        if self._rag_engine is None:
            if self._vector_store is None or self._embedding_engine is None:
                raise RuntimeError("Vector store and embedding engine must be initialized first")
            
            self._rag_engine = RAGEngine(
                vector_store=self._vector_store,
                embedding_engine=self._embedding_engine,
                llm_service=self._llm,
                chunk_size=self.settings.document.chunk_size,
                chunk_overlap=self.settings.document.chunk_overlap,
                top_k=5,
            )
        return self._rag_engine
    
    def _get_summarizer(self) -> DocumentSummarizer:
        if self._summarizer is None:
            self._summarizer = DocumentSummarizer(
                method="lsa",
                language="chinese",
                llm_service=self._llm,
            )
        return self._summarizer
    
    def _get_structure_extractor(self) -> StructureExtractor:
        if self._structure_extractor is None:
            self._structure_extractor = StructureExtractor(
                llm_service=self._llm,
                language="chinese",
            )
        return self._structure_extractor
    
    def set_llm_model(
        self,
        model_path: str,
        model_type: str = "llama_cpp",
        **kwargs,
    ) -> None:
        self._llm = LocalLLM(
            model_path=model_path,
            model_type=model_type,
            context_window=self.settings.llm.context_window,
            max_tokens=self.settings.llm.max_tokens,
            temperature=self.settings.llm.temperature,
            top_p=self.settings.llm.top_p,
            top_k=self.settings.llm.top_k,
            repeat_penalty=self.settings.llm.repeat_penalty,
            n_threads=self.settings.llm.n_threads,
            use_gpu=self.settings.llm.use_gpu,
            gpu_layers=self.settings.llm.gpu_layers,
            **kwargs,
        )
        
        if self._rag_engine is not None:
            self._rag_engine.llm_service = self._llm
        
        if self._summarizer is not None:
            self._summarizer.llm_service = self._llm
        
        if self._structure_extractor is not None:
            self._structure_extractor.llm_service = self._llm
    
    def process_document(
        self,
        file_path: str,
        add_to_index: bool = True,
        **kwargs,
    ) -> Document:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_ext = path.suffix.lower()
        
        if file_ext == ".pdf":
            document = self._get_pdf_parser().parse(file_path, **kwargs)
        elif file_ext in [".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"]:
            document = self._get_image_parser().parse(file_path, **kwargs)
        else:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                
                from src.parsers.base import Page
                document = Document(
                    file_path=file_path,
                    file_name=path.name,
                    file_type=file_ext,
                    file_size=path.stat().st_size,
                    num_pages=1,
                )
                
                page = Page(page_number=1, text=content)
                document.pages.append(page)
            except Exception as e:
                raise ValueError(f"Unsupported file format: {file_ext}") from e
        
        if add_to_index:
            rag_engine = self._get_rag_engine()
            
            metadata = {
                "file_name": document.file_name,
                "file_path": document.file_path,
                "file_type": document.file_type,
            }
            
            rag_engine._add_document_to_index(document, metadata)
        
        return document
    
    def add_documents(
        self,
        file_paths: List[str],
        **kwargs,
    ) -> List[str]:
        all_ids = []
        for file_path in file_paths:
            try:
                self.process_document(file_path, add_to_index=True, **kwargs)
                all_ids.append(file_path)
            except Exception as e:
                print(f"Error processing {file_path}: {e}")
        return all_ids
    
    def query(
        self,
        query: str,
        top_k: int = 5,
        rerank: bool = True,
        stream: bool = False,
        **kwargs,
    ) -> Union[RAGResponse, Any]:
        rag_engine = self._get_rag_engine()
        return rag_engine.query(
            query=query,
            top_k=top_k,
            rerank=rerank,
            stream=stream,
            **kwargs,
        )
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        **kwargs,
    ):
        rag_engine = self._get_rag_engine()
        return rag_engine.search(query, top_k=top_k, **kwargs)
    
    def summarize(
        self,
        input_data: Union[str, Path, Document],
        max_sentences: int = 5,
        max_length: Optional[int] = None,
        **kwargs,
    ) -> SummaryResult:
        summarizer = self._get_summarizer()
        return summarizer.summarize(
            input_data=input_data,
            max_sentences=max_sentences,
            max_length=max_length,
            **kwargs,
        )
    
    def extract_structure(
        self,
        input_data: Union[str, Path, Document],
        **kwargs,
    ) -> ExtractionResult:
        extractor = self._get_structure_extractor()
        return extractor.extract(input_data=input_data, **kwargs)
    
    def export_results(
        self,
        data: Any,
        output_path: str,
        format: Union[str, ExportFormat] = ExportFormat.JSON,
        **kwargs,
    ) -> str:
        if self._exporter is None:
            raise RuntimeError("Exporter not initialized")
        
        return self._exporter.export(
            data=data,
            file_path=output_path,
            format=format,
            **kwargs,
        )
    
    def save_index(self, path: Optional[str] = None) -> None:
        if self._vector_store is None:
            raise RuntimeError("Vector store not initialized")
        
        save_path = path or self.config.vector_db_path
        self._vector_store.save(save_path)
    
    def load_index(self, path: Optional[str] = None) -> None:
        if self._vector_store is None:
            raise RuntimeError("Vector store not initialized")
        
        load_path = path or self.config.vector_db_path
        if Path(load_path).exists():
            self._vector_store.load(load_path)
    
    def get_document_count(self) -> int:
        if self._vector_store is None:
            return 0
        return self._vector_store.count()
    
    def clear_index(self) -> None:
        if self._vector_store is not None:
            self._vector_store.clear()
    
    @property
    def available_components(self) -> Dict[str, bool]:
        return {
            "pdf_parser": self._pdf_parser is not None,
            "image_parser": self._image_parser is not None,
            "ocr_engine": self._ocr_engine is not None,
            "vector_store": self._vector_store is not None,
            "embedding_engine": self._embedding_engine is not None,
            "llm": self._llm is not None,
            "rag_engine": self._rag_engine is not None,
            "summarizer": self._summarizer is not None,
            "structure_extractor": self._structure_extractor is not None,
            "exporter": self._exporter is not None,
        }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Local AI Multi-Modal Document Intelligence System"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="./config/config.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--process",
        type=str,
        help="Path to document file to process"
    )
    
    parser.add_argument(
        "--query",
        type=str,
        help="Query string for question answering"
    )
    
    parser.add_argument(
        "--summarize",
        type=str,
        help="Path to document to summarize"
    )
    
    parser.add_argument(
        "--extract",
        type=str,
        help="Path to document for structure extraction"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        help="Output file path"
    )
    
    parser.add_argument(
        "--format",
        type=str,
        default="json",
        choices=["json", "markdown", "csv", "excel", "txt", "html"],
        help="Output format"
    )
    
    parser.add_argument(
        "--llm-model",
        type=str,
        help="Path to LLM model file"
    )
    
    args = parser.parse_args()
    
    system = DocumentIntelligenceSystem(config_path=args.config)
    
    if args.llm_model:
        system.set_llm_model(args.llm_model)
    
    if args.process:
        print(f"Processing document: {args.process}")
        document = system.process_document(args.process)
        print(f"Document processed: {document.file_name}")
        print(f"Number of pages: {document.num_pages}")
        print(f"Text length: {len(document.full_text)} characters")
        
        if args.output:
            format_map = {
                "json": ExportFormat.JSON,
                "markdown": ExportFormat.MARKDOWN,
                "csv": ExportFormat.CSV,
                "excel": ExportFormat.EXCEL,
                "txt": ExportFormat.PLAIN_TEXT,
                "html": ExportFormat.HTML,
            }
            output_format = format_map.get(args.format, ExportFormat.JSON)
            output_path = system.export_results(document, args.output, format=output_format)
            print(f"Results exported to: {output_path}")
    
    if args.query:
        if system.get_document_count() == 0:
            print("No documents in index. Please process a document first.")
            return
        
        print(f"Querying: {args.query}")
        response = system.query(args.query)
        print(f"\nAnswer: {response.answer}")
        
        if response.sources:
            print(f"\nSources ({len(response.sources)}):")
            for i, source in enumerate(response.sources):
                print(f"\nSource {i+1} (score: {source.score:.4f}):")
                print(f"  {source.text[:200]}...")
        
        if args.output:
            format_map = {
                "json": ExportFormat.JSON,
                "markdown": ExportFormat.MARKDOWN,
                "csv": ExportFormat.CSV,
                "excel": ExportFormat.EXCEL,
                "txt": ExportFormat.PLAIN_TEXT,
                "html": ExportFormat.HTML,
            }
            output_format = format_map.get(args.format, ExportFormat.JSON)
            output_path = system.export_results(response, args.output, format=output_format)
            print(f"\nResults exported to: {output_path}")
    
    if args.summarize:
        print(f"Summarizing: {args.summarize}")
        result = system.summarize(args.summarize)
        print(f"\nSummary: {result.summary}")
        
        if args.output:
            format_map = {
                "json": ExportFormat.JSON,
                "markdown": ExportFormat.MARKDOWN,
                "csv": ExportFormat.CSV,
                "excel": ExportFormat.EXCEL,
                "txt": ExportFormat.PLAIN_TEXT,
                "html": ExportFormat.HTML,
            }
            output_format = format_map.get(args.format, ExportFormat.JSON)
            output_path = system.export_results(result, args.output, format=output_format)
            print(f"\nResults exported to: {output_path}")
    
    if args.extract:
        print(f"Extracting structure from: {args.extract}")
        result = system.extract_structure(args.extract)
        
        print(f"\nExtracted entities ({len(result.entities)}):")
        for entity in result.entities[:10]:
            print(f"  [{entity.entity_type}] {entity.text}")
        
        if result.tables:
            print(f"\nExtracted tables ({len(result.tables)}):")
            for i, table in enumerate(result.tables):
                print(f"  Table {i+1}: {table.num_rows} rows, {table.num_cols} columns")
        
        if result.key_phrases:
            print(f"\nKey phrases: {', '.join(result.key_phrases[:10])}")
        
        if args.output:
            format_map = {
                "json": ExportFormat.JSON,
                "markdown": ExportFormat.MARKDOWN,
                "csv": ExportFormat.CSV,
                "excel": ExportFormat.EXCEL,
                "txt": ExportFormat.PLAIN_TEXT,
                "html": ExportFormat.HTML,
            }
            output_format = format_map.get(args.format, ExportFormat.JSON)
            output_path = system.export_results(result, args.output, format=output_format)
            print(f"\nResults exported to: {output_path}")
    
    if not any([args.process, args.query, args.summarize, args.extract]):
        print("=" * 60)
        print("Local AI Multi-Modal Document Intelligence System")
        print("=" * 60)
        print("\nAvailable commands:")
        print("  --process <file>     Process a document")
        print("  --query <text>        Query the document index")
        print("  --summarize <file>   Summarize a document")
        print("  --extract <file>     Extract structured data")
        print("  --output <path>       Output file path")
        print("  --format <type>      Output format (json, markdown, csv, excel, txt, html)")
        print("  --llm-model <path>   Path to LLM model file")
        print("\nExample:")
        print("  python main.py --process document.pdf --output result.json")
        print("  python main.py --query \"What is this document about?\"")
        print("=" * 60)


if __name__ == "__main__":
    main()
