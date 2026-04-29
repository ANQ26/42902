# Local AI Multi-Modal Document Intelligence System

A comprehensive local AI-powered document processing system that integrates RAG (Retrieval-Augmented Generation), OCR (Optical Character Recognition), lightweight fine-tuning, and vector database technology.

## Features

- **Multi-format Document Parsing**: Support for PDF, scanned documents, images, and tables
- **OCR Integration**: Local OCR for text extraction from images and scanned PDFs
- **RAG-based Semantic Search**: Intelligent retrieval using vector embeddings
- **Local LLM Integration**: Run large language models locally without cloud dependencies
- **Document Summarization**: Automatic intelligent summarization
- **Structured Data Extraction**: Extract tables, key information, and metadata
- **Multi-format Export**: Export results to JSON, Markdown, CSV, etc.
- **Interactive Q&A**: Chat-based interface for document queries
- **Privacy-first**: All processing happens locally, no data sent to cloud

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    User Interface Layer                       │
│  (Gradio/Streamlit Web UI / Command Line Interface)          │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                  Application Service Layer                    │
│  ┌──────────────┐ ┌──────────────┐ ┌─────────────────────┐  │
│  │  RAG Engine  │ │  LLM Service │ │  Summarization      │  │
│  └──────────────┘ └──────────────┘ └─────────────────────┘  │
│  ┌──────────────┐ ┌──────────────┐ ┌─────────────────────┐  │
│  │ Data Export  │ │  QA Service  │ │  Structured Extract  │  │
│  └──────────────┘ └──────────────┘ └─────────────────────┘  │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                     Core Processing Layer                      │
│  ┌─────────────────────────────────────────────────────────┐ │
│  │                  Document Parsing Module                  │ │
│  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────────┐   │ │
│  │  │PDF Parser│ │Image Pars│ │OCR Engin│ │Table Parser│   │ │
│  │  └─────────┘ └─────────┘ └─────────┘ └─────────────┘   │ │
│  └─────────────────────────────────────────────────────────┘ │
│  ┌─────────────────────────────────────────────────────────┐ │
│  │                   Vector Database Module                  │ │
│  │  ┌─────────────────┐ ┌─────────────────────────────┐    │ │
│  │  │Embedding Engine │ │  Vector Store (FAISS/Chroma) │    │ │
│  │  └─────────────────┘ └─────────────────────────────┘    │ │
│  └─────────────────────────────────────────────────────────┘ │
│  ┌─────────────────────────────────────────────────────────┐ │
│  │                   Local LLM Module                        │ │
│  │  ┌─────────────────┐ ┌─────────────────────────────┐    │ │
│  │  │ llama.cpp / HF  │ │    Model Management           │    │ │
│  │  └─────────────────┘ └─────────────────────────────┘    │ │
│  └─────────────────────────────────────────────────────────┘ │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                       Data & Storage Layer                     │
│  ┌──────────────┐ ┌──────────────┐ ┌─────────────────────┐  │
│  │  Documents   │ │ Vector Index │ │  Output Files       │  │
│  └──────────────┘ └──────────────┘ └─────────────────────┘  │
│  ┌──────────────┐ ┌──────────────┐ ┌─────────────────────┐  │
│  │   LLM Models │ │Embedding Mods│ │  Configuration       │  │
│  └──────────────┘ └──────────────┘ └─────────────────────┘  │
└───────────────────────────────────────────────────────────────┘
```

## Technology Stack

- **Python 3.10+**: Core development language
- **PDF Processing**: PyMuPDF (fitz), pdfplumber, Camelot
- **OCR**: PaddleOCR (primary) / EasyOCR (alternative)
- **Vector Database**: FAISS / ChromaDB
- **Embedding Models**: Sentence-Transformers, BGE
- **Local LLM**: llama.cpp, HuggingFace Transformers
- **Web UI**: Gradio / Streamlit (optional)
- **Data Processing**: Pandas, NumPy
- **Image Processing**: PIL (Pillow), OpenCV

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd 42902

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

```python
from docintelligence import DocumentIntelligenceSystem

# Initialize the system
system = DocumentIntelligenceSystem(
    vector_db_path="./data/vectors",
    llm_model_path="./models/llm/your-model.gguf"
)

# Process a document
result = system.process_document("./data/documents/document.pdf")

# Query the document
answer = system.query("What is the main topic of this document?")

# Export results
system.export_results("./output/results.json", format="json")
```

## Project Structure

```
42902/
├── src/
│   ├── __init__.py
│   ├── config/              # Configuration modules
│   ├── parsers/             # Document parsers
│   ├── ocr/                 # OCR engine
│   ├── vectorstore/         # Vector database
│   ├── llm/                 # Local LLM interface
│   ├── rag/                 # RAG engine
│   ├── extractors/          # Data extractors
│   ├── exporters/           # Export utilities
│   └── utils/               # Helper functions
├── data/
│   ├── documents/           # Input documents
│   ├── vectors/             # Vector indexes
│   └── outputs/             # Output files
├── models/
│   ├── llm/                 # LLM models
│   └── embedding/           # Embedding models
├── tests/                   # Test files
├── config/                  # Configuration files
├── main.py                  # Application entry point
└── requirements.txt         # Dependencies
```

## Usage Examples

### 1. Basic Document Processing

```python
from src.parsers.pdf_parser import PDFParser
from src.ocr.ocr_engine import OCREngine

# Initialize PDF parser
pdf_parser = PDFParser()
result = pdf_parser.parse("document.pdf")

# Use OCR for scanned documents
ocr_engine = OCREngine()
ocr_result = ocr_engine.extract_text("scanned_page.png")
```

### 2. RAG-based Question Answering

```python
from src.rag.rag_engine import RAGEngine
from src.vectorstore.faiss_store import FAISSStore

# Initialize vector store and RAG
vector_store = FAISSStore(embedding_model="BAAI/bge-small-zh-v1.5")
rag_engine = RAGEngine(vector_store=vector_store)

# Add documents to vector store
rag_engine.add_document("document.pdf")

# Query
response = rag_engine.query("Explain the key concepts in this document.")
print(response)
```

### 3. Document Summarization

```python
from src.extractors.summarizer import DocumentSummarizer

summarizer = DocumentSummarizer()
summary = summarizer.summarize("long_document.pdf", max_sentences=5)
print(summary)
```

## Configuration

Configuration files are located in `config/` directory. Key settings:

```yaml
# config/config.yaml
vector_database:
  type: faiss
  path: ./data/vectors
  embedding_model: BAAI/bge-small-zh-v1.5

llm:
  type: llama_cpp  # or huggingface
  model_path: ./models/llm/
  max_tokens: 2048
  temperature: 0.7

ocr:
  engine: paddleocr
  language: ch
  use_gpu: true

output:
  default_format: json
  output_dir: ./data/outputs
```

## Model Download

### Embedding Models
Download from HuggingFace:
- `BAAI/bge-small-zh-v1.5` (Chinese)
- `all-MiniLM-L6-v2` (English)
- `paraphrase-multilingual-MiniLM-L12-v2` (Multilingual)

### LLM Models (GGUF format for llama.cpp)
- Llama 2 / 3 (GGUF quantized versions)
- Mistral
- Qwen
- Yi
- Other compatible models

Place downloaded models in `./models/llm/` and `./models/embedding/` directories.

## Supported Formats

**Input Formats:**
- PDF (text-based and scanned)
- Images (JPG, PNG, TIFF, BMP)
- Word documents (.docx)
- Excel spreadsheets (.xlsx)
- Plain text (.txt)
- Markdown (.md)

**Output Formats:**
- JSON
- Markdown
- CSV (for tables)
- Excel (.xlsx)
- Plain text

## Privacy & Security

This system is designed for local deployment:
- All processing happens on your local machine
- No data is sent to cloud APIs
- Full control over your documents and models
- Suitable for sensitive enterprise and personal data

## Performance Tips

1. **GPU Acceleration**: Enable GPU for OCR, embedding, and LLM for faster processing
2. **Model Quantization**: Use quantized models (4-bit, 8-bit) for lower memory usage
3. **Batch Processing**: Process multiple documents in batch for efficiency
4. **Vector Index Optimization**: Use appropriate FAISS indexes for your dataset size

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

See LICENSE file for details.
