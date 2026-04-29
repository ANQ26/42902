import io
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

from .base import BaseParser, Document, Page, Table, Image


try:
    import fitz
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

try:
    from PIL import Image as PILImage
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


class PDFParser(BaseParser):
    SUPPORTED_FORMATS = [".pdf"]
    
    def __init__(self, use_ocr: bool = False, ocr_engine=None, **kwargs):
        self.use_ocr = use_ocr
        self.ocr_engine = ocr_engine
        self.backend = kwargs.get("backend", "pymupdf")
        self.extract_images = kwargs.get("extract_images", True)
        self.extract_tables = kwargs.get("extract_tables", True)
        
        if not PYMUPDF_AVAILABLE and not PDFPLUMBER_AVAILABLE:
            raise ImportError(
                "PDF parsing requires either PyMuPDF (fitz) or pdfplumber. "
                "Install with: pip install pymupdf pdfplumber"
            )
    
    def parse(self, file_path: str, **kwargs) -> Document:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_info = self.get_file_info(file_path)
        
        if self.backend == "pymupdf" and PYMUPDF_AVAILABLE:
            return self._parse_with_pymupdf(file_path, file_info)
        elif PDFPLUMBER_AVAILABLE:
            return self._parse_with_pdfplumber(file_path, file_info)
        else:
            return self._parse_with_pymupdf(file_path, file_info)
    
    def _parse_with_pymupdf(self, file_path: str, file_info: Dict[str, Any]) -> Document:
        doc = fitz.open(file_path)
        
        metadata = doc.metadata
        created_at = None
        modified_at = None
        
        try:
            if metadata.get("creationDate"):
                created_at = self._parse_pdf_date(metadata["creationDate"])
            if metadata.get("modDate"):
                modified_at = self._parse_pdf_date(metadata["modDate"])
        except:
            pass
        
        document = Document(
            file_path=file_path,
            file_name=file_info["file_name"],
            file_type=file_info["file_type"],
            file_size=file_info["file_size"],
            num_pages=len(doc),
            title=metadata.get("title"),
            author=metadata.get("author"),
            subject=metadata.get("subject"),
            keywords=metadata.get("keywords", "").split(",") if metadata.get("keywords") else [],
            created_at=created_at,
            modified_at=modified_at,
            metadata=metadata,
        )
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_obj = self._extract_page_pymupdf(page, page_num + 1)
            document.pages.append(page_obj)
        
        doc.close()
        return document
    
    def _extract_page_pymupdf(self, page, page_number: int) -> Page:
        page_obj = Page(page_number=page_number)
        
        rect = page.rect
        page_obj.width = rect.width
        page_obj.height = rect.height
        
        text = page.get_text()
        page_obj.text = text
        
        if self.use_ocr and self.ocr_engine and (not text or len(text.strip()) < 50):
            pix = page.get_pixmap()
            img_data = pix.tobytes("png")
            ocr_result = self.ocr_engine.extract_text(img_data)
            page_obj.text = ocr_result.get("text", text)
            page_obj.metadata["ocr_applied"] = True
        
        if self.extract_tables:
            try:
                tables = page.find_tables()
                if tables:
                    for table in tables:
                        rows = table.extract()
                        if rows:
                            table_obj = Table(
                                rows=[[str(cell) if cell else "" for cell in row] for row in rows],
                                page_number=page_number,
                            )
                            page_obj.tables.append(table_obj)
            except:
                pass
        
        if self.extract_images:
            image_list = page.get_images()
            for img_index, img in enumerate(image_list):
                xref = img[0]
                try:
                    pix = fitz.Pixmap(page.parent, xref)
                    if pix.n - pix.alpha < 4:
                        img_bytes = pix.tobytes("png")
                    else:
                        pix0 = fitz.Pixmap(fitz.csRGB, pix)
                        img_bytes = pix0.tobytes("png")
                        pix0 = None
                    
                    img_obj = Image(
                        data=img_bytes,
                        format="PNG",
                        page_number=page_number,
                        width=pix.width,
                        height=pix.height,
                    )
                    page_obj.images.append(img_obj)
                    pix = None
                except:
                    continue
        
        return page_obj
    
    def _parse_with_pdfplumber(self, file_path: str, file_info: Dict[str, Any]) -> Document:
        with pdfplumber.open(file_path) as pdf:
            info = pdf.metadata
            
            created_at = None
            modified_at = None
            try:
                if info.get("CreationDate"):
                    created_at = self._parse_pdf_date(info["CreationDate"])
                if info.get("ModDate"):
                    modified_at = self._parse_pdf_date(info["ModDate"])
            except:
                pass
            
            document = Document(
                file_path=file_path,
                file_name=file_info["file_name"],
                file_type=file_info["file_type"],
                file_size=file_info["file_size"],
                num_pages=len(pdf.pages),
                title=info.get("Title"),
                author=info.get("Author"),
                subject=info.get("Subject"),
                keywords=info.get("Keywords", "").split(",") if info.get("Keywords") else [],
                created_at=created_at,
                modified_at=modified_at,
                metadata=info,
            )
            
            for page_num, page in enumerate(pdf.pages):
                page_obj = self._extract_page_pdfplumber(page, page_num + 1)
                document.pages.append(page_obj)
        
        return document
    
    def _extract_page_pdfplumber(self, page, page_number: int) -> Page:
        page_obj = Page(page_number=page_number)
        
        page_obj.width = page.width
        page_obj.height = page.height
        
        text = page.extract_text() or ""
        page_obj.text = text
        
        if self.extract_tables:
            try:
                tables = page.extract_tables()
                if tables:
                    for table_data in tables:
                        if table_data:
                            table_obj = Table(
                                rows=[[str(cell) if cell else "" for cell in row] for row in table_data],
                                page_number=page_number,
                            )
                            page_obj.tables.append(table_obj)
            except:
                pass
        
        return page_obj
    
    def _parse_pdf_date(self, date_str: str) -> Optional[datetime]:
        if not date_str:
            return None
        
        date_str = date_str.strip()
        if date_str.startswith("D:"):
            date_str = date_str[2:]
        
        try:
            return datetime.strptime(date_str[:14], "%Y%m%d%H%M%S")
        except:
            try:
                return datetime.strptime(date_str[:8], "%Y%m%d")
            except:
                return None
    
    def supports_format(self, file_extension: str) -> bool:
        return file_extension.lower() in self.SUPPORTED_FORMATS
    
    def is_scanned_pdf(self, file_path: str) -> bool:
        if not PYMUPDF_AVAILABLE:
            return False
        
        try:
            doc = fitz.open(file_path)
            for page_num in range(min(len(doc), 5)):
                page = doc[page_num]
                text = page.get_text()
                if len(text.strip()) < 100:
                    doc.close()
                    return True
            doc.close()
            return False
        except:
            return False
