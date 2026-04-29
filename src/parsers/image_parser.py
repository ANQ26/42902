import io
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

from .base import BaseParser, Document, Page, Table, Image


try:
    from PIL import Image as PILImage
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class ImageParser(BaseParser):
    SUPPORTED_FORMATS = [".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".gif", ".webp"]
    
    def __init__(self, use_ocr: bool = True, ocr_engine=None, **kwargs):
        self.use_ocr = use_ocr
        self.ocr_engine = ocr_engine
        self.enhance_image = kwargs.get("enhance_image", True)
    
    def parse(self, file_path: str, **kwargs) -> Document:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_info = self.get_file_info(file_path)
        
        document = Document(
            file_path=file_path,
            file_name=file_info["file_name"],
            file_type=file_info["file_type"],
            file_size=file_info["file_size"],
            num_pages=1,
        )
        
        page = self._extract_page_from_image(file_path, 1)
        document.pages.append(page)
        
        return document
    
    def _extract_page_from_image(self, file_path: str, page_number: int) -> Page:
        page_obj = Page(page_number=page_number)
        
        if PIL_AVAILABLE:
            with PILImage.open(file_path) as img:
                page_obj.width = img.width
                page_obj.height = img.height
                
                with io.BytesIO() as buffer:
                    img.save(buffer, format=img.format or "PNG")
                    img_data = buffer.getvalue()
                
                img_obj = Image(
                    data=img_data,
                    format=img.format or "PNG",
                    page_number=page_number,
                    width=img.width,
                    height=img.height,
                )
                page_obj.images.append(img_obj)
                
                if self.use_ocr and self.ocr_engine:
                    ocr_result = self.ocr_engine.extract_text(file_path)
                    page_obj.text = ocr_result.get("text", "")
                    
                    if ocr_result.get("tables"):
                        for table_data in ocr_result["tables"]:
                            table_obj = Table(
                                rows=table_data,
                                page_number=page_number,
                            )
                            page_obj.tables.append(table_obj)
        else:
            if self.use_ocr and self.ocr_engine:
                ocr_result = self.ocr_engine.extract_text(file_path)
                page_obj.text = ocr_result.get("text", "")
        
        return page_obj
    
    def supports_format(self, file_extension: str) -> bool:
        return file_extension.lower() in self.SUPPORTED_FORMATS
    
    def enhance_image(self, image_path: str, output_path: Optional[str] = None) -> str:
        if not CV2_AVAILABLE and not PIL_AVAILABLE:
            return image_path
        
        if CV2_AVAILABLE:
            return self._enhance_with_opencv(image_path, output_path)
        else:
            return self._enhance_with_pil(image_path, output_path)
    
    def _enhance_with_opencv(self, image_path: str, output_path: Optional[str] = None) -> str:
        img = cv2.imread(image_path)
        if img is None:
            return image_path
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)
        
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        if output_path is None:
            output_path = image_path.replace(".", "_enhanced.")
        
        cv2.imwrite(output_path, binary)
        return output_path
    
    def _enhance_with_pil(self, image_path: str, output_path: Optional[str] = None) -> str:
        with PILImage.open(image_path) as img:
            from PIL import ImageEnhance, ImageFilter
            
            gray = img.convert("L")
            
            enhancer = ImageEnhance.Contrast(gray)
            enhanced = enhancer.enhance(2.0)
            
            sharpened = enhanced.filter(ImageFilter.SHARPEN)
            
            if output_path is None:
                output_path = image_path.replace(".", "_enhanced.")
            
            sharpened.save(output_path)
            return output_path
