import io
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Tuple
from dataclasses import dataclass, field


try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

try:
    from PIL import Image as PILImage
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


@dataclass
class OCRTextLine:
    text: str
    confidence: float
    bbox: List[Tuple[float, float]]
    page_number: Optional[int] = None


@dataclass
class OCRResult:
    text: str
    lines: List[OCRTextLine] = field(default_factory=list)
    confidence: float = 0.0
    tables: List[List[List[str]]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "lines": [
                {
                    "text": line.text,
                    "confidence": line.confidence,
                    "bbox": line.bbox,
                    "page_number": line.page_number,
                }
                for line in self.lines
            ],
            "confidence": self.confidence,
            "tables": self.tables,
            "metadata": self.metadata,
        }


class OCREngine:
    SUPPORTED_ENGINES = ["paddleocr", "easyocr"]
    
    def __init__(
        self,
        engine: str = "paddleocr",
        language: str = "ch",
        use_gpu: bool = True,
        det_model_dir: Optional[str] = None,
        rec_model_dir: Optional[str] = None,
        cls_model_dir: Optional[str] = None,
        use_angle_cls: bool = True,
        **kwargs,
    ):
        self.engine = engine.lower()
        self.language = language
        self.use_gpu = use_gpu
        self.det_model_dir = det_model_dir
        self.rec_model_dir = rec_model_dir
        self.cls_model_dir = cls_model_dir
        self.use_angle_cls = use_angle_cls
        self.kwargs = kwargs
        
        self._ocr_instance = None
        self._initialize_engine()
    
    def _initialize_engine(self):
        if self.engine == "paddleocr":
            if not PADDLEOCR_AVAILABLE:
                raise ImportError(
                    "PaddleOCR is not installed. Install with: "
                    "pip install paddlepaddle paddleocr"
                )
            self._init_paddleocr()
        elif self.engine == "easyocr":
            if not EASYOCR_AVAILABLE:
                raise ImportError(
                    "EasyOCR is not installed. Install with: "
                    "pip install easyocr"
                )
            self._init_easyocr()
        else:
            raise ValueError(
                f"Unsupported OCR engine: {self.engine}. "
                f"Supported engines: {self.SUPPORTED_ENGINES}"
            )
    
    def _init_paddleocr(self):
        lang_map = {
            "ch": "ch",
            "en": "en",
            "chinese": "ch",
            "english": "en",
            "ch_en": "ch",
        }
        
        ocr_lang = lang_map.get(self.language, self.language)
        
        paddle_kwargs = {
            "lang": ocr_lang,
            "use_angle_cls": self.use_angle_cls,
            "show_log": False,
        }
        
        if self.det_model_dir:
            paddle_kwargs["det_model_dir"] = self.det_model_dir
        if self.rec_model_dir:
            paddle_kwargs["rec_model_dir"] = self.rec_model_dir
        if self.cls_model_dir:
            paddle_kwargs["cls_model_dir"] = self.cls_model_dir
        
        if not self.use_gpu:
            import os
            os.environ["FLAGS_use_gpu"] = "0"
        
        self._ocr_instance = PaddleOCR(**paddle_kwargs)
    
    def _init_easyocr(self):
        lang_map = {
            "ch": "ch_sim",
            "en": "en",
            "chinese": "ch_sim",
            "english": "en",
            "ch_en": ["ch_sim", "en"],
        }
        
        ocr_lang = lang_map.get(self.language, self.language)
        if isinstance(ocr_lang, str):
            ocr_lang = [ocr_lang]
        
        self._ocr_instance = easyocr.Reader(
            ocr_lang,
            gpu=self.use_gpu,
            verbose=False,
        )
    
    def extract_text(
        self,
        image_input: Union[str, bytes, "PILImage.Image"],
        **kwargs,
    ) -> OCRResult:
        if isinstance(image_input, str):
            image_path = Path(image_input)
            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {image_input}")
            return self._extract_from_file(image_input, **kwargs)
        elif isinstance(image_input, bytes):
            return self._extract_from_bytes(image_input, **kwargs)
        elif PIL_AVAILABLE and isinstance(image_input, PILImage.Image):
            return self._extract_from_pil_image(image_input, **kwargs)
        else:
            raise ValueError(
                "Unsupported image input type. Expected str, bytes, or PIL Image."
            )
    
    def _extract_from_file(self, image_path: str, **kwargs) -> OCRResult:
        if self.engine == "paddleocr":
            return self._extract_paddleocr(image_path, **kwargs)
        else:
            return self._extract_easyocr(image_path, **kwargs)
    
    def _extract_from_bytes(self, image_bytes: bytes, **kwargs) -> OCRResult:
        if PIL_AVAILABLE:
            with PILImage.open(io.BytesIO(image_bytes)) as img:
                return self._extract_from_pil_image(img, **kwargs)
        else:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                f.write(image_bytes)
                temp_path = f.name
            try:
                return self._extract_from_file(temp_path, **kwargs)
            finally:
                import os
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
    
    def _extract_from_pil_image(self, image: "PILImage.Image", **kwargs) -> OCRResult:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            image.save(f, format="PNG")
            temp_path = f.name
        try:
            return self._extract_from_file(temp_path, **kwargs)
        finally:
            import os
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def _extract_paddleocr(self, image_path: str, **kwargs) -> OCRResult:
        result = self._ocr_instance.ocr(image_path, cls=self.use_angle_cls)
        
        lines = []
        full_text_parts = []
        total_confidence = 0.0
        confidence_count = 0
        
        if result and result[0]:
            for line in result[0]:
                if line:
                    bbox = line[0]
                    text_info = line[1]
                    if text_info:
                        text = text_info[0]
                        confidence = text_info[1]
                        
                        text_line = OCRTextLine(
                            text=text,
                            confidence=confidence,
                            bbox=bbox,
                        )
                        lines.append(text_line)
                        full_text_parts.append(text)
                        total_confidence += confidence
                        confidence_count += 1
        
        avg_confidence = total_confidence / confidence_count if confidence_count > 0 else 0.0
        
        return OCRResult(
            text="\n".join(full_text_parts),
            lines=lines,
            confidence=avg_confidence,
            metadata={
                "engine": "paddleocr",
                "language": self.language,
                "image_path": image_path,
            },
        )
    
    def _extract_easyocr(self, image_path: str, **kwargs) -> OCRResult:
        result = self._ocr_instance.readtext(image_path)
        
        lines = []
        full_text_parts = []
        total_confidence = 0.0
        confidence_count = 0
        
        for detection in result:
            bbox = detection[0]
            text = detection[1]
            confidence = detection[2]
            
            text_line = OCRTextLine(
                text=text,
                confidence=confidence,
                bbox=bbox,
            )
            lines.append(text_line)
            full_text_parts.append(text)
            total_confidence += confidence
            confidence_count += 1
        
        avg_confidence = total_confidence / confidence_count if confidence_count > 0 else 0.0
        
        return OCRResult(
            text="\n".join(full_text_parts),
            lines=lines,
            confidence=avg_confidence,
            metadata={
                "engine": "easyocr",
                "language": self.language,
                "image_path": image_path,
            },
        )
    
    def recognize_table(
        self,
        image_input: Union[str, bytes, "PILImage.Image"],
        **kwargs,
    ) -> List[List[str]]:
        ocr_result = self.extract_text(image_input, **kwargs)
        
        if not ocr_result.lines:
            return []
        
        lines_by_row = {}
        for line in ocr_result.lines:
            if line.bbox and len(line.bbox) >= 2:
                y_center = (line.bbox[0][1] + line.bbox[2][1]) / 2
                row_key = round(y_center / 20) * 20
                
                if row_key not in lines_by_row:
                    lines_by_row[row_key] = []
                
                x_center = (line.bbox[0][0] + line.bbox[1][0]) / 2
                lines_by_row[row_key].append((x_center, line.text))
        
        table = []
        sorted_rows = sorted(lines_by_row.keys())
        
        for row_key in sorted_rows:
            row_items = sorted(lines_by_row[row_key], key=lambda x: x[0])
            row = [item[1] for item in row_items]
            table.append(row)
        
        return table
    
    @property
    def available_engines(self) -> List[str]:
        engines = []
        if PADDLEOCR_AVAILABLE:
            engines.append("paddleocr")
        if EASYOCR_AVAILABLE:
            engines.append("easyocr")
        return engines
