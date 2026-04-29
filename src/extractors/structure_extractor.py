import re
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass, field
from datetime import datetime

from ..parsers.base import Document, Table


@dataclass
class ExtractedEntity:
    text: str
    entity_type: str
    start_index: int
    end_index: int
    confidence: float = 1.0
    page_number: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "entity_type": self.entity_type,
            "start_index": self.start_index,
            "end_index": self.end_index,
            "confidence": self.confidence,
            "page_number": self.page_number,
            "metadata": self.metadata,
        }


@dataclass
class ExtractedTable:
    table_data: List[List[str]]
    headers: Optional[List[str]] = None
    page_number: Optional[int] = None
    num_rows: int = 0
    num_cols: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        self.num_rows = len(self.table_data)
        self.num_cols = len(self.table_data[0]) if self.table_data else 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "table_data": self.table_data,
            "headers": self.headers,
            "page_number": self.page_number,
            "num_rows": self.num_rows,
            "num_cols": self.num_cols,
            "metadata": self.metadata,
        }
    
    def to_csv(self, delimiter: str = ",") -> str:
        lines = []
        
        if self.headers:
            lines.append(delimiter.join(f'"{h}"' for h in self.headers))
        
        for row in self.table_data:
            escaped = [str(cell).replace('"', '""').replace("\n", " ") for cell in row]
            line = delimiter.join(f'"{cell}"' for cell in escaped)
            lines.append(line)
        
        return "\n".join(lines)


@dataclass
class ExtractionResult:
    entities: List[ExtractedEntity] = field(default_factory=list)
    tables: List[ExtractedTable] = field(default_factory=list)
    key_phrases: List[str] = field(default_factory=list)
    dates: List[str] = field(default_factory=list)
    numbers: List[str] = field(default_factory=list)
    emails: List[str] = field(default_factory=list)
    urls: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "entities": [e.to_dict() for e in self.entities],
            "tables": [t.to_dict() for t in self.tables],
            "key_phrases": self.key_phrases,
            "dates": self.dates,
            "numbers": self.numbers,
            "emails": self.emails,
            "urls": self.urls,
            "metadata": self.metadata,
        }


class StructureExtractor:
    ENTITY_PATTERNS = {
        "email": r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}',
        "url": r'https?://[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:/[^\s]*)?',
        "phone": r'(?:\+?86)?1[3-9]\d{9}|(?:0\d{2,3}-?)?\d{7,8}',
        "date": r'\d{4}[-/年]\d{1,2}[-/月]\d{1,2}[日号]?|\d{1,2}[-/月]\d{1,2}[日号]?(?:\d{4})?',
        "money": r'[￥$€£]\s?\d+(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:,\d{3})*(?:\.\d{1,2})?\s?[元美元欧元英镑]',
        "percentage": r'\d+(?:\.\d+)?\s*[％%]',
        "id_card": r'\d{17}[\dXx]',
        "bank_card": r'\d{16,19}',
    }
    
    def __init__(
        self,
        llm_service: Optional[Any] = None,
        language: str = "chinese",
        **kwargs,
    ):
        self.llm_service = llm_service
        self.language = language
        self.kwargs = kwargs
        self._compiled_patterns = {
            name: re.compile(pattern, re.IGNORECASE)
            for name, pattern in self.ENTITY_PATTERNS.items()
        }
    
    def extract(
        self,
        input_data: Union[str, Path, Document],
        extract_entities: bool = True,
        extract_tables: bool = True,
        extract_key_phrases: bool = True,
        **kwargs,
    ) -> ExtractionResult:
        if isinstance(input_data, (str, Path)):
            document = self._load_document(input_data)
        else:
            document = input_data
        
        result = ExtractionResult()
        
        full_text = document.full_text
        
        if extract_entities:
            result.entities = self._extract_entities(full_text)
            result.dates = self._extract_dates(full_text)
            result.numbers = self._extract_numbers(full_text)
            result.emails = self._extract_emails(full_text)
            result.urls = self._extract_urls(full_text)
        
        if extract_tables:
            result.tables = self._extract_tables(document)
        
        if extract_key_phrases:
            result.key_phrases = self._extract_key_phrases(full_text)
        
        result.metadata = {
            "file_name": document.file_name,
            "file_path": document.file_path,
            "num_pages": document.num_pages,
            "extraction_time": datetime.now().isoformat(),
        }
        
        return result
    
    def _load_document(self, file_path: Union[str, Path]) -> Document:
        path = Path(file_path)
        file_ext = path.suffix.lower()
        
        if file_ext == ".pdf":
            from ..parsers.pdf_parser import PDFParser
            parser = PDFParser()
            return parser.parse(str(path))
        else:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            
            document = Document(
                file_path=str(path),
                file_name=path.name,
                file_type=file_ext,
                file_size=path.stat().st_size,
                num_pages=1,
            )
            
            from ..parsers.base import Page
            page = Page(page_number=1, text=content)
            document.pages.append(page)
            
            return document
    
    def _extract_entities(self, text: str) -> List[ExtractedEntity]:
        entities = []
        
        for entity_type, pattern in self._compiled_patterns.items():
            matches = pattern.finditer(text)
            for match in matches:
                entity = ExtractedEntity(
                    text=match.group(),
                    entity_type=entity_type,
                    start_index=match.start(),
                    end_index=match.end(),
                    confidence=0.9,
                )
                entities.append(entity)
        
        return entities
    
    def _extract_dates(self, text: str) -> List[str]:
        dates = set()
        
        patterns = [
            r'\d{4}[-/年]\d{1,2}[-/月]\d{1,2}[日号]?',
            r'\d{4}年\d{1,2}月',
            r'\d{1,2}[-/月]\d{1,2}[日号]?',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                dates.add(match)
        
        return sorted(list(dates))
    
    def _extract_numbers(self, text: str) -> List[str]:
        numbers = set()
        
        patterns = [
            r'\d+(?:,\d{3})*(?:\.\d+)?',
            r'[￥$€£]\s?\d+(?:,\d{3})*(?:\.\d{1,2})?',
            r'\d+(?:,\d{3})*(?:\.\d{1,2})?\s?[元美元欧元英镑％%]',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                numbers.add(match)
        
        return sorted(list(numbers))
    
    def _extract_emails(self, text: str) -> List[str]:
        pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        emails = re.findall(pattern, text)
        return sorted(list(set(emails)))
    
    def _extract_urls(self, text: str) -> List[str]:
        pattern = r'https?://[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:/[^\s<>"{}|\\^`\[\]]*)?'
        urls = re.findall(pattern, text)
        return sorted(list(set(urls)))
    
    def _extract_tables(self, document: Document) -> List[ExtractedTable]:
        extracted_tables = []
        
        for page in document.pages:
            for table in page.tables:
                if table.rows and len(table.rows) > 0:
                    headers = None
                    table_data = table.rows
                    
                    if len(table.rows) > 1:
                        first_row = table.rows[0]
                        is_header = all(
                            isinstance(cell, str) and len(cell.strip()) > 0
                            for cell in first_row
                        )
                        if is_header:
                            headers = first_row
                            table_data = table.rows[1:]
                    
                    extracted_table = ExtractedTable(
                        table_data=table_data,
                        headers=headers,
                        page_number=table.page_number,
                        metadata=table.metadata,
                    )
                    extracted_tables.append(extracted_table)
        
        return extracted_tables
    
    def _extract_key_phrases(self, text: str, top_n: int = 20) -> List[str]:
        if not text or len(text.strip()) == 0:
            return []
        
        words = re.findall(r'[\u4e00-\u9fa5]{2,}|[a-zA-Z]{3,}', text)
        
        word_freq = {}
        for word in words:
            word_lower = word.lower()
            if len(word_lower) >= 2:
                word_freq[word_lower] = word_freq.get(word_lower, 0) + 1
        
        stopwords = self._get_stopwords()
        filtered_words = {
            word: freq for word, freq in word_freq.items()
            if word not in stopwords and freq > 1
        }
        
        sorted_words = sorted(filtered_words.items(), key=lambda x: x[1], reverse=True)
        
        return [word for word, _ in sorted_words[:top_n]]
    
    def _get_stopwords(self) -> set:
        return {
            "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "must", "shall", "can", "need", "dare",
            "and", "or", "but", "if", "because", "as", "until", "while", "of",
            "at", "by", "for", "with", "about", "against", "between", "into",
            "through", "during", "before", "after", "above", "below", "to", "from",
            "up", "down", "in", "out", "on", "off", "over", "under", "again",
            "further", "then", "once", "here", "there", "when", "where", "why",
            "how", "all", "each", "few", "more", "most", "other", "some", "such",
            "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
            "just", "also", "now", "我们", "你们", "他们", "她们", "它们", "的",
            "是", "在", "了", "和", "与", "或", "有", "这", "那", "我", "你",
            "他", "她", "它", "们", "中", "为", "以", "及", "等", "被", "把",
            "让", "给", "向", "从", "到", "对", "于", "跟", "同", "和", "跟",
            "及", "与其", "不如", "或者", "还是", "要么", "不仅", "而且", "但是",
            "然而", "因此", "所以", "因为", "由于", "既然", "如果", "假如",
            "即使", "虽然", "尽管", "不管", "无论", "只要", "只有", "除非",
            "除了", "之外", "以外", "包括", "包含", "含有", "具有", "拥有",
            "存在", "发生", "出现", "产生", "形成", "成为", "变成", "变得",
            "使得", "导致", "引起", "造成", "影响", "作用", "效果", "结果",
        }
    
    def extract_with_llm(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        **kwargs,
    ) -> List[ExtractedEntity]:
        if not self.llm_service:
            return self._extract_entities(text)
        
        entity_types_str = ", ".join(entity_types) if entity_types else "所有类型"
        
        prompt = f"""请从以下文本中提取结构化信息。

文本：
{text[:8000]}

请提取以下类型的实体：{entity_types_str}

请以JSON格式输出，格式如下：
{{
    "entities": [
        {{"text": "实体文本", "type": "实体类型"}}
    ]
}}"""
        
        response = self.llm_service.generate(prompt, max_tokens=1000, **kwargs)
        
        entities = []
        try:
            import json
            result = json.loads(response.text)
            if "entities" in result:
                for i, entity_data in enumerate(result["entities"]):
                    entity = ExtractedEntity(
                        text=entity_data.get("text", ""),
                        entity_type=entity_data.get("type", "unknown"),
                        start_index=0,
                        end_index=0,
                        confidence=0.8,
                    )
                    entities.append(entity)
        except:
            pass
        
        return entities
