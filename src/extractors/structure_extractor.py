import re
import json
import logging
import time
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Callable
from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps

try:
    import jieba
    import jieba.analyse
    JIEBA_AVAILABLE = True
except ImportError:
    JIEBA_AVAILABLE = False

from ..parsers.base import Document, Page, Table


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def exception_handler(default_return=None, rethrow: bool = False):
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.error(f"Error in {func.__name__}: {str(e)}", exc_info=True)
                if rethrow:
                    raise
                return default_return if default_return is not None else []
        return wrapper
    return decorator


def validate_email(email: str) -> tuple[bool, float]:
    if not email or not isinstance(email, str):
        return False, 0.0
    
    email = email.strip()
    
    basic_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    if not re.match(basic_pattern, email, re.IGNORECASE):
        return False, 0.0
    
    local_part, domain_part = email.rsplit('@', 1)
    
    if len(local_part) > 64:
        return False, 0.0
    if len(domain_part) > 255:
        return False, 0.0
    
    if local_part.startswith('.') or local_part.endswith('.'):
        return False, 0.0
    if '..' in local_part:
        return False, 0.0
    
    common_tlds = {'com', 'net', 'org', 'edu', 'gov', 'cn', 'com.cn', 'net.cn', 
                  'org.cn', 'edu.cn', 'gov.cn', 'io', 'co', 'me', 'tv', 'cc'}
    tld = domain_part.split('.')[-1].lower()
    
    if tld in common_tlds:
        return True, 0.95
    else:
        return True, 0.8


def validate_phone(phone: str) -> tuple[bool, float]:
    if not phone or not isinstance(phone, str):
        return False, 0.0
    
    phone_clean = re.sub(r'[\s\-()\-]', '', phone)
    
    phone_digits = re.sub(r'[^\d]', '', phone_clean)
    
    if len(phone_digits) < 7 or len(phone_digits) > 13:
        return False, 0.0
    
    if phone_clean.startswith('+86') or phone_clean.startswith('86'):
        phone_digits = phone_digits[2:] if phone_clean.startswith('86') else phone_digits[3:]
    
    if len(phone_digits) == 11:
        if phone_digits[0] == '1' and phone_digits[1] in '3456789':
            return True, 0.95
    
    if len(phone_digits) == 10:
        if phone_digits[0] != '0':
            return True, 0.85
    
    if len(phone_digits) in [7, 8]:
        return True, 0.7
    
    return False, 0.0


def validate_id_card(id_card: str) -> tuple[bool, float]:
    if not id_card or not isinstance(id_card, str):
        return False, 0.0
    
    id_card = id_card.strip().upper()
    
    if len(id_card) != 18:
        return False, 0.0
    
    if not re.match(r'^\d{17}[\dX]$', id_card):
        return False, 0.0
    
    year = int(id_card[6:10])
    month = int(id_card[10:12])
    day = int(id_card[12:14])
    
    current_year = datetime.now().year
    if year < 1900 or year > current_year:
        return False, 0.0
    
    if month < 1 or month > 12:
        return False, 0.0
    
    if day < 1 or day > 31:
        return False, 0.0
    
    weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    check_codes = ['1', '0', 'X', '9', '8', '7', '6', '5', '4', '3', '2']
    
    sum_weights = sum(int(id_card[i]) * weights[i] for i in range(17))
    check_index = sum_weights % 11
    
    if id_card[17] == check_codes[check_index]:
        return True, 0.98
    else:
        return True, 0.6


def validate_bank_card(card_num: str) -> tuple[bool, float]:
    if not card_num or not isinstance(card_num, str):
        return False, 0.0
    
    card_clean = re.sub(r'[\s\-]', '', card_num)
    
    if not card_clean.isdigit():
        return False, 0.0
    
    if len(card_clean) < 16 or len(card_clean) > 19:
        return False, 0.0
    
    digits = [int(d) for d in card_clean]
    check_digit = digits[-1]
    payload = digits[:-1]
    
    payload_reversed = payload[::-1]
    
    total = 0
    for i, d in enumerate(payload_reversed):
        if i % 2 == 0:
            doubled = d * 2
            total += doubled if doubled < 10 else doubled - 9
        else:
            total += d
    
    check_calculated = (10 - (total % 10)) % 10
    
    if check_calculated == check_digit:
        confidence = 0.95
    else:
        confidence = 0.5
    
    iin_ranges = {
        '4': ('Visa', 0.9),
        '51': ('MasterCard', 0.9), '52': ('MasterCard', 0.9),
        '53': ('MasterCard', 0.9), '54': ('MasterCard', 0.9),
        '55': ('MasterCard', 0.9),
        '34': ('American Express', 0.9), '37': ('American Express', 0.9),
        '62': ('UnionPay', 0.95),
        '60': ('Discover', 0.8), '65': ('Discover', 0.8),
    }
    
    for prefix, (_, conf) in iin_ranges.items():
        if card_clean.startswith(prefix):
            confidence = max(confidence, conf)
            break
    
    return True, confidence


def validate_date(date_str: str) -> tuple[bool, float, Optional[datetime]]:
    if not date_str or not isinstance(date_str, str):
        return False, 0.0, None
    
    date_str = date_str.strip()
    
    parsed_date = None
    confidence = 0.0
    
    patterns = [
        (r'(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})[日号]?', '%Y-%m-%d', 0.95),
        (r'(\d{4})年(\d{1,2})月', '%Y-%m', 0.9),
        (r'(\d{1,2})[-/月](\d{1,2})[日号]?(?:\s*(\d{4}))?', '%m-%d', 0.7),
    ]
    
    for pattern, fmt, base_conf in patterns:
        match = re.match(pattern, date_str)
        if match:
            groups = match.groups()
            
            try:
                if len(groups) >= 3 and groups[2]:
                    try:
                        parsed_date = datetime(
                            int(groups[0]), 
                            int(groups[1]), 
                            int(groups[2])
                        )
                        confidence = base_conf
                        break
                    except (ValueError, TypeError):
                        pass
                elif len(groups) >= 2:
                    try:
                        parsed_date = datetime(
                            int(groups[0]) if len(groups[0]) == 4 else datetime.now().year,
                            int(groups[1]),
                            1
                        )
                        confidence = base_conf * 0.8
                        break
                    except (ValueError, TypeError):
                        pass
            except Exception:
                continue
    
    if parsed_date:
        current_year = datetime.now().year
        if parsed_date.year < 1900 or parsed_date.year > current_year + 10:
            confidence *= 0.5
        
        return True, confidence, parsed_date
    
    return False, 0.0, None


def validate_money(money_str: str) -> tuple[bool, float, Optional[float]]:
    if not money_str or not isinstance(money_str, str):
        return False, 0.0, None
    
    money_str = money_str.strip()
    
    currency_symbols = {
        '￥': ('CNY', 1.0),
        '¥': ('CNY', 1.0),
        '$': ('USD', 1.0),
        '€': ('EUR', 1.0),
        '£': ('GBP', 1.0),
    }
    
    currency_units = {
        '元': ('CNY', 1.0),
        '美元': ('USD', 1.0),
        '欧元': ('EUR', 1.0),
        '英镑': ('GBP', 1.0),
        '欧元': ('EUR', 1.0),
    }
    
    amount = None
    confidence = 0.0
    found_currency = None
    
    number_pattern = r'(\d+(?:,\d{3})*(?:\.\d{1,2})?'
    match = re.search(number_pattern, money_str)
    
    if match:
        num_str = match.group(1)
        num_clean = num_str.replace(',', '')
        try:
            amount = float(num_clean)
            confidence = 0.8
        except ValueError:
            pass
    
    for symbol, (currency, conf) in currency_symbols.items():
        if symbol in money_str:
            found_currency = currency
            confidence = max(confidence, conf)
            break
    
    for unit, (currency, conf) in currency_units.items():
        if unit in money_str:
            found_currency = currency
            confidence = max(confidence, conf)
            break
    
    if '%' in money_str or '％' in money_str:
        return False, 0.0, None
    
    if amount is not None and confidence > 0:
        return True, confidence, amount
    
    return False, 0.0, None


def validate_url(url: str) -> tuple[bool, float]:
    if not url or not isinstance(url, str):
        return False, 0.0
    
    url = url.strip()
    
    url_pattern = r'^https?://[a-zA-Z0-9]([a-zA-Z0-9\-]*[a-zA-Z0-9])?(\.[a-zA-Z0-9]([a-zA-Z0-9\-]*[a-zA-Z0-9])?)*(:\d+)?(/[^\s<>"{}|\\^`\[\]]*)?$'
    
    if re.match(url_pattern, url):
        confidence = 0.9
        
        common_tlds = {'com', 'net', 'org', 'edu', 'gov', 'cn', 'com.cn', 
                      'net.cn', 'org.cn', 'edu.cn', 'io', 'co', 'me', 'tv', 'cc'}
        
        for tld in common_tlds:
            if f'.{tld}/' in url or f'.{tld}:' in url or url.endswith(f'.{tld}'):
                confidence = 0.95
                break
        
        return True, confidence
    
    return False, 0.0


ENTITY_VALIDATORS: Dict[str, Callable] = {
    'email': validate_email,
    'phone': validate_phone,
    'id_card': validate_id_card,
    'bank_card': validate_bank_card,
    'url': validate_url,
}


@dataclass
class ExtractedEntity:
    text: str
    entity_type: str
    start_index: int
    end_index: int
    confidence: float = 1.0
    page_number: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    validation_passed: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "entity_type": self.entity_type,
            "start_index": self.start_index,
            "end_index": self.end_index,
            "confidence": self.confidence,
            "page_number": self.page_number,
            "metadata": self.metadata,
            "validation_passed": self.validation_passed,
        }


@dataclass
class ExtractedTable:
    table_data: List[List[str]]
    headers: Optional[List[str]] = None
    page_number: Optional[int] = None
    num_rows: int = 0
    num_cols: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    validation_stats: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        self.num_rows = len(self.table_data)
        self.num_cols = len(self.table_data[0]) if self.table_data else 0
        self._validate()
    
    def _validate(self):
        stats = {
            "total_cells": 0,
            "empty_cells": 0,
            "null_cells": 0,
            "rows_with_missing_cells": 0,
            "is_valid": True,
        }
        
        expected_cols = self.num_cols
        
        for row_idx, row in enumerate(self.table_data):
            row_len = len(row)
            if row_len != expected_cols:
                stats["rows_with_missing_cells"] += 1
                stats["is_valid"] = False
            
            for cell in row:
                stats["total_cells"] += 1
                if cell is None:
                    stats["null_cells"] += 1
                    stats["empty_cells"] += 1
                elif isinstance(cell, str) and (cell.strip() == "" or cell in ["NA", "N/A", "null", "NULL", "-"]):
                    stats["empty_cells"] += 1
        
        stats["empty_ratio"] = stats["empty_cells"] / stats["total_cells"] if stats["total_cells"] > 0 else 0.0
        
        if stats["empty_ratio"] > 0.5:
            stats["is_valid"] = False
            stats["warning"] = "表格空值比例过高"
        
        self.validation_stats = stats
    
    def is_valid(self) -> bool:
        return self.validation_stats.get("is_valid", True)
    
    def get_empty_rows(self) -> List[int]:
        empty_rows = []
        for idx, row in enumerate(self.table_data):
            all_empty = all(
                cell is None or 
                (isinstance(cell, str) and cell.strip() == "") 
                for cell in row
            )
            if all_empty:
                empty_rows.append(idx)
        return empty_rows
    
    def remove_empty_rows(self):
        empty_indices = set(self.get_empty_rows())
        self.table_data = [
            row for idx, row in enumerate(self.table_data)
            if idx not in empty_indices
        ]
        self.num_rows = len(self.table_data)
        self._validate()
    
    def normalize_cells(self, empty_value: str = ""):
        normalized = []
        for row in self.table_data:
            new_row = []
            for cell in row:
                if cell is None:
                    new_row.append(empty_value)
                elif isinstance(cell, str):
                    new_row.append(cell.strip())
                else:
                    new_row.append(str(cell))
            normalized.append(new_row)
        self.table_data = normalized
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "table_data": self.table_data,
            "headers": self.headers,
            "page_number": self.page_number,
            "num_rows": self.num_rows,
            "num_cols": self.num_cols,
            "metadata": self.metadata,
            "validation_stats": self.validation_stats,
        }
    
    def to_csv(self, delimiter: str = ",") -> str:
        lines = []
        
        if self.headers:
            lines.append(delimiter.join(f'"{h}"' for h in self.headers))
        
        for row in self.table_data:
            escaped = []
            for cell in row:
                if cell is None:
                    cell_str = ""
                else:
                    cell_str = str(cell).replace('"', '""').replace("\n", " ")
                escaped.append(f'"{cell_str}"')
            line = delimiter.join(escaped)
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
    extraction_stats: Dict[str, Any] = field(default_factory=dict)
    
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
            "extraction_stats": self.extraction_stats,
        }
    
    def get_valid_entities(self, min_confidence: float = 0.5) -> List[ExtractedEntity]:
        return [
            e for e in self.entities
            if e.validation_passed and e.confidence >= min_confidence
        ]
    
    def get_entities_by_type(self, entity_type: str) -> List[ExtractedEntity]:
        return [e for e in self.entities if e.entity_type == entity_type]


class StructureExtractor:
    ENTITY_PATTERNS = {
        "email": r'\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b',
        "url": r'https?://[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:/[^\s<>"{}|\\^`\[\]]*)?',
        "phone": r'(?:\+?86)?\s*1[3-9]\d{1}\s*\d{4}\s*\d{4}|(?:0\d{2,3}[-]?)?\s*\d{3,4}\s*[-]?\s*\d{4}',
        "date": r'\b\d{4}[-/年\s]*\d{1,2}[-/月\s]*\d{1,2}[日号]?|\b\d{4}年\s*\d{1,2}月|\b\d{1,2}[-/月\s]*\d{1,2}[日号]?',
        "money": r'[￥$€£]\s*\d+(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:,\d{3})*(?:\.\d{1,2})?\s*[元美元欧元英镑]',
        "percentage": r'\b\d+(?:\.\d+)?\s*[％%]',
        "id_card": r'\b\d{17}[\dXx]\b',
        "bank_card": r'\b\d{16,19}\b',
    }
    
    DEFAULT_STOPWORDS_CN = {
        "的", "是", "在", "了", "和", "与", "或", "有", "这", "那", "我", "你",
        "他", "她", "它", "们", "中", "为", "以", "及", "等", "被", "把",
        "让", "给", "向", "从", "到", "对", "于", "跟", "同",
        "及", "与其", "不如", "或者", "还是", "要么", "不仅", "而且", "但是",
        "然而", "因此", "所以", "因为", "由于", "既然", "如果", "假如",
        "即使", "虽然", "尽管", "不管", "无论", "只要", "只有", "除非",
        "除了", "之外", "以外", "包括", "包含", "含有", "具有", "拥有",
        "存在", "发生", "出现", "产生", "形成", "成为", "变成", "变得",
        "使得", "导致", "引起", "造成", "影响", "作用", "效果", "结果",
        "一个", "一些", "这个", "那个", "这些", "那些", "什么", "怎么",
        "为什么", "哪里", "何时", "如何", "已经", "正在", "将要", "曾经",
        "可以", "能够", "会", "要", "想", "希望", "可能", "也许", "大概",
        "大约", "几乎", "差不多", "完全", "全部", "所有", "每", "各",
        "任何", "许多", "很多", "不少", "几个", "一些", "部分", "大多数",
        "我们", "你们", "他们", "她们", "它们", "自己", "别人", "人家",
        "上", "下", "左", "右", "前", "后", "里", "外", "内",
        "来", "去", "进", "出", "过", "着", "啊", "吧", "呢", "吗",
        "呀", "哇", "哈", "哎", "唉", "哦", "嗯", "嗨",
        "将", "已", "曾", "正", "再", "又", "也", "还", "就", "才",
        "很", "非常", "特别", "比较", "相当", "比较", "更", "最", "太",
        "真", "好", "坏", "大", "小", "多", "少", "高", "低",
        "新", "旧", "老", "年轻", "第一", "第二", "第三",
    }
    
    DEFAULT_STOPWORDS_EN = {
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
        "just", "also", "now", "this", "that", "these", "those", "i", "you",
        "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
        "my", "your", "his", "her", "our", "their", "mine", "yours",
        "what", "which", "who", "whom", "whose", "whatever", "whichever",
    }
    
    def __init__(
        self,
        llm_service: Optional[Any] = None,
        language: str = "chinese",
        stopwords_path: Optional[str] = None,
        min_entity_confidence: float = 0.5,
        enable_validation: bool = True,
        llm_max_retries: int = 3,
        llm_retry_delay: float = 1.0,
        **kwargs,
    ):
        self.llm_service = llm_service
        self.language = language
        self.stopwords_path = stopwords_path
        self.min_entity_confidence = min_entity_confidence
        self.enable_validation = enable_validation
        self.llm_max_retries = llm_max_retries
        self.llm_retry_delay = llm_retry_delay
        self.kwargs = kwargs
        
        self._compiled_patterns: Dict[str, re.Pattern] = {}
        self._stopwords: set = set()
        self._stopwords_loaded: bool = False
        
        self._init_patterns()
        self._init_stopwords()
    
    def _init_patterns(self):
        logger.info("Initializing entity patterns...")
        try:
            for name, pattern in self.ENTITY_PATTERNS.items():
                self._compiled_patterns[name] = re.compile(pattern, re.IGNORECASE)
            logger.info(f"Initialized {len(self._compiled_patterns)} entity patterns")
        except Exception as e:
            logger.error(f"Failed to initialize patterns: {e}")
            raise
    
    def _init_stopwords(self):
        logger.info("Initializing stopwords...")
        
        self._stopwords = set()
        
        if self.language == "chinese":
            self._stopwords.update(self.DEFAULT_STOPWORDS_CN)
        self._stopwords.update(self.DEFAULT_STOPWORDS_EN)
        
        if self.stopwords_path:
            self._load_stopwords_from_file(self.stopwords_path)
        
        if not self.stopwords_path:
            default_paths = [
                Path("./config/stopwords.txt"),
                Path("./config/stopwords_cn.txt"),
                Path("./stopwords.txt"),
            ]
            
            for path in default_paths:
                if path.exists():
                    self._load_stopwords_from_file(str(path))
                    break
        
        logger.info(f"Loaded {len(self._stopwords)} stopwords")
        self._stopwords_loaded = True
    
    def _load_stopwords_from_file(self, filepath: str):
        try:
            path = Path(filepath)
            if not path.exists():
                logger.warning(f"Stopwords file not found: {filepath}")
                return
            
            loaded_count = 0
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        self._stopwords.add(line)
                        loaded_count += 1
            
            logger.info(f"Loaded {loaded_count} stopwords from {filepath}")
            self._stopwords_loaded = True
            
        except Exception as e:
            logger.error(f"Error loading stopwords from {filepath}: {e}")
    
    def add_stopwords(self, words: List[str]):
        for word in words:
            self._stopwords.add(word.strip().lower())
        logger.info(f"Added {len(words)} custom stopwords")
    
    def remove_stopwords(self, words: List[str]):
        for word in words:
            self._stopwords.discard(word.strip().lower())
    
    @exception_handler(default_return=ExtractionResult())
    def extract(
        self,
        input_data: Union[str, Path, Document],
        extract_entities: bool = True,
        extract_tables: bool = True,
        extract_key_phrases: bool = True,
        per_page_extraction: bool = True,
        **kwargs,
    ) -> ExtractionResult:
        logger.info(f"Starting extraction for input: {type(input_data)}")
        start_time = time.time()
        
        try:
            if isinstance(input_data, (str, Path)):
                document = self._load_document(input_data)
            else:
                document = input_data
            
            if document is None:
                logger.error("Failed to load document")
                return ExtractionResult()
            
            result = ExtractionResult()
            stats = {
                "total_pages": document.num_pages,
                "total_text_length": 0,
                "entities_extracted": 0,
                "entities_validated": 0,
                "tables_extracted": 0,
                "tables_valid": 0,
            }
            
            if per_page_extraction and document.num_pages > 1:
                entities = []
                page_offsets = []
                current_offset = 0
                
                for page_num, page in enumerate(document.pages):
                    page_offsets.append((page_num + 1, current_offset, page.text))
                    stats["total_text_length"] += len(page.text)
                    current_offset += len(page.text) + 2
                
                for page_number, page_offset, page_text in page_offsets:
                    if extract_entities:
                        page_entities = self._extract_entities_with_page(
                            page_text, 
                            page_number,
                            page_offset
                        )
                        entities.extend(page_entities)
                
                result.entities = entities
                stats["entities_extracted"] = len(entities)
                stats["entities_validated"] = len([e for e in entities if e.validation_passed])
            else:
                full_text = document.full_text
                stats["total_text_length"] = len(full_text)
                
                if extract_entities:
                    result.entities = self._extract_entities(full_text)
                    stats["entities_extracted"] = len(result.entities)
                    stats["entities_validated"] = len([
                        e for e in result.entities if e.validation_passed
                    ])
            
            if extract_entities:
                result.dates = self._extract_dates(document.full_text)
                result.numbers = self._extract_numbers(document.full_text)
                result.emails = self._extract_emails(document.full_text)
                result.urls = self._extract_urls(document.full_text)
            
            if extract_tables:
                result.tables = self._extract_tables(document)
                stats["tables_extracted"] = len(result.tables)
                stats["tables_valid"] = len([t for t in result.tables if t.is_valid()])
            
            if extract_key_phrases:
                result.key_phrases = self._extract_key_phrases(document.full_text)
            
            result.metadata = {
                "file_name": document.file_name,
                "file_path": document.file_path,
                "num_pages": document.num_pages,
                "extraction_time": datetime.now().isoformat(),
            }
            
            elapsed_time = time.time() - start_time
            stats["elapsed_time_seconds"] = elapsed_time
            result.extraction_stats = stats
            
            logger.info(
                f"Extraction completed in {elapsed_time:.2f}s. "
                f"Entities: {stats['entities_extracted']} "
                f"(valid: {stats['entities_validated']}), "
                f"Tables: {stats['tables_extracted']} "
                f"(valid: {stats['tables_valid']})"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Extraction failed: {str(e)}", exc_info=True)
            raise
    
    @exception_handler(default_return=None)
    def _load_document(self, file_path: Union[str, Path]) -> Optional[Document]:
        path = Path(file_path)
        
        if not path.exists():
            logger.error(f"File not found: {file_path}")
            return None
        
        file_ext = path.suffix.lower()
        logger.info(f"Loading document: {path.name} (type: {file_ext})")
        
        try:
            if file_ext == ".pdf":
                from ..parsers.pdf_parser import PDFParser
                parser = PDFParser(use_ocr=False)
                return parser.parse(str(path))
            else:
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        content = f.read()
                except UnicodeDecodeError:
                    with open(path, "r", encoding="gbk", errors="ignore") as f:
                        content = f.read()
                
                from ..parsers.base import Document, Page
                document = Document(
                    file_path=str(path),
                    file_name=path.name,
                    file_type=file_ext,
                    file_size=path.stat().st_size,
                    num_pages=1,
                )
                
                page = Page(page_number=1, text=content)
                document.pages.append(page)
                
                return document
                
        except Exception as e:
            logger.error(f"Failed to load document {file_path}: {e}")
            return None
    
    def _extract_entities(self, text: str) -> List[ExtractedEntity]:
        return self._extract_entities_with_page(text, page_number=None, page_offset=0)
    
    def _extract_entities_with_page(
        self, 
        text: str, 
        page_number: Optional[int],
        page_offset: int = 0
    ) -> List[ExtractedEntity]:
        if not text or not text.strip():
            return []
        
        entities = []
        seen_positions = set()
        
        for entity_type, pattern in self._compiled_patterns.items():
            try:
                matches = list(pattern.finditer(text))
                
                for match in matches:
                    match_text = match.group()
                    start = match.start()
                    end = match.end()
                    
                    position_key = (start, end)
                    if position_key in seen_positions:
                        continue
                    seen_positions.add(position_key)
                    
                    confidence = 0.8
                    validation_passed = True
                    metadata = {}
                    
                    if self.enable_validation and entity_type in ENTITY_VALIDATORS:
                        validator = ENTITY_VALIDATORS[entity_type]
                        
                        try:
                            if entity_type == "date":
                                is_valid, conf, parsed = validator(match_text)
                                validation_passed = is_valid
                                confidence = conf
                                if parsed:
                                    metadata["parsed_date"] = parsed.isoformat()
                            elif entity_type == "money":
                                is_valid, conf, amount = validator(match_text)
                                validation_passed = is_valid
                                confidence = conf
                                if amount is not None:
                                    metadata["amount"] = amount
                            else:
                                validation_passed, confidence = validator(match_text)
                            
                        except Exception as e:
                            logger.debug(f"Validation error for {entity_type} '{match_text}': {e}")
                            confidence = 0.5
                    
                    if confidence < self.min_entity_confidence:
                        logger.debug(
                            f"Skipping entity {entity_type} '{match_text}' "
                            f"(confidence: {confidence} < {self.min_entity_confidence})"
                        )
                        continue
                    
                    entity = ExtractedEntity(
                        text=match_text,
                        entity_type=entity_type,
                        start_index=page_offset + start,
                        end_index=page_offset + end,
                        confidence=confidence,
                        page_number=page_number,
                        metadata=metadata,
                        validation_passed=validation_passed,
                    )
                    entities.append(entity)
                    
            except Exception as e:
                logger.error(f"Error extracting {entity_type} entities: {e}")
                continue
        
        entities.sort(key=lambda x: x.start_index)
        
        return entities
    
    def _extract_dates(self, text: str) -> List[str]:
        if not text:
            return []
        
        dates = set()
        
        patterns = [
            r'\b\d{4}[-/年]\s*\d{1,2}[-/月\s]*\d{1,2}[日号]?\b',
            r'\b\d{4}年\s*\d{1,2}月\b',
            r'\b\d{1,2}[-/月\s]*\d{1,2}[日号]?\b',
        ]
        
        for pattern in patterns:
            try:
                matches = re.findall(pattern, text)
                for match in matches:
                    match_clean = match.strip()
                    if match_clean:
                        dates.add(match_clean)
            except Exception as e:
                logger.error(f"Error extracting dates: {e}")
        
        return sorted(list(dates))
    
    def _extract_numbers(self, text: str) -> List[str]:
        if not text:
            return []
        
        numbers = set()
        
        patterns = [
            r'\b\d+(?:,\d{3})*(?:\.\d+)?\b',
        ]
        
        for pattern in patterns:
            try:
                matches = re.findall(pattern, text)
                for match in matches:
                    try:
                        num = float(match.replace(',', ''))
                        if num > 0 and num < 1e15:
                            numbers.add(match)
                    except ValueError:
                        continue
            except Exception as e:
                logger.error(f"Error extracting numbers: {e}")
        
        return sorted(list(numbers))
    
    def _extract_emails(self, text: str) -> List[str]:
        if not text:
            return []
        
        try:
            pattern = r'\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b'
            emails = re.findall(pattern, text, re.IGNORECASE)
            
            valid_emails = []
            for email in emails:
                is_valid, conf = validate_email(email)
                if is_valid and conf >= self.min_entity_confidence:
                    valid_emails.append(email.lower())
            
            return sorted(list(set(valid_emails)))
            
        except Exception as e:
            logger.error(f"Error extracting emails: {e}")
            return []
    
    def _extract_urls(self, text: str) -> List[str]:
        if not text:
            return []
        
        try:
            pattern = r'https?://[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:/[^\s<>"{}|\\^`\[\]]*)?'
            urls = re.findall(pattern, text, re.IGNORECASE)
            
            valid_urls = []
            for url in urls:
                is_valid, conf = validate_url(url)
                if is_valid and conf >= self.min_entity_confidence:
                    valid_urls.append(url.rstrip('/.,;:'))
            
            return sorted(list(set(valid_urls)))
            
        except Exception as e:
            logger.error(f"Error extracting URLs: {e}")
            return []
    
    def _extract_tables(self, document: Document) -> List[ExtractedTable]:
        extracted_tables = []
        
        for page in document.pages:
            try:
                for table in page.tables:
                    try:
                        if not table.rows or len(table.rows) == 0:
                            continue
                        
                        headers = None
                        table_data = [list(row) for row in table.rows]
                        
                        if len(table.rows) > 1:
                            try:
                                first_row = table.rows[0]
                                
                                all_non_empty = True
                                for cell in first_row:
                                    if cell is None:
                                        all_non_empty = False
                                        break
                                    if isinstance(cell, str) and cell.strip() == "":
                                        all_non_empty = False
                                        break
                                
                                if all_non_empty:
                                    all_text = True
                                    for cell in first_row:
                                        if isinstance(cell, str):
                                            try:
                                                float(cell)
                                                all_text = False
                                                break
                                            except ValueError:
                                                continue
                                        else:
                                            all_text = False
                                            break
                                    
                                    if all_text:
                                        headers = list(first_row)
                                        table_data = [list(row) for row in table.rows[1:]]
                                        
                            except Exception as e:
                                logger.warning(f"Error detecting headers: {e}")
                        
                        extracted_table = ExtractedTable(
                            table_data=table_data,
                            headers=headers,
                            page_number=table.page_number,
                            metadata=table.metadata.copy() if table.metadata else {},
                        )
                        
                        if not extracted_table.is_valid():
                            logger.warning(
                                f"Table validation failed on page {table.page_number}: "
                                f"{extracted_table.validation_stats}"
                            )
                        
                        extracted_tables.append(extracted_table)
                        
                    except Exception as e:
                        logger.error(f"Error processing table: {e}")
                        continue
                        
            except Exception as e:
                logger.error(f"Error extracting tables from page {page.page_number}: {e}")
                continue
        
        return extracted_tables
    
    def _extract_key_phrases(self, text: str, top_n: int = 20) -> List[str]:
        if not text or not text.strip():
            return []
        
        logger.info("Extracting key phrases...")
        
        try:
            if JIEBA_AVAILABLE:
                return self._extract_key_phrases_jieba(text, top_n)
            else:
                logger.warning("jieba not available, using simple keyword extraction")
                return self._extract_key_phrases_simple(text, top_n)
        except Exception as e:
            logger.error(f"Error extracting key phrases: {e}")
            return self._extract_key_phrases_simple(text, top_n)
    
    def _extract_key_phrases_jieba(self, text: str, top_n: int) -> List[str]:
        try:
            keywords = jieba.analyse.extract_tags(
                text,
                topK=top_n * 2,
                withWeight=True,
                allowPOS=('n', 'ns', 'nt', 'nz', 'v', 'vn', 'a', 'an')
            )
            
            filtered = []
            for word, weight in keywords:
                word_lower = word.lower()
                if word_lower not in self._stopwords and len(word) >= 2:
                    filtered.append(word)
                    if len(filtered) >= top_n:
                        break
            
            logger.info(f"Extracted {len(filtered)} key phrases with jieba")
            return filtered
            
        except Exception as e:
            logger.error(f"Jieba keyword extraction failed: {e}")
            return self._extract_key_phrases_simple(text, top_n)
    
    def _extract_key_phrases_simple(self, text: str, top_n: int) -> List[str]:
        try:
            words = []
            
            chinese_words = re.findall(r'[\u4e00-\u9fa5]{2,}', text)
            words.extend(chinese_words)
            
            english_words = re.findall(r'[a-zA-Z]{3,}', text.lower())
            words.extend(english_words)
            
            word_freq = {}
            for word in words:
                word_lower = word.lower()
                if word_lower not in self._stopwords and len(word) >= 2:
                    word_freq[word_lower] = word_freq.get(word_lower, 0) + 1
            
            filtered_words = {
                word: freq for word, freq in word_freq.items()
                if freq > 1
            }
            
            sorted_words = sorted(
                filtered_words.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            result = [word for word, _ in sorted_words[:top_n]]
            logger.info(f"Extracted {len(result)} key phrases with simple method")
            return result
            
        except Exception as e:
            logger.error(f"Simple keyword extraction failed: {e}")
            return []
    
    def extract_with_llm(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        max_retries: Optional[int] = None,
        **kwargs,
    ) -> List[ExtractedEntity]:
        if not self.llm_service:
            logger.warning("LLM service not available, falling back to regex extraction")
            return self._extract_entities(text)
        
        max_retries = max_retries or self.llm_max_retries
        
        entity_types_str = ", ".join(entity_types) if entity_types else "所有类型"
        
        prompt = f"""请从以下文本中提取结构化信息。

文本：
{text[:8000]}

请提取以下类型的实体：{entity_types_str}

请严格以JSON格式输出，不要包含任何其他文字说明。
JSON格式如下：
{{
    "entities": [
        {{"text": "实体文本", "type": "实体类型"}}
    ]
}}

注意：
1. 只输出JSON，不要有其他文字
2. 确保JSON格式正确，可以被json.loads解析
3. 如果没有找到实体，输出{{"entities": []}}"""
        
        last_error = None
        for attempt in range(max_retries):
            try:
                logger.info(f"LLM extraction attempt {attempt + 1}/{max_retries}")
                
                response = self.llm_service.generate(
                    prompt,
                    max_tokens=kwargs.get("max_tokens", 2000),
                    temperature=kwargs.get("temperature", 0.1),
                )
                
                entities = self._parse_llm_response(response.text, text)
                
                if entities is not None:
                    logger.info(f"Successfully extracted {len(entities)} entities via LLM")
                    return entities
                
            except Exception as e:
                last_error = e
                logger.warning(
                    f"LLM extraction attempt {attempt + 1} failed: {e}"
                )
                
                if attempt < max_retries - 1:
                    delay = self.llm_retry_delay * (attempt + 1)
                    logger.info(f"Retrying in {delay}s...")
                    import time
                    time.sleep(delay)
        
        logger.error(
            f"LLM extraction failed after {max_retries} attempts. "
            f"Last error: {last_error}"
        )
        
        logger.info("Falling back to regex extraction")
        return self._extract_entities(text)
    
    def _parse_llm_response(
        self, 
        response_text: str, 
        original_text: str
    ) -> Optional[List[ExtractedEntity]]:
        if not response_text or not response_text.strip():
            logger.warning("Empty LLM response")
            return None
        
        json_match = re.search(r'\{[\s\S]*\}', response_text)
        if json_match:
            json_str = json_match.group(0)
        else:
            json_str = response_text.strip()
        
        try:
            result = json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON decode error: {e}")
            logger.warning(f"Raw response: {response_text[:200]}...")
            
            json_str = self._clean_json_response(json_str)
            try:
                result = json.loads(json_str)
            except json.JSONDecodeError:
                return None
        
        if not isinstance(result, dict):
            logger.warning("LLM response is not a dict")
            return None
        
        entities_data = result.get("entities", [])
        
        if not isinstance(entities_data, list):
            logger.warning("Entities is not a list")
            return None
        
        entities = []
        for entity_data in entities_data:
            if not isinstance(entity_data, dict):
                continue
            
            text_val = entity_data.get("text", "")
            entity_type = entity_data.get("type", "unknown")
            
            if not text_val:
                continue
            
            try:
                start_idx = original_text.find(text_val)
                
                if start_idx == -1:
                    import difflib
                    closest_match = self._find_closest_match(text_val, original_text)
                    if closest_match:
                        start_idx = original_text.find(closest_match)
                        text_val = closest_match
                
                if start_idx != -1:
                    end_idx = start_idx + len(text_val)
                    
                    confidence = entity_data.get("confidence", 0.8)
                    if isinstance(confidence, str):
                        confidence = 0.8
                    
                    entity = ExtractedEntity(
                        text=text_val,
                        entity_type=entity_type,
                        start_index=start_idx,
                        end_index=end_idx,
                        confidence=float(confidence),
                        metadata={"source": "llm"},
                        validation_passed=True,
                    )
                    entities.append(entity)
                    
            except Exception as e:
                logger.warning(f"Error processing entity {entity_data}: {e}")
                continue
        
        return entities
    
    def _clean_json_response(self, text: str) -> str:
        lines = text.strip()
        
        if not lines.startswith('{'):
            brace_idx = lines.find('{')
            if brace_idx != -1:
                lines = lines[brace_idx:]
        
        if not lines.endswith('}'):
            brace_idx = lines.rfind('}')
            if brace_idx != -1:
                lines = lines[:brace_idx + 1]
        
        lines = lines.replace("'", '"')
        lines = lines.replace("，", ",")
        lines = lines.replace("：", ":")
        
        return lines
    
    def _find_closest_match(self, target: str, text: str, threshold: float = 0.8) -> Optional[str]:
        import difflib
        
        words = re.findall(r'\S+', text)
        
        for i in range(len(words)):
            for j in range(i + 1, min(i + 5, len(words) + 1)):
                candidate = ' '.join(words[i:j])
                
                similarity = difflib.SequenceMatcher(
                    None, target.lower(), candidate.lower()
                ).ratio()
                
                if similarity >= threshold:
                    return candidate
        
        return None
