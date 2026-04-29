import re
import math
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter
import numpy as np


def chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    split_on: List[str] = None,
) -> List[str]:
    if not text or len(text.strip()) == 0:
        return []
    
    if split_on is None:
        split_on = [".", "!", "?", "\n", "。", "！", "？"]
    
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = min(start + chunk_size, text_length)
        
        if end < text_length:
            best_split = end
            for separator in split_on:
                last_pos = text.rfind(separator, start, end)
                if last_pos != -1 and last_pos > start + chunk_size // 2:
                    best_split = last_pos + len(separator)
                    break
            
            if best_split > start:
                end = best_split
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        next_start = end - chunk_overlap
        if next_start <= start or next_start >= text_length - 1:
            break
        
        start = next_start
    
    return chunks


def clean_text(
    text: str,
    remove_extra_newlines: bool = True,
    remove_extra_spaces: bool = True,
    remove_special_chars: bool = False,
    lower_case: bool = False,
) -> str:
    if not text:
        return ""
    
    cleaned = text
    
    if remove_extra_newlines:
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        cleaned = re.sub(r'(\n\s*)+', '\n', cleaned)
    
    if remove_extra_spaces:
        cleaned = re.sub(r' {2,}', ' ', cleaned)
        cleaned = re.sub(r'\t+', ' ', cleaned)
        cleaned = cleaned.strip()
    
    if remove_special_chars:
        cleaned = re.sub(r'[^\w\s\u4e00-\u9fff.,!?。！？，、]', '', cleaned)
    
    if lower_case:
        cleaned = cleaned.lower()
    
    return cleaned


def extract_keywords(
    text: str,
    top_n: int = 10,
    min_word_length: int = 2,
    language: str = "chinese",
) -> List[Tuple[str, int]]:
    if not text or len(text.strip()) == 0:
        return []
    
    stopwords = _get_stopwords(language)
    
    if language == "chinese":
        words = re.findall(r'[\u4e00-\u9fff]{2,}', text)
    else:
        words = re.findall(r'[a-zA-Z]{3,}', text.lower())
    
    filtered_words = [
        word for word in words
        if len(word) >= min_word_length and word not in stopwords
    ]
    
    word_counts = Counter(filtered_words)
    
    return word_counts.most_common(top_n)


def compute_similarity(
    vec1: np.ndarray,
    vec2: np.ndarray,
    metric: str = "cosine",
) -> float:
    if vec1.ndim == 1:
        vec1 = vec1.reshape(1, -1)
    if vec2.ndim == 1:
        vec2 = vec2.reshape(1, -1)
    
    if metric == "cosine":
        norm1 = np.linalg.norm(vec1, axis=1, keepdims=True)
        norm2 = np.linalg.norm(vec2, axis=1, keepdims=True)
        
        norm1[norm1 == 0] = 1e-10
        norm2[norm2 == 0] = 1e-10
        
        similarity = np.dot(vec1, vec2.T) / (norm1 @ norm2.T)
        return float(similarity[0, 0])
    
    elif metric == "dot":
        similarity = np.dot(vec1, vec2.T)
        return float(similarity[0, 0])
    
    elif metric == "euclidean":
        distance = np.linalg.norm(vec1 - vec2)
        similarity = 1.0 / (1.0 + distance)
        return float(similarity)
    
    else:
        raise ValueError(f"Unknown similarity metric: {metric}")


def compute_batch_similarity(
    query_vec: np.ndarray,
    doc_vecs: np.ndarray,
    metric: str = "cosine",
) -> np.ndarray:
    if query_vec.ndim == 1:
        query_vec = query_vec.reshape(1, -1)
    
    if metric == "cosine":
        query_norm = np.linalg.norm(query_vec, axis=1, keepdims=True)
        doc_norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
        
        query_norm[query_norm == 0] = 1e-10
        doc_norms[doc_norms == 0] = 1e-10
        
        similarities = np.dot(query_vec, doc_vecs.T) / (query_norm @ doc_norms.T)
        return similarities.flatten()
    
    elif metric == "dot":
        similarities = np.dot(query_vec, doc_vecs.T)
        return similarities.flatten()
    
    else:
        raise ValueError(f"Unknown similarity metric: {metric}")


def normalize_text(text: str) -> str:
    if not text:
        return ""
    
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("‘", "'").replace("’", "'")
    text = text.replace("【", "[").replace("】", "]")
    text = text.replace("（", "(").replace("）", ")")
    text = text.replace("，", ",")
    text = text.replace("。", ".")
    text = text.replace("！", "!")
    text = text.replace("？", "?")
    text = text.replace("；", ";")
    text = text.replace("：", ":")
    
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text


def detect_language(text: str) -> str:
    if not text:
        return "unknown"
    
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    english_chars = len(re.findall(r'[a-zA-Z]', text))
    
    total_chars = chinese_chars + english_chars
    if total_chars == 0:
        return "unknown"
    
    chinese_ratio = chinese_chars / total_chars
    english_ratio = english_chars / total_chars
    
    if chinese_ratio > 0.5:
        return "chinese"
    elif english_ratio > 0.5:
        return "english"
    else:
        return "mixed"


def _get_stopwords(language: str) -> set:
    if language == "chinese":
        return {
            "的", "是", "在", "了", "和", "与", "或", "有", "这", "那", "我", "你",
            "他", "她", "它", "们", "中", "为", "以", "及", "等", "被", "把",
            "让", "给", "向", "从", "到", "对", "于", "跟", "同", "和", "跟",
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
        }
    else:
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
            "just", "also", "now", "this", "that", "these", "those", "i", "you",
            "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
            "my", "your", "his", "her", "our", "their", "mine", "yours", "his",
            "hers", "ours", "theirs", "what", "which", "who", "whom", "whose",
            "whatever", "whichever", "whoever", "whomever",
        }
