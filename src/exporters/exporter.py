import json
import csv
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from enum import Enum
from datetime import datetime

from ..parsers.base import Document, Table
from ..extractors.structure_extractor import ExtractionResult, ExtractedTable
from ..vectorstore.base import VectorDocument, SearchResult
from ..rag.rag_engine import RAGResponse


class ExportFormat(Enum):
    JSON = "json"
    MARKDOWN = "markdown"
    CSV = "csv"
    EXCEL = "excel"
    PLAIN_TEXT = "txt"
    HTML = "html"


class DataExporter:
    SUPPORTED_FORMATS = [f.value for f in ExportFormat]
    
    def __init__(
        self,
        output_dir: str = "./data/outputs",
        encoding: str = "utf-8",
        indent: int = 2,
        **kwargs,
    ):
        self.output_dir = Path(output_dir)
        self.encoding = encoding
        self.indent = indent
        self.kwargs = kwargs
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def export(
        self,
        data: Any,
        file_path: Optional[str] = None,
        format: Union[str, ExportFormat] = ExportFormat.JSON,
        **kwargs,
    ) -> str:
        if isinstance(format, str):
            format = ExportFormat(format.lower())
        
        if file_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_name = f"export_{timestamp}.{format.value}"
            file_path = str(self.output_dir / file_name)
        
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == ExportFormat.JSON:
            return self._export_json(data, str(path), **kwargs)
        elif format == ExportFormat.MARKDOWN:
            return self._export_markdown(data, str(path), **kwargs)
        elif format == ExportFormat.CSV:
            return self._export_csv(data, str(path), **kwargs)
        elif format == ExportFormat.EXCEL:
            return self._export_excel(data, str(path), **kwargs)
        elif format == ExportFormat.PLAIN_TEXT:
            return self._export_plain_text(data, str(path), **kwargs)
        elif format == ExportFormat.HTML:
            return self._export_html(data, str(path), **kwargs)
        else:
            raise ValueError(f"Unsupported export format: {format}")
    
    def _export_json(self, data: Any, file_path: str, **kwargs) -> str:
        export_data = self._convert_to_serializable(data)
        
        with open(file_path, "w", encoding=self.encoding) as f:
            json.dump(
                export_data,
                f,
                ensure_ascii=False,
                indent=self.indent,
                default=str,
            )
        
        return file_path
    
    def _export_markdown(self, data: Any, file_path: str, **kwargs) -> str:
        md_content = self._convert_to_markdown(data)
        
        with open(file_path, "w", encoding=self.encoding) as f:
            f.write(md_content)
        
        return file_path
    
    def _export_csv(self, data: Any, file_path: str, **kwargs) -> str:
        rows = self._convert_to_rows(data)
        
        with open(file_path, "w", encoding=self.encoding, newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)
        
        return file_path
    
    def _export_excel(self, data: Any, file_path: str, **kwargs) -> str:
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(
                "Excel export requires pandas and openpyxl. "
                "Install with: pip install pandas openpyxl"
            )
        
        if isinstance(data, dict) and "tables" in data:
            with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
                for i, table_data in enumerate(data.get("tables", [])):
                    if isinstance(table_data, dict):
                        rows = table_data.get("table_data", [])
                        headers = table_data.get("headers")
                    elif isinstance(table_data, ExtractedTable):
                        rows = table_data.table_data
                        headers = table_data.headers
                    elif isinstance(table_data, Table):
                        rows = table_data.rows
                        headers = None
                    else:
                        continue
                    
                    if rows:
                        df = pd.DataFrame(rows)
                        if headers:
                            df.columns = headers
                        sheet_name = f"Table_{i + 1}"
                        df.to_excel(writer, sheet_name=sheet_name, index=False, header=bool(headers))
        else:
            rows = self._convert_to_rows(data)
            if rows:
                df = pd.DataFrame(rows[1:], columns=rows[0] if len(rows) > 1 else None)
                df.to_excel(file_path, index=False)
        
        return file_path
    
    def _export_plain_text(self, data: Any, file_path: str, **kwargs) -> str:
        text_content = self._convert_to_text(data)
        
        with open(file_path, "w", encoding=self.encoding) as f:
            f.write(text_content)
        
        return file_path
    
    def _export_html(self, data: Any, file_path: str, **kwargs) -> str:
        html_content = self._convert_to_html(data)
        
        with open(file_path, "w", encoding=self.encoding) as f:
            f.write(html_content)
        
        return file_path
    
    def _convert_to_serializable(self, data: Any) -> Any:
        if isinstance(data, Document):
            return data.to_dict()
        elif isinstance(data, ExtractionResult):
            return data.to_dict()
        elif isinstance(data, SearchResult):
            return data.to_dict()
        elif isinstance(data, RAGResponse):
            return data.to_dict()
        elif isinstance(data, VectorDocument):
            return data.to_dict()
        elif isinstance(data, ExtractedTable):
            return data.to_dict()
        elif isinstance(data, Table):
            return data.to_dict()
        elif isinstance(data, (list, tuple)):
            return [self._convert_to_serializable(item) for item in data]
        elif isinstance(data, dict):
            return {key: self._convert_to_serializable(value) for key, value in data.items()}
        elif hasattr(data, "to_dict"):
            return data.to_dict()
        else:
            return data
    
    def _convert_to_markdown(self, data: Any) -> str:
        lines = []
        
        if isinstance(data, Document):
            lines.append(f"# {data.file_name}")
            lines.append("")
            lines.append(f"**文件路径**: {data.file_path}")
            lines.append(f"**文件类型**: {data.file_type}")
            lines.append(f"**页数**: {data.num_pages}")
            lines.append("")
            lines.append("---")
            lines.append("")
            
            for page in data.pages:
                lines.append(f"## 第 {page.page_number} 页")
                lines.append("")
                
                if page.text:
                    lines.append(page.text)
                    lines.append("")
                
                if page.tables:
                    for i, table in enumerate(page.tables):
                        lines.append(f"### 表格 {i + 1}")
                        lines.append("")
                        lines.append(self._table_to_markdown(table))
                        lines.append("")
        
        elif isinstance(data, ExtractionResult):
            lines.append("# 提取结果")
            lines.append("")
            
            if data.entities:
                lines.append("## 提取的实体")
                lines.append("")
                for entity in data.entities:
                    lines.append(f"- **{entity.entity_type}**: `{entity.text}`")
                lines.append("")
            
            if data.tables:
                lines.append("## 提取的表格")
                lines.append("")
                for i, table in enumerate(data.tables):
                    lines.append(f"### 表格 {i + 1}")
                    lines.append("")
                    lines.append(self._extracted_table_to_markdown(table))
                    lines.append("")
            
            if data.key_phrases:
                lines.append("## 关键词")
                lines.append("")
                lines.append(", ".join(data.key_phrases))
                lines.append("")
        
        elif isinstance(data, RAGResponse):
            lines.append(f"# 问答结果")
            lines.append("")
            lines.append(f"**问题**: {data.query}")
            lines.append("")
            lines.append("## 回答")
            lines.append("")
            lines.append(data.answer)
            lines.append("")
            
            if data.sources:
                lines.append("## 参考来源")
                lines.append("")
                for i, source in enumerate(data.sources):
                    lines.append(f"### 来源 {i + 1}")
                    lines.append("")
                    lines.append(f"**相关度**: {source.score:.4f}")
                    if source.metadata:
                        if "page_number" in source.metadata:
                            lines.append(f"**页码**: {source.metadata['page_number']}")
                        if "file_name" in source.metadata:
                            lines.append(f"**文件**: {source.metadata['file_name']}")
                    lines.append("")
                    lines.append(source.text[:500] + "..." if len(source.text) > 500 else source.text)
                    lines.append("")
        
        elif isinstance(data, (list, tuple)):
            for item in data:
                lines.append(self._convert_to_markdown(item))
                lines.append("")
                lines.append("---")
                lines.append("")
        
        else:
            lines.append(str(data))
        
        return "\n".join(lines)
    
    def _table_to_markdown(self, table: Table) -> str:
        if not table.rows:
            return ""
        
        lines = []
        
        for i, row in enumerate(table.rows):
            cells = [str(cell).replace("|", "\\|").replace("\n", " ") for cell in row]
            line = "| " + " | ".join(cells) + " |"
            lines.append(line)
            
            if i == 0:
                separator = "| " + " | ".join(["---"] * len(row)) + " |"
                lines.append(separator)
        
        return "\n".join(lines)
    
    def _extracted_table_to_markdown(self, table: ExtractedTable) -> str:
        if not table.table_data:
            return ""
        
        lines = []
        
        if table.headers:
            header_cells = [str(h).replace("|", "\\|").replace("\n", " ") for h in table.headers]
            lines.append("| " + " | ".join(header_cells) + " |")
            lines.append("| " + " | ".join(["---"] * len(header_cells)) + " |")
        
        for row in table.table_data:
            cells = [str(cell).replace("|", "\\|").replace("\n", " ") for cell in row]
            line = "| " + " | ".join(cells) + " |"
            lines.append(line)
        
        return "\n".join(lines)
    
    def _convert_to_rows(self, data: Any) -> List[List[str]]:
        rows = []
        
        if isinstance(data, Document):
            rows.append(["页码", "内容"])
            for page in data.pages:
                rows.append([str(page.page_number), page.text])
        
        elif isinstance(data, ExtractionResult) and data.tables:
            if data.tables:
                table = data.tables[0]
                if table.headers:
                    rows.append(table.headers)
                rows.extend(table.table_data)
        
        elif isinstance(data, (list, tuple)):
            if len(data) > 0:
                first_item = data[0]
                if isinstance(first_item, dict):
                    headers = list(first_item.keys())
                    rows.append(headers)
                    for item in data:
                        row = [str(item.get(h, "")) for h in headers]
                        rows.append(row)
        
        return rows
    
    def _convert_to_text(self, data: Any) -> str:
        if isinstance(data, Document):
            return data.full_text
        elif isinstance(data, ExtractionResult):
            parts = []
            if data.entities:
                parts.append("=== 提取的实体 ===")
                for entity in data.entities:
                    parts.append(f"[{entity.entity_type}] {entity.text}")
                parts.append("")
            if data.key_phrases:
                parts.append("=== 关键词 ===")
                parts.append(", ".join(data.key_phrases))
            return "\n".join(parts)
        elif isinstance(data, RAGResponse):
            return f"问题: {data.query}\n\n回答: {data.answer}"
        else:
            return str(data)
    
    def _convert_to_html(self, data: Any) -> str:
        html_parts = [
            "<!DOCTYPE html>",
            "<html>",
            "<head>",
            "<meta charset='UTF-8'>",
            "<meta name='viewport' content='width=device-width, initial-scale=1.0'>",
            "<title>导出结果</title>",
            "<style>",
            "body { font-family: Arial, sans-serif; margin: 20px; line-height: 1.6; }",
            "h1, h2, h3 { color: #333; }",
            "table { border-collapse: collapse; width: 100%; margin: 15px 0; }",
            "th, td { border: 1px solid #ddd; padding: 8px 12px; text-align: left; }",
            "th { background-color: #f2f2f2; font-weight: bold; }",
            "tr:nth-child(even) { background-color: #f9f9f9; }",
            ".entity { background-color: #e8f4fd; padding: 2px 6px; border-radius: 3px; margin: 2px; display: inline-block; }",
            ".entity-type { font-weight: bold; color: #0066cc; }",
            "</style>",
            "</head>",
            "<body>",
        ]
        
        if isinstance(data, Document):
            html_parts.append(f"<h1>{data.file_name}</h1>")
            html_parts.append(f"<p><strong>文件路径:</strong> {data.file_path}</p>")
            html_parts.append(f"<p><strong>文件类型:</strong> {data.file_type}</p>")
            html_parts.append(f"<p><strong>页数:</strong> {data.num_pages}</p>")
            html_parts.append("<hr>")
            
            for page in data.pages:
                html_parts.append(f"<h2>第 {page.page_number} 页</h2>")
                if page.text:
                    html_parts.append(f"<p>{page.text.replace(chr(10), '<br>')}</p>")
                
                if page.tables:
                    for i, table in enumerate(page.tables):
                        html_parts.append(f"<h3>表格 {i + 1}</h3>")
                        html_parts.append(self._table_to_html(table))
        
        elif isinstance(data, ExtractionResult):
            html_parts.append("<h1>提取结果</h1>")
            
            if data.entities:
                html_parts.append("<h2>提取的实体</h2>")
                html_parts.append("<div>")
                for entity in data.entities:
                    html_parts.append(
                        f'<span class="entity">'
                        f'<span class="entity-type">[{entity.entity_type}]</span> '
                        f'{entity.text}</span>'
                    )
                html_parts.append("</div>")
            
            if data.tables:
                html_parts.append("<h2>提取的表格</h2>")
                for i, table in enumerate(data.tables):
                    html_parts.append(f"<h3>表格 {i + 1}</h3>")
                    html_parts.append(self._extracted_table_to_html(table))
            
            if data.key_phrases:
                html_parts.append("<h2>关键词</h2>")
                html_parts.append(f"<p>{', '.join(data.key_phrases)}</p>")
        
        elif isinstance(data, RAGResponse):
            html_parts.append("<h1>问答结果</h1>")
            html_parts.append(f"<p><strong>问题:</strong> {data.query}</p>")
            html_parts.append("<h2>回答</h2>")
            html_parts.append(f"<p>{data.answer.replace(chr(10), '<br>')}</p>")
            
            if data.sources:
                html_parts.append("<h2>参考来源</h2>")
                for i, source in enumerate(data.sources):
                    html_parts.append(f"<h3>来源 {i + 1}</h3>")
                    html_parts.append(f"<p><strong>相关度:</strong> {source.score:.4f}</p>")
                    if source.metadata:
                        if "page_number" in source.metadata:
                            html_parts.append(f"<p><strong>页码:</strong> {source.metadata['page_number']}</p>")
                        if "file_name" in source.metadata:
                            html_parts.append(f"<p><strong>文件:</strong> {source.metadata['file_name']}</p>")
                    html_parts.append(f"<p>{source.text[:500]}...</p>" if len(source.text) > 500 else f"<p>{source.text}</p>")
        
        html_parts.extend(["</body>", "</html>"])
        
        return "\n".join(html_parts)
    
    def _table_to_html(self, table: Table) -> str:
        if not table.rows:
            return ""
        
        html_parts = ["<table>"]
        
        for i, row in enumerate(table.rows):
            tag = "th" if i == 0 else "td"
            html_parts.append("<tr>")
            for cell in row:
                html_parts.append(f"<{tag}>{cell}</{tag}>")
            html_parts.append("</tr>")
        
        html_parts.append("</table>")
        return "\n".join(html_parts)
    
    def _extracted_table_to_html(self, table: ExtractedTable) -> str:
        if not table.table_data:
            return ""
        
        html_parts = ["<table>"]
        
        if table.headers:
            html_parts.append("<tr>")
            for header in table.headers:
                html_parts.append(f"<th>{header}</th>")
            html_parts.append("</tr>")
        
        for row in table.table_data:
            html_parts.append("<tr>")
            for cell in row:
                html_parts.append(f"<td>{cell}</td>")
            html_parts.append("</tr>")
        
        html_parts.append("</table>")
        return "\n".join(html_parts)
    
    def export_document(
        self,
        document: Document,
        output_path: str,
        format: Union[str, ExportFormat] = ExportFormat.JSON,
    ) -> str:
        return self.export(document, output_path, format)
    
    def export_extraction_result(
        self,
        result: ExtractionResult,
        output_path: str,
        format: Union[str, ExportFormat] = ExportFormat.JSON,
    ) -> str:
        return self.export(result, output_path, format)
    
    def export_rag_response(
        self,
        response: RAGResponse,
        output_path: str,
        format: Union[str, ExportFormat] = ExportFormat.MARKDOWN,
    ) -> str:
        return self.export(response, output_path, format)
