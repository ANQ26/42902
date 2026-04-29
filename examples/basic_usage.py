"""
示例代码：本地 AI 多模态文档智能处理系统使用示例

此文件展示了系统的各种使用场景和功能。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from main import DocumentIntelligenceSystem, SystemConfig
from src.exporters.exporter import ExportFormat


def example_basic_usage():
    """
    示例 1: 基本使用 - 处理文档和查询
    """
    print("=" * 60)
    print("示例 1: 基本使用")
    print("=" * 60)
    
    system = DocumentIntelligenceSystem()
    
    print("\n系统已初始化")
    print(f"可用组件: {system.available_components}")
    
    return system


def example_document_processing(system: DocumentIntelligenceSystem):
    """
    示例 2: 文档处理
    """
    print("\n" + "=" * 60)
    print("示例 2: 文档处理")
    print("=" * 60)
    
    sample_text = """
    人工智能（Artificial Intelligence，简称AI）是计算机科学的一个分支，
    它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。
    
    该领域的研究包括机器人、语言识别、图像识别、自然语言处理和专家系统等。
    
    人工智能从诞生以来，理论和技术日益成熟，应用领域也不断扩大。
    可以设想，未来人工智能带来的科技产品，将会是人类智慧的"容器"。
    
    联系人: 张三
    邮箱: zhangsan@example.com
    电话: 13800138000
    日期: 2024年1月15日
    """
    
    with open("temp_sample.txt", "w", encoding="utf-8") as f:
        f.write(sample_text)
    
    try:
        print("\n处理示例文档...")
        document = system.process_document("temp_sample.txt", add_to_index=True)
        
        print(f"\n文档信息:")
        print(f"  文件名: {document.file_name}")
        print(f"  页数: {document.num_pages}")
        print(f"  文本长度: {len(document.full_text)} 字符")
        print(f"  索引中文档块数: {system.get_document_count()}")
    
    finally:
        import os
        if os.path.exists("temp_sample.txt"):
            os.remove("temp_sample.txt")


def example_summarization(system: DocumentIntelligenceSystem):
    """
    示例 3: 文档摘要
    """
    print("\n" + "=" * 60)
    print("示例 3: 文档摘要")
    print("=" * 60)
    
    long_text = """
    机器学习是人工智能的一个分支，它使计算机能够从数据中学习，而无需进行明确的编程。
    
    传统的机器学习算法包括监督学习、无监督学习和强化学习。监督学习使用标记数据来训练模型，
    而无监督学习则从未标记的数据中发现模式。强化学习通过奖励和惩罚来训练智能体。
    
    深度学习是机器学习的一个子领域，它使用多层神经网络来学习数据的复杂表示。
    深度学习在图像识别、自然语言处理和语音识别等领域取得了重大突破。
    
    卷积神经网络（CNN）特别适用于图像识别任务，而循环神经网络（RNN）和变换器（Transformer）
    则常用于序列数据如文本和语音。
    
    机器学习的应用非常广泛，包括推荐系统、欺诈检测、医疗诊断、自动驾驶等。
    随着数据量的增加和计算能力的提高，机器学习正在改变几乎每个行业。
    """
    
    from src.parsers.base import Document, Page
    
    doc = Document(
        file_path="example.txt",
        file_name="example.txt",
        file_type=".txt",
        file_size=len(long_text),
    )
    doc.pages.append(Page(page_number=1, text=long_text))
    
    print("\n生成文档摘要...")
    summary = system.summarize(doc, max_sentences=5)
    
    print(f"\n摘要 ({len(summary.summary)} 字符):")
    print(summary.summary)
    
    if summary.key_points:
        print(f"\n关键点: {', '.join(summary.key_points)}")


def example_structure_extraction(system: DocumentIntelligenceSystem):
    """
    示例 4: 结构化数据提取
    """
    print("\n" + "=" * 60)
    print("示例 4: 结构化数据提取")
    print("=" * 60)
    
    text_with_entities = """
    项目报告
    
    项目名称: AI文档智能处理系统
    项目预算: ￥500,000
    开始日期: 2024-01-01
    结束日期: 2024-12-31
    
    项目团队:
    - 项目经理: 王五 (wangwu@company.com, 13900139000)
    - 技术负责人: 赵六 (zhaoliu@company.com)
    - 开发工程师: 钱七
    
    项目目标:
    1. 实现文档智能解析
    2. 构建RAG检索系统
    3. 集成本地大模型
    
    关键指标:
    - 准确率: 95%
    - 响应时间: < 2秒
    - 支持语言: 中文、英文
    
    更多信息请访问: https://www.example.com/project/ai-docs
    """
    
    from src.parsers.base import Document, Page
    
    doc = Document(
        file_path="project.txt",
        file_name="project.txt",
        file_type=".txt",
        file_size=len(text_with_entities),
    )
    doc.pages.append(Page(page_number=1, text=text_with_entities))
    
    print("\n提取结构化数据...")
    result = system.extract_structure(doc)
    
    print(f"\n提取的实体 ({len(result.entities)} 个):")
    for entity in result.entities[:10]:
        print(f"  [{entity.entity_type:10s}] {entity.text}")
    
    if result.emails:
        print(f"\n提取的邮箱: {', '.join(result.emails)}")
    
    if result.urls:
        print(f"提取的URL: {', '.join(result.urls)}")
    
    if result.dates:
        print(f"提取的日期: {', '.join(result.dates)}")
    
    if result.numbers:
        print(f"提取的数字: {', '.join(result.numbers[:5])}")
    
    if result.key_phrases:
        print(f"\n关键词: {', '.join(result.key_phrases[:10])}")


def example_query(system: DocumentIntelligenceSystem):
    """
    示例 5: RAG 查询
    """
    print("\n" + "=" * 60)
    print("示例 5: RAG 查询")
    print("=" * 60)
    
    print(f"\n当前索引中的文档块数: {system.get_document_count()}")
    
    if system.get_document_count() == 0:
        sample_docs = [
            "机器学习是人工智能的一个分支，使计算机能够从数据中学习。",
            "深度学习使用多层神经网络来学习复杂的数据表示。",
            "RAG（检索增强生成）结合了信息检索和文本生成技术。",
            "向量数据库用于存储和检索高维向量嵌入。",
            "OCR（光学字符识别）用于从图像中提取文本。",
        ]
        
        print("\n添加示例文档到索引...")
        for i, text in enumerate(sample_docs):
            from src.vectorstore.base import VectorDocument
            import numpy as np
            
            embedding = system._embedding_engine.encode(text)
            doc = VectorDocument(
                id=f"sample_{i}",
                text=text,
                vector=embedding,
                metadata={"source": "example"},
            )
            system._vector_store.add_documents([doc], [embedding])
        
        print(f"添加后索引中的文档块数: {system.get_document_count()}")
    
    queries = [
        "什么是机器学习？",
        "RAG是什么技术？",
        "向量数据库有什么用？",
    ]
    
    for query in queries:
        print(f"\n查询: {query}")
        print("-" * 40)
        
        search_result = system.search(query, top_k=2)
        
        print(f"找到 {len(search_result.documents)} 个相关段落:")
        for i, doc in enumerate(search_result.documents):
            print(f"\n  相关度 {i+1}: (分数: {doc.score:.4f})")
            print(f"  内容: {doc.text}")


def example_export(system: DocumentIntelligenceSystem):
    """
    示例 6: 多格式导出
    """
    print("\n" + "=" * 60)
    print("示例 6: 多格式导出")
    print("=" * 60)
    
    from src.parsers.base import Document, Page, Table
    
    doc = Document(
        file_path="report.pdf",
        file_name="report.pdf",
        file_type=".pdf",
        file_size=1024,
        num_pages=2,
    )
    
    doc.pages.append(Page(
        page_number=1,
        text="这是第一页的内容。人工智能正在改变世界。",
    ))
    
    doc.pages.append(Page(
        page_number=2,
        text="这是第二页的内容。机器学习是AI的核心技术。",
        tables=[Table(
            rows=[
                ["项目", "进度", "完成率"],
                ["文档解析", "进行中", "80%"],
                ["RAG系统", "已完成", "100%"],
            ],
            page_number=2,
        )],
    ))
    
    import tempfile
    import os
    
    with tempfile.TemporaryDirectory() as temp_dir:
        formats = [
            (ExportFormat.JSON, "json"),
            (ExportFormat.MARKDOWN, "md"),
            (ExportFormat.CSV, "csv"),
            (ExportFormat.PLAIN_TEXT, "txt"),
            (ExportFormat.HTML, "html"),
        ]
        
        for fmt, ext in formats:
            output_path = os.path.join(temp_dir, f"output.{ext}")
            try:
                result = system.export_results(doc, output_path, format=fmt)
                print(f"导出 {ext.upper()} 格式成功: {result}")
                
                with open(result, "r", encoding="utf-8") as f:
                    content = f.read()
                    print(f"  内容预览: {content[:200]}...")
            except Exception as e:
                print(f"导出 {ext.upper()} 格式失败: {e}")


def example_full_workflow():
    """
    示例 7: 完整工作流程
    """
    print("\n" + "=" * 60)
    print("示例 7: 完整工作流程演示")
    print("=" * 60)
    
    config = SystemConfig(
        vector_db_path="./temp_vectors",
        embedding_model="all-MiniLM-L6-v2",
        use_gpu=False,
    )
    
    print("\n1. 初始化系统...")
    system = DocumentIntelligenceSystem(config=config)
    print(f"   系统初始化完成，组件状态: {system.available_components}")
    
    print("\n2. 处理文档...")
    sample_texts = [
        "RAG（检索增强生成）是一种结合信息检索和文本生成的技术。"
        "它首先从知识库中检索相关文档片段，然后将这些片段作为上下文"
        "提供给大语言模型来生成回答。RAG可以显著提高生成内容的准确性"
        "和相关性，减少幻觉问题。",
        
        "向量数据库是一种专门用于存储和检索高维向量嵌入的数据库。"
        "与传统数据库不同，向量数据库使用近似最近邻（ANN）搜索算法"
        "来高效地查找相似向量。常用的向量数据库包括FAISS、Chroma、"
        "Pinecone等。",
        
        "嵌入（Embedding）是将文本、图像等非结构化数据转换为"
        "高维数值向量的过程。这些向量捕获了原始数据的语义信息，"
        "使得相似内容的向量在向量空间中距离较近。常用的嵌入模型"
        "包括BGE、Sentence-BERT、GPT等。",
    ]
    
    from src.vectorstore.base import VectorDocument
    
    for i, text in enumerate(sample_texts):
        embedding = system._embedding_engine.encode(text)
        doc = VectorDocument(
            id=f"doc_{i}",
            text=text,
            vector=embedding,
            metadata={"topic": ["RAG", "向量数据库", "嵌入"][i]},
        )
        system._vector_store.add_documents([doc], [embedding])
    
    print(f"   已添加 {system.get_document_count()} 个文档块")
    
    print("\n3. 执行查询...")
    query = "什么是RAG技术？它有什么优势？"
    print(f"   查询: {query}")
    
    search_result = system.search(query, top_k=3)
    
    print(f"\n   搜索结果 ({len(search_result.documents)} 个):")
    for i, doc in enumerate(search_result.documents):
        print(f"\n   [{i+1}] 相关度分数: {doc.score:.4f}")
        print(f"       主题: {doc.metadata.get('topic', '未知')}")
        preview = doc.text[:150] + "..." if len(doc.text) > 150 else doc.text
        print(f"       内容: {preview}")
    
    print("\n4. 保存索引...")
    system.save_index()
    print("   索引已保存")
    
    print("\n5. 清空并重新加载索引...")
    original_count = system.get_document_count()
    system.clear_index()
    print(f"   清空后文档数: {system.get_document_count()}")
    
    system.load_index()
    print(f"   重新加载后文档数: {system.get_document_count()}")
    
    import shutil
    import os
    if os.path.exists("./temp_vectors"):
        shutil.rmtree("./temp_vectors")
        print("   临时目录已清理")
    
    print("\n" + "=" * 60)
    print("完整工作流程演示完成")
    print("=" * 60)


def main():
    """
    运行所有示例
    """
    print("\n" + "#" * 60)
    print("# 本地 AI 多模态文档智能处理系统 - 示例代码")
    print("#" * 60)
    
    try:
        system = example_basic_usage()
        
        example_document_processing(system)
        example_summarization(system)
        example_structure_extraction(system)
        example_query(system)
        example_export(system)
        
        example_full_workflow()
        
        print("\n" + "#" * 60)
        print("# 所有示例运行完成")
        print("#" * 60)
        
    except ImportError as e:
        print(f"\n警告: 缺少依赖包 - {e}")
        print("请先安装所需依赖: pip install -r requirements.txt")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
