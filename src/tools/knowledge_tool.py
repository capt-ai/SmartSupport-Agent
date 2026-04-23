from langchain.tools import tool
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from pathlib import Path

# 全局向量库
_vectorstore = None

def init_vectorstore():
    """初始化向量数据库"""
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore
    
    knowledge_dir = Path(__file__).parent.parent.parent / "data" / "knowledge"
    vectordb_dir = Path(__file__).parent.parent.parent / "data" / "vectordb"
    
    # 使用ChromaDB内置嵌入 (默认为 SentenceTransformer)
    # 注意：在没有指定 embedding 模型时，Chroma 默认使用 all-MiniLM-L6-v2
    # 为了更好的中文支持，通常建议使用特定的中文模型，但这里先按指南实现
    if vectordb_dir.exists():
        _vectorstore = Chroma(persist_directory=str(vectordb_dir))
    else:
        # 构建向量库
        from langchain_community.document_loaders import DirectoryLoader, TextLoader
        loader = DirectoryLoader(str(knowledge_dir), glob="**/*.txt", loader_cls=TextLoader)
        docs = loader.load()
        # 这里可能需要显式提供 embedding 函数，取决于环境
        # 简单起见，如果环境允许，让 Chroma 自己处理
        _vectorstore = Chroma.from_documents(docs, persist_directory=str(vectordb_dir))
    
    return _vectorstore

@tool
def search_knowledge(query: str) -> str:
    """
    搜索企业知识库，获取退货政策、配送说明等信息。
    
    Args:
        query: 用户问题，如"怎么退货"、"配送范围"
    
    Returns:
        相关政策说明
    """
    vectorstore = init_vectorstore()
    docs = vectorstore.similarity_search(query, k=2)
    
    if not docs:
        return "抱歉，知识库中未找到相关信息，建议转人工客服咨询"
    
    result = "根据企业政策：\n\n"
    for doc in docs:
        result += doc.page_content + "\n\n"
    
    return result

knowledge_tools = [search_knowledge]
