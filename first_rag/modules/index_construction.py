"""
index_construction.py
功能描述：
作者：chb
创建时间：2026/12/4
"""
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


class IndexConstructionModule:

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", index_save_path: str = "./vector_index"):
        self.model_name = model_name
        self.index_save_path = index_save_path
        self.embeddings = None
        self.vectorstore = None
        self.setup_embeddings()

    def setup_embeddings(self):
        """初始化Embedding模型"""
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": "cuda"},
            encode_kwargs={'normalize_embeddings': True}
        )

    def build_vector_index(self, chunks: List[Document]) -> FAISS:
        """构建FAISS向量索引"""
        if not chunks:
            raise ValueError("文档块列表不能为空")

        # 提取文本内容
        texts = [chunk.page_content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        # 构建向量索引
        self.vectorstore = FAISS.from_texts(
            texts=texts,
            metadatas=metadatas,
            embedding=self.embeddings
        )

        return self.vectorstore

    def similarity_search(self, query: str, top_k: int = 5) -> List[Document]:
        """相似度检索"""
        # 将用户问题转化为向量
        query_vector = self.embeddings.embed_query(query)
        self.vectorstore.similarity_search_by_vector(
            embedding=query_vector,
            k=top_k
        )

        pass

    def save_index(self):
        """保存向量索引"""
        if not self.vectorstore:
            raise ValueError("向量索引尚未构建")

        # 目录存在
        Path(self.index_save_path).mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(self.index_save_path)

    def load_index(self):
        """加载向量索引"""
        if not self.embeddings:
            self.setup_embeddings()

        if not Path(self.index_save_path).exists():
            return None

        index_path = Path(self.index_save_path)
        if not (index_path / "index.faiss").is_file():
            return None
        if not (index_path / "index.pkl").is_file():
            return None

        self.vectorstore = FAISS.load_local(
            embeddings=self.embeddings,
            folder_path=self.index_save_path,
            allow_dangerous_deserialization=True
        )
        return self.vectorstore
