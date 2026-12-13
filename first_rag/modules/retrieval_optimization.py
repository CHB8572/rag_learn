"""
retrieval_optimization.py
功能描述：
作者：chb
创建时间：2026/12/8
"""
from typing import List, Dict, Any
import jieba
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


class RetrievalOptimizationModule:
    """检索优化模块 负责混合检索和过滤"""

    def __init__(self, vectorstore: FAISS, chunks: List[Document]):
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.setup_retrievers()

    def setup_retrievers(self):
        """设置向量检索器和BM25检索器"""
        # 向量检索器
        self.vector_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        # BM25检索器（用jieba对中文分词，默认的空格分词对中文无效）
        self.bm25_retriever = BM25Retriever.from_documents(
            self.chunks,
            k=5,
            preprocess_func=jieba.lcut
        )

    def hybrid_search(self, query: str, top_k: int = 3) -> List[Document]:
        """混合检索 - 结合向量检索和BM25检索，使用PRF重排"""
        # 分别获取向量检索和BM25检索结果
        # vector_docs = self.vector_retriever.get_relevant_documents(query)
        # bm25_docs = self.bm25_retriever.get_relevant_documents(query)
        vector_docs = self.vector_retriever.invoke(query)
        bm25_docs = self.bm25_retriever.invoke(query)

        # 使用RRF重排
        reranked_docs = self._rrf_rerank(vector_docs, bm25_docs)
        return reranked_docs[:top_k]

    def _rrf_rerank(self, vector_results: List[Document], bm25_results: List[Document]) -> List[Document]:
        """RRF(Reciprocal Rank Fusion)重排"""
        # RRF融合算法，用 chunk_id 标识文档（两路检索返回的是不同的 Document 对象）
        rrf_scores = {}
        k = 60  # RRF算法
        # 计算向量检索的RRF分数
        for rank, doc in enumerate(vector_results):
            chunk_id = doc.metadata["chunk_id"]
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1/(k+rank+1)

        # 计算BM25检索的RRF分数
        for rank, doc in enumerate(bm25_results):
            chunk_id = doc.metadata["chunk_id"]
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1/(k+rank+1)

        # 合并所有文档并按RRF分数排序
        all_docs = {}
        for doc in vector_results + bm25_results:
            all_docs[doc.metadata["chunk_id"]] = doc
        sorted_docs = sorted(all_docs.items(),
                             key=lambda x: rrf_scores.get(x[0], 0),
                             reverse=True)

        return [doc for _, doc in sorted_docs]

    def metadata_filtered_search(self, query: str, filters: Dict[str, Any], top_k: int = 5) -> List[Document]:
        """基于元数据过滤的检索"""
        # 先进行向量检索
        vector_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k*3, "filter": filters}
        )
        results = vector_retriever.invoke(query)
        return results[:top_k]
