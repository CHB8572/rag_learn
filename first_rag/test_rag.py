"""
test_rag.py
功能描述：
作者：chb
创建时间：2026/12/8
"""
from modules.data_preparation import DataPreparationModule
from modules.index_construction import IndexConstructionModule
from modules.retrieval_optimization import RetrievalOptimizationModule

# ==========================
# 1. 测试数据准备模块
# ==========================

data_module = DataPreparationModule("./data")

documents = data_module.load_document()
chunks = data_module._markdown_header_split()

print("========== 数据准备测试 ==========")
print(f"共读取了{len(documents)}份文档")
print(f"有{len(chunks)}子文档")

# 查看第一个父文档
print("\n第一个父文档：")
assert len(documents) > 0, "没有加载到文档"

print(documents[0].page_content[:300])
print(documents[0].metadata)

# 查看前3个子文档
for i, chunk in enumerate(chunks[:3], start=1):
    print(f"\n子文档 {i}")
    print(chunk.page_content)
    print(chunk.metadata)

# ==========================
# 2. 测试索引建立模块
# ==========================

print("========== 索引建立测试 ==========")
index_module = IndexConstructionModule(model_name="modules/models/bge-small-zh-v1.5")
# 构建FAISS索引
vector_store = index_module.build_vector_index(chunks)

print(f"索引向量数量:{vector_store.index.ntotal}")
print(f"索引向量维度:{vector_store.index.d}")

# ==========================
# 3. 测试索引检索优化模块
# ==========================
print("========== 索引检索优化测试 ==========")
retrieval_module = RetrievalOptimizationModule(vectorstore=vector_store, chunks=chunks)


def print_results(title, results):
    print(f"\n========== {title} ==========")

    for rank, doc in enumerate(results, start=1):
        print(f"排名：{rank}")
        print(f"名称：{doc.metadata.get('name')}")
        print(f"分类：{doc.metadata.get('category')}")
        print(f"子文档ID：{doc.metadata.get('chunk_id')}")
        print(f"内容：{doc.page_content}")
        print(f"原始路径：{doc.metadata.get("source")}")
        print("-" * 50)


query = "酸辣土豆丝切好后，下锅前怎么处理？"
# 向量检索
vector_results = retrieval_module.vector_retriever.invoke(query)
# bm25检索
bm25_results = retrieval_module.bm25_retriever.invoke(query)
# 混合检索
hybrid_results = retrieval_module.hybrid_search(query)
print_results("向量检索", vector_results)
print_results("BM25检索", bm25_results)
print_results("混合检索", hybrid_results)
