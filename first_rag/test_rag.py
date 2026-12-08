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

data_module = DataPreparationModule("/data")

documents = data_module.load_document()
chunks = data_module._markdown_header_split()

print("========== 数据准备测试 ==========")
print(f"共读取了{len(documents)}份文档")
print(f"有{len(chunks)}子文档")

# 查看第一个父文档
print("\n第一个父文档：")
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
index_module = IndexConstructionModule()
# 构建FAISS索引
vector_store = index_module.build_vector_index(chunks)

print(f"索引向量数量:{vector_store.index.notal}")
print(f"索引向量维度:{vector_store.index.d}")









