"""用菜谱原文评测三种检索方式的 Hit@3。"""
from pathlib import Path

from modules.data_preparation import DataPreparationModule
from modules.index_construction import IndexConstructionModule
from modules.retrieval_optimization import RetrievalOptimizationModule


ROOT = Path(__file__).resolve().parent
# 每行依次是用户问题、菜谱文件名（不含扩展名）、能支持答案的原文。
CASES = [
    ("酸辣土豆丝切好后，下锅前怎么处理？", "酸辣土豆丝", "去除多余的淀粉，然后对土豆丝焯水 10 秒"),
    ("清蒸南瓜要切多厚？", "清蒸南瓜", "厚度大约 2 cm"),
    ("做清蒸南瓜，蒸锅里要加多少水？", "清蒸南瓜", "1000 ml 饮用水"),
    ("清蒸南瓜用大火要蒸多久？", "清蒸南瓜", "保持大火蒸 **15-20 分钟**"),
    ("清蒸南瓜要切成多大厚度？", "清蒸南瓜", "厚度大约 2 cm"),
]


def first_hit(results, recipe, evidence):
    """返回前三个片段里首个包含指定菜谱证据的名次，未命中则返回 None。"""
    for rank, doc in enumerate(results[:3], start=1):
        if doc.metadata["name"] == recipe and evidence in doc.page_content:
            print(f"{recipe}的路径是{doc.metadata.get('source')}")
            return rank
    return None


def main():
    """在同一份索引和同一组问题上比较三种方法，每题每种方法最多计一次命中。"""
    data = DataPreparationModule(str(ROOT / "data"))
    data.load_document()
    chunks = data._markdown_header_split()
    index = IndexConstructionModule(str(ROOT / "modules/models/bge-small-zh-v1.5"))
    retrieval = RetrievalOptimizationModule(index.build_vector_index(chunks), chunks)
    methods = {
        "向量": retrieval.vector_retriever.invoke,
        "BM25": retrieval.bm25_retriever.invoke,
        "混合": retrieval.hybrid_search,
    }
    hits = dict.fromkeys(methods, 0)
    for question, recipe, evidence in CASES:
        print(f"\n{question}")
        for name, search in methods.items():
            rank = first_hit(search(question), recipe, evidence)
            if rank is None:
                print(f"  {name} 未命中")
            else:
                hits[name] += 1
                print(f"  {name} 第 {rank} 名命中")

    print("\nHit@3 汇总")
    for name, count in hits.items():
        print(f"{name}  {count}/{len(CASES)} = {count / len(CASES):.1%}")


if __name__ == "__main__":
    main()
