"""
main.py
功能描述：预览一份从知识图谱生成的菜谱文档。
作者：chb
创建时间：2026/12/15
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

from modules.GraphDataPreparationModule import GraphDataPreparationModule
from modules.GraphIndexConstructionModule import GraphIndexConstructionModule
from modules.GraphRetrievalModule import GraphRetrievalModule


def main():
    load_dotenv(Path(__file__).with_name(".env"))
    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])

    # 1.初始化Embedding模型和Milvus连接
    index_construction = GraphIndexConstructionModule()

    # 2.加载已经存在的Milvus集合
    index_construction.collection.load()

    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth) as driver:
        retrieval = GraphRetrievalModule(
            embeddings=index_construction.embeddings,
            collection=index_construction.collection,
            driver=driver,
            database=os.getenv("NEO4J_DATABASE") or "neo4j"
        )
        # 4.执行混合检索
        results = retrieval.hybrid_search(
            query="咖喱炒蟹需要哪些食材？",
            top_k=3
        )

        # 5.查看混合检索结果
        for index, result in enumerate(results, start=1):
            print(f"第{index}条结果")
            print(f"菜名：{result['name']}")
            print(f"相似度：{result['score']:.4f}")
            print(f"食材：{result['ingredients']}")
            print(f"步骤：{result['steps']}")
            print("-" * 50)


if __name__ == "__main__":
    main()
