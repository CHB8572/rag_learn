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
from langchain_deepseek import ChatDeepSeek
from modules.GraphDataPreparationModule import GraphDataPreparationModule
from modules.GraphIndexConstructionModule import GraphIndexConstructionModule
from modules.GraphRetrievalModule import GraphRetrievalModule
from modules.QueryUnderstandingModule import QueryUnderstandingModule

load_dotenv(Path(__file__).with_name(".env"))

llm = ChatDeepSeek(
    model="deepseek-flash",
    api_key=os.getenv("DEEPSEEK_API_KEY")
)


def main():
    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])

    # 1.初始化Embedding模型和Milvus连接
    index_construction = GraphIndexConstructionModule()
    # 初始化模型问题理解模块
    query_understanding = QueryUnderstandingModule(llm=llm)

    # 2.加载已经存在的Milvus集合
    index_construction.collection.load()

    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth) as driver:
        retrieval = GraphRetrievalModule(
            embeddings=index_construction.embeddings,
            collection=index_construction.collection,
            driver=driver,
            database=os.getenv("NEO4J_DATABASE") or "neo4j"
        )

        query = "有哪些简单的牛肉菜，需要什么食材呢"

        # 构建用户查询意图
        query_intent = query_understanding.understand_query(query)

        results = retrieval.retrieve(query_intent)

        for index, result in enumerate(results, start=1):
            print(f"第{index}个的食谱id是{result.recipe_id}")
            print(f"第{index}个的食谱名称是{result.name}")
            print(f"{result.name}的难度是{result.difficulty}")
            print(f"{result.name}的种类是{result.category}")
            print(f"{result.name}的描述是{result.description}")
            print(f"{result.name}的分数是{result.score}")
            print(f"{result.name}的食材是{result.ingredients}")
            print(f"{result.name}的步骤是{result.steps}")
            print(f"{result.name}的概述是{result.description}")


if __name__ == "__main__":
    main()
