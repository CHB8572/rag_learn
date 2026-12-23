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
from modules.GraphRetrievalModule import GraphRetrievalModule
from modules.QueryUnderstandingModule import QueryUnderstandingModule
from modules.ContextBuilderModule import ContextBuilderModule
from modules.GenerationModule import GenerationModule

load_dotenv(Path(__file__).with_name(".env"))

llm = ChatDeepSeek(
    model="deepseek-flash",
    api_key=os.getenv("DEEPSEEK_API_KEY")
)


def main():
    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])

    # 初始化模型问题理解模块
    query_understanding = QueryUnderstandingModule(llm=llm)

    # 创建ContextBuilder对象
    context_builder = ContextBuilderModule()

    # 创建GenerateModule对象
    generation = GenerationModule(llm)
    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth) as driver:
        # 初始化检索模块
        retrieval = GraphRetrievalModule(
            score_threshold=None,
            driver=driver,
            database=os.getenv("NEO4J_DATABASE") or "neo4j"
        )
        while True:
            # 4. 获取用户输入
            query = input("请输入问题：").strip()
            # 5. 判断是否退出
            if query.lower() == "exit":
                break
            # 6. 判断输入是否为空
            if not query:
                print("问题不能为空，请重新输入")
                continue
            # 7. 意图识别
            query_intent = query_understanding.understand_query(query)
            # 8. 检索菜谱
            # 根据用户意图选择对应的检索策略
            results = retrieval.retrieve(query_intent)
            for index, result in enumerate(results):
                score_text = (f"{result.score:.4f}" if result.score is not None else "无相似度")
                print(
                    f"排名：{index} | "
                    f"菜名：{result.name} | "
                    f"相似度：{score_text} | "
                    f"分块类型：{result.matched_chunk_type}"
                )

            # 9. 构建上下文
            context = context_builder.build_context(query_intent, results)
            # 10. 生成并输出回答
            print("大模型的回答是：")
            print(generation.generate(query, context))

            # for index, result in enumerate(results, start=1):
            #     print(f"第{index}个的食谱id是{result.recipe_id}")
            #     print(f"第{index}个的食谱名称是{result.name}")
            #     print(f"{result.name}的难度是{result.difficulty}")
            #     print(f"{result.name}的种类是{result.category}")
            #     print(f"{result.name}的描述是{result.description}")
            #     print(f"{result.name}的分数是{result.score}")
            #     print(f"{result.name}的食材是{result.ingredients}")
            #     print(f"{result.name}的步骤是{result.steps}")
            #     print(f"{result.name}的概述是{result.description}")


if __name__ == "__main__":
    main()
