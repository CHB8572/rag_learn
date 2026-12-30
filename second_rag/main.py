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
from modules.ConversationMemoryModule import ConversationMemoryModule
from modules.GenerationModule import GenerationModule
from openai import (
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    AuthenticationError
)
from neo4j.exceptions import ServiceUnavailable
from pymilvus.exceptions import MilvusException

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

    # 构建ConversationMemoryModule对象
    conversation_memory = ConversationMemoryModule()

    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth) as driver:
        # 初始化检索模块
        retrieval = GraphRetrievalModule(
            score_threshold=None,
            driver=driver,
            database=os.getenv("NEO4J_DATABASE") or "neo4j"
        )
        while True:

            try:
                # 问答流程
                # 4. 获取用户输入和历史对话记忆
                query = input("请输入问题：").strip()

                # 5. 判断是否退出
                if query.lower() == "exit":
                    break
                # 5.1 判断是否清空历史记忆
                if query.lower() == "clear":
                    conversation_memory.clear()
                    print("历史记忆已清空")
                    continue

                # 6. 判断输入是否为空
                if not query:
                    print("问题不能为空，请重新输入")
                    continue
                history = conversation_memory.get_history()
                # 7. 意图识别
                query_intent = query_understanding.understand_query(query, history)
                # 7.1 判断是否需要向用户追问
                if query_intent.clarification_question:
                    # 输出澄清问题
                    print(f"请输入：{query_intent.clarification_question}")
                    # 将用户问题和AI澄清问题保存到历史记录
                    conversation_memory.add_turn(query, query_intent.clarification_question)
                    # 跳过本轮剩余流程，等待用户下一次输入
                    continue

                # 8. 检索菜谱
                # 根据用户意图选择对应的检索策略
                retrieval_response = retrieval.retrieve(query_intent)
                if retrieval_response.status == "success":
                    results = retrieval_response.results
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
                    print(f"构建的上下文是{context}")
                    # 10. 生成并输出回答并记录到历史记录里

                    llm_results = generation.generate(query, context, history)
                    conversation_memory.add_turn(query, llm_results)
                    print(f"大模型的回答是：{llm_results}")
                elif retrieval_response.status == "ambiguous":
                    # 获取名称匹配产生的候选菜谱
                    candidates = retrieval_response.candidates

                    candidate_context = "\n".join(
                        f"{index}. {candidate.name}"
                        for index, candidate in enumerate(candidates, start=1)
                    )
                    clarification_question = (
                        f"找到多个相关菜谱，请问您想了解哪一道？\n"
                        f"{candidate_context}"
                    )
                    print(clarification_question)
                    conversation_memory.add_turn(query, clarification_question)

                elif retrieval_response.status == "not_found":
                    # 未检索到可靠菜谱时，直接返回提示，避免无意义的大模型调用
                    answer = "抱歉，暂时没有检索到相关的菜谱信息。"
                    print(answer)
                    # 保留本轮对话，支持用户继续追问
                    conversation_memory.add_turn(query, answer)
                    continue

            except (KeyboardInterrupt, EOFError):
                print("用户主动终止程序")
                break

            except APITimeoutError:
                print("大模型请求超时，请稍后重试。")

            except APIConnectionError:
                print("大模型服务连接失败，请检查网络。")

            except ServiceUnavailable:
                print("知识图谱服务不可用，请检查 Neo4j 服务。")

            except RateLimitError:
                print("大模型请求受到限制，请稍后重试或检查API调用额度。")

            except MilvusException:
                print("Milvus向量数据库发生错误")

            except AuthenticationError:
                print("大模型api身份认证错误")

            except Exception as e:
                print(f"发生异常：{e}")
                print(f"异常类型：{type(e).__name__}")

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

    print("程序已退出")


if __name__ == "__main__":
    main()
