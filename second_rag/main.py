"""
main.py
功能描述：菜谱多轮问答入口，处理会话命令、两阶段澄清、检索和回答生成。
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
    """在一次命令行会话中复用模型、检索器和会话记忆。"""
    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])

    # 查询理解和答案生成共用同一个模型，各自组装提示词。
    query_understanding = QueryUnderstandingModule(llm=llm)

    # 按意图选取菜谱资料，避免把所有字段都发给模型。
    context_builder = ContextBuilderModule()

    # 生成模块只接收本轮检索资料及必要的对话历史。
    generation = GenerationModule(llm)

    # 在循环外创建记忆实例，避免每次输入都丢失上一轮对话。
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
                # 先处理本地命令，避免将 exit 和 clear 当作用户问题写入历史。
                query = input("请输入问题：").strip()

                if query.lower() == "exit":
                    break
                if query.lower() == "clear":
                    conversation_memory.clear()
                    print("历史记忆已清空")
                    continue

                if not query:
                    print("问题不能为空，请重新输入")
                    continue
                # 查询理解和生成共用同一份历史，当前问题由两个模块分别追加。
                history = conversation_memory.get_history()
                # 理解本轮意图，结合历史补全指代和省略的菜名。
                query_intent = query_understanding.understand_query(query, history)
                # 检索前澄清：问题本身有歧义时，保存追问并跳过本轮检索。
                if query_intent.clarification_question:
                    # 输出澄清问题
                    print(f"请输入：{query_intent.clarification_question}")
                    # 将用户问题和AI澄清问题保存到历史记录
                    conversation_memory.add_turn(query, query_intent.clarification_question)
                    # 跳过本轮剩余流程，等待用户下一次输入
                    continue

                # 检索响应区分可用于回答的资料、待选择的候选和无匹配结果。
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

                    # 只有成功分支才把 results 交给上下文构建模块。
                    context = context_builder.build_context(query_intent, results)
                    print(f"构建的上下文是{context}")
                    # 生成成功后再保存完整问答，调用抛出异常时不会写入半轮消息。

                    llm_results = generation.generate(query, context, history)
                    conversation_memory.add_turn(query, llm_results)
                    print(f"大模型的回答是：{llm_results}")
                elif retrieval_response.status == "ambiguous":
                    # 检索后澄清：按名称匹配顺序从 1 编号，让用户可以回答“第二道”。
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
                    # 把编号和菜名一起保存，下一轮由查询理解模块解析选择并恢复原问题的意图。
                    conversation_memory.add_turn(query, clarification_question)

                elif retrieval_response.status == "not_found":
                    # 未命中时直接提示，跳过答案生成调用。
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

    print("程序已退出")


if __name__ == "__main__":
    main()
