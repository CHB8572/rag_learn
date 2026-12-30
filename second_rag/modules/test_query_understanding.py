"""
test_query_understanding.py
功能描述：用预设历史分别测试查询理解，人工核对结构化输出。
作者：chb
创建时间：2026/12/28
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, AIMessage

from modules.QueryUnderstandingModule import QueryUnderstandingModule


# 加载环境变量
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def run_test(query_understanding, name, history, query):
    """执行单个查询理解测试，打印历史消息、当前问题和结构化结果。"""

    print("=" * 60)
    print(f"测试场景：{name}")
    print("=" * 60)

    # 打印历史对话，方便对照模型输出
    print("历史对话：")
    for message in history:
        role = "用户" if isinstance(message, HumanMessage) else "助手"
        print(f"{role}：{message.content}")

    print(f"\n当前问题：{query}")

    try:
        # 传入历史消息和当前问题，调用大模型进行意图识别
        result = query_understanding.understand_query(
            query=query,
            history=history
        )

        # 将 Pydantic 对象转换为格式化的 JSON
        print("\n结构化查询结果：")
        print(result.model_dump_json(indent=4))

    except Exception as e:
        # 单个测试异常时，继续执行其他测试
        print(f"测试失败：{type(e).__name__} - {e}")

    print()


def main():
    # 初始化大模型
    llm = ChatDeepSeek(
        model="deepseek-flash",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=0
    )

    # 初始化查询理解模块
    query_understanding = QueryUnderstandingModule(llm=llm)

    # ==================== 测试1：指代消解 ====================
    history = [
        HumanMessage(content="番茄炒蛋需要什么食材？"),
        AIMessage(content="需要番茄、鸡蛋、食用油和盐。")
    ]

    run_test(
        query_understanding,
        name="指代消解",
        history=history,
        query="那它怎么做？"
    )

    # ==================== 测试2：序号引用 ====================
    history = [
        HumanMessage(content="推荐两道简单的家常菜"),
        AIMessage(content="第一道是番茄炒蛋，第二道是红烧肉。")
    ]

    run_test(
        query_understanding,
        name="序号引用",
        history=history,
        query="第二道菜需要什么食材？"
    )

    # ==================== 测试3：主动澄清 ====================
    history = [
        HumanMessage(content="推荐两道家常菜"),
        AIMessage(content="第一道是番茄炒蛋，第二道是红烧肉。")
    ]

    run_test(
        query_understanding,
        name="主动澄清",
        history=history,
        query="它怎么做？"
    )

    # ==================== 测试4：回答澄清（手工构造追问，不依赖测试3的输出） ====================
    history = [
        HumanMessage(content="推荐两道家常菜"),
        AIMessage(content="第一道是番茄炒蛋，第二道是红烧肉。"),
        HumanMessage(content="它怎么做？"),
        AIMessage(content="您想了解番茄炒蛋还是红烧肉的制作方法？")
    ]

    run_test(
        query_understanding,
        name="回答澄清并恢复历史意图",
        history=history,
        query="第二道"
    )

    # ==================== 测试5：切换话题 ====================
    history = [
        HumanMessage(content="番茄炒蛋怎么做？"),
        AIMessage(content="首先准备番茄和鸡蛋，然后将鸡蛋打散。")
    ]

    run_test(
        query_understanding,
        name="切换话题",
        history=history,
        query="推荐三道适合新手的菜"
    )


if __name__ == "__main__":
    main()