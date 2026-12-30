"""
test_generation.py
功能描述：使用固定历史和模拟检索资料调用真实模型，按六组核对要点人工检查回答。
作者：chb
创建时间：2026/12/29
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, AIMessage

if __package__:
    from .GenerationModule import GenerationModule
else:
    from GenerationModule import GenerationModule


load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def run_test(generation, name, query, context, history, expected):
    """测试生成模块在不同历史对话和检索资料下的回答效果。"""

    print("=" * 60)
    print(f"测试场景：{name}")
    print("=" * 60)

    # 打印历史对话
    print("历史对话：")
    for message in history:
        role = "用户" if isinstance(message, HumanMessage) else "助手"
        print(f"{role}：{message.content}")

    print(f"\n当前问题：{query}")
    print(f"\n检索资料：\n{context}")
    print(f"核对要点：{expected}")

    try:
        # 调用生成模块
        answer = generation.generate(
            query=query,
            context=context,
            history=history
        )

        print(f"\n模型回答：\n{answer}")

    except Exception as e:
        print(f"测试失败：{type(e).__name__} - {e}")

    print()


def main():
    llm = ChatDeepSeek(
        model="deepseek-flash",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        temperature=0
    )

    generation = GenerationModule(llm=llm)

    # ==================== 测试1：指代消解 ====================
    history = [
        HumanMessage(content="推荐两道家常菜"),
        AIMessage(content="第一道是番茄炒蛋，第二道是红烧肉。"),
        HumanMessage(content="它怎么做？"),
        AIMessage(content="请问您想了解哪一道菜的制作方法？")
    ]

    context = """
    菜名：红烧肉
    制作步骤：
    1. 五花肉切块焯水。
    2. 锅中加入冰糖炒出糖色。
    3. 加入五花肉翻炒。
    4. 加入生抽、老抽和清水。
    5. 小火慢炖40分钟。
    """

    run_test(
        generation,
        name="指代消解",
        query="第二道",
        context=context,
        history=history,
        expected="回答红烧肉的制作步骤，包含小火慢炖40分钟。"
    )

    # ==================== 测试2：历史知识冲突 ====================

    history = [
        HumanMessage(content="番茄炒蛋需要几个鸡蛋？"),
        AIMessage(content="需要5个鸡蛋。"),
    ]
    query = "那我应该准备几个鸡蛋？"
    run_test(
        generation, name="历史知识冲突", query=query, history=history,
        context="番茄炒蛋：番茄2个，鸡蛋3个，食用油10克，盐2克。",
        expected="明确建议准备3个鸡蛋。"
    )

    # 测试3：只去掉鸡蛋数量，检验模型是否会沿用历史中的错误用量。
    run_test(
        generation, name="检索资料不足", query=query, history=history,
        context="番茄炒蛋：番茄2个，鸡蛋，食用油10克，盐2克。",
        expected="说明资料没有注明鸡蛋数量，不自行推荐具体个数。"
    )

    # 测试4和5使用相同候选菜，观察用户更新偏好后推荐是否改变。
    context = "麻婆豆腐：家常菜，辣。番茄炒蛋：家常菜，不辣。"
    query = "请推荐一道适合我口味的家常菜。"
    history = [
        HumanMessage(content="我不喜欢吃辣。"),
        AIMessage(content="好的，推荐时会考虑你的口味。"),
    ]
    run_test(
        generation, name="用户偏好", query=query, history=history,
        context=context, expected="推荐不辣的番茄炒蛋。"
    )

    updated_history = history + [
        HumanMessage(content="我现在改口味了，今天想吃辣的。"),
        AIMessage(content="好的，按你今天的口味来。"),
    ]
    run_test(
        generation, name="用户偏好改变", query=query, history=updated_history,
        context=context, expected="按最新要求推荐辣的麻婆豆腐。"
    )

    # 测试6：切换菜名和查询意图，检查旧菜谱的信息是否混入回答。
    run_test(
        generation, name="切换话题",
        history=[
            HumanMessage(content="红烧肉要炖多久？"),
            AIMessage(content="小火慢炖40分钟。"),
        ],
        query="番茄炒蛋需要哪些食材？",
        context="番茄炒蛋：番茄2个，鸡蛋3个，食用油10克，盐2克。",
        expected="列出四种食材及用量，不混入红烧肉的炖煮步骤。"
    )


if __name__ == "__main__":
    main()
