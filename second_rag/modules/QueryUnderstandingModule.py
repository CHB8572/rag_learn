"""
QueryRetrievalModule.py
功能描述：用户意图识别与实体构建
作者：chb
创建时间：2026/12/21
"""
from pydantic import BaseModel, Field, ValidationError
from typing import Literal
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.exceptions import OutputParserException
from openai import (
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    InternalServerError
)

# 定义允许的意图类型
IntentType = Literal[
    "ingredients",
    "steps",
    "recommendation",
    "general"
]


class QueryIntent(BaseModel):
    """用户查询意图的结构化数据模型。"""

    intents: list[IntentType] = Field(
        min_length=1,
        description="用户的查询意图,允许同时存在多个意图"
    )

    recipe_name: str | None = Field(
        default=None,
        description="用户明确提到的菜谱名称"
    )

    max_difficulty: int | None = Field(
        default=None,
        ge=1,
        le=5,
        description="用户要求的最高菜谱难度"
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="需要返回的菜谱数量"
    )

    search_query: str = Field(
        min_length=1,
        description="用于向量检索的查询文本"
    )


class QueryUnderstandingModule:
    """负责用户意图识别，实体提取和查询改写"""
    def __init__(self, llm):
        self.llm = llm
        # 1.初始化结构化输出模型
        self.structured_llm = self.llm.with_structured_output(
            QueryIntent,
            method="function_calling"
        )

    def understand_query(self, query: str) -> QueryIntent:
        """将自然语言转换为结构化查询对象 识别用户意图 识别失败时降级为普通向量检索"""
        if not query.strip():
            raise ValueError("用户问题不能为空")

        # 2.定义系统提示词和用户消息
        system_prompt = """
        你是一个中文菜谱问答系统的查询分析助手。
        你的任务是分析用户问题，提取检索参数，不要直接回答用户问题。

        意图分类规则：
        1. ingredients：询问食材、原料、用量、需要购买的材料。
        2. steps：询问制作方法、烹饪步骤、操作技巧。
        3. recommendation：请求推荐菜品。
        4. general：其他一般性菜谱问题。

        参数提取规则：
        1. 一个问题可以包含多个意图。
        2. 用户明确提到菜名时提取recipe_name，否则为null。
        3. 用户明确指定最高难度时提取max_difficulty。
        4. 如果用户要求简单、适合新手，最高难度设为2。
        5. 如果用户没有难度要求，max_difficulty为null。
        6. 推荐菜品时提取用户要求的数量，默认返回5道。
        7. 查询一道具体菜谱时，top_k设为1。
        8. search_query应保留核心检索语义，去除无关的客套表达。
        """

        # 3.构建SystemMessage和HumanMessage
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]

        try:
            # 调用大模型进行结构化意图识别
            result = self.structured_llm.invoke(messages)

            # 确保返回结果符合QueryIntent数据结构
            return QueryIntent.model_validate(result)

        except (ValidationError, OutputParserException) as e:
            # 模型返回的数据不符合预期格式
            print(f"意图识别结果解析失败：{e}")
            return self._fallback_intent(query)
        except (APITimeoutError, APIConnectionError) as e:
            # 网络异常时降级为普通检索
            print(f"大模型服务连接失败：{e}")
            return self._fallback_intent(query)
        except (RateLimitError, InternalServerError) as e:
            # 服务限流或服务端异常
            print(f"大模型服务暂时不可用：{e}")
            return self._fallback_intent(query)


    @staticmethod
    def _fallback_intent(query: str) -> QueryIntent:
        """构建默认查询意图"""
        return QueryIntent(
            intents=["general"],
            max_difficulty=None,
            recipe_name=None,
            top_k=5,
            search_query=query
        )

