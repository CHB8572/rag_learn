"""
QueryRetrievalModule.py
功能描述：用户意图识别与实体构建
作者：chb
创建时间：2026/12/21
"""
from pydantic import BaseModel, Field
from typing import Literal

IntentType = Literal[
    "ingredients",
    "steps",
    "recommendation",
    "general"
]


class QueryIntent(BaseModel):
    """用户查询意图的结构化数据模型。"""

    intents: list[IntentType] = Field(
        description="用户的查询意图"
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
