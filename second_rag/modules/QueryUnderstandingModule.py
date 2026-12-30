"""
QueryUnderstandingModule.py
功能描述：结合会话历史提取查询意图、改写检索文本并判断是否需要追问。
作者：chb
创建时间：2026/12/21
"""
from pydantic import BaseModel, Field, ValidationError
from typing import Literal, List
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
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
        description="当前问题明确指定或结合历史对话能够唯一确定的菜谱名称"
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

    clarification_question: str | None = Field(
        default=None,
        description="当用户问题存在无法消除的歧义时，需要向用户提出的澄清问题，否则为null"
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

    def understand_query(self, query: str, history: List[BaseMessage] | None = None) -> QueryIntent:
        """构建结构化查询。捕获指定的解析和服务异常后，用原问题构建通用查询。"""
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
        2. 优先提取当前问题明确指定的菜名，若未明确指定，可以根据历史消息补全能够唯一确定的菜名，无法确定时recipe_name为null。
        3. 若用户用序号或者类似次序指代菜名时，可以根据历史消息补全对应的菜名，无法确定时recipe_name为null。
        4. 用户明确指定最高难度时提取max_difficulty。
        5. 如果用户要求简单、适合新手，最高难度设为2。
        6. 如果用户没有难度要求，max_difficulty为null。
        7. 推荐菜品时提取用户要求的数量，默认返回5道。
        8. 查询一道具体菜谱时，top_k设为1。
        9. search_query应保留核心检索语义，去除无关的客套表达；并且用替代后的菜名去替换那些意义不明的用词。
        10. 当用户正在回答上一轮的澄清问题时，应结合历史候选菜名和用户之前尚未完成的查询意图，还原完整的检索需求。
        11. 当用户明确切换话题时，以当前问题为准，避免继承无关的历史菜名和筛选条件。
        12. 当用户解决了之前的歧义时，clarification_question应设为null。
        
        
        主动澄清规则：
        1. 用户的查询意图明确，不代表查询对象明确，需要分别判断查询意图和菜谱名称。
        2. 当用户使用“它”“这道菜”“这个”等指代词，且历史对话中存在多个可能的候选菜谱，无法唯一确定指代对象时，必须向用户追问。
        3. 禁止在缺少明确依据时，自行选择第一道菜、最后一道菜或任意一道候选菜谱。
        4. 需要澄清时：
           - recipe_name设为null。
           - 保留已经识别出的查询意图。
           - clarification_question生成包含候选菜名的澄清问题。
        5. 当历史对话中只有一道明确的候选菜谱时， 可以直接补全菜名，无需追问。
        6. 当用户请求推荐菜谱时，即使没有明确菜名，也不需要因此追问。
        7. 当用户明确指定菜名或使用可以唯一确定菜谱的序号时，无需追问，clarification_question设为null。
        
        
        历史对话使用规则：
        1. 历史对话仅用于理解用户的上下文、指代关系和真实意图。
        2. 菜谱名称、食材、用量和制作步骤等事实信息，必须以本轮提供的参考菜谱资料为依据。
        3. 当历史回答与本轮参考菜谱资料发生冲突时，以本轮参考菜谱资料为准。
        4. 当本轮参考菜谱资料缺少必要信息时，不得直接使用历史回答中的信息进行补充。
        5. 如果用户切换话题，应忽略无关的历史对话。
        6. 可以结合历史对话中用户明确表达的饮食偏好进行推荐。
        7. 当用户明确改变偏好时，以用户最新表达的偏好为准。
        
           
        """

        # 先给出系统规则，再按时间顺序加入对话，最后放本轮问题。
        messages = [SystemMessage(content=system_prompt)]
        # 展开历史列表，保留每条消息原有的用户或助手角色。
        if history:
            messages.extend(history)
        # 添加当前用户问题
        messages.append(HumanMessage(content=query))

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
        """保留原问题，使用 general 意图且不指定菜名，交由检索模块走混合检索。"""
        return QueryIntent(
            intents=["general"],
            max_difficulty=None,
            recipe_name=None,
            top_k=5,
            search_query=query
        )

