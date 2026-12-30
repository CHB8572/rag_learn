"""
GenerationModule.py
功能描述：结合历史理解追问，依据本轮检索资料生成菜谱回答。
作者：chb
创建时间：2026/12/21
"""
from typing import List

from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage


class GenerationModule:
    def __init__(self, llm):
        self.llm = llm

    def generate(self, query: str, context: str, history: List[BaseMessage] | None = None) -> str:
        """根据用户的问题和检索上下文生成回答"""
        # 1. 即使检索有结果，按意图筛选后也可能没有可用资料，此时不调用模型。
        if not context.strip():
            return "抱歉，暂时没有检索到相关的菜谱信息。"
        # 2. 构建系统提示词
        system_prompt = """
            你是一名专业的烹饪助手。
            请遵守以下规则：
            1. 仅根据提供的菜谱资料回答用户问题。
            2. 不得自行编造食材、用量和制作步骤。
            3. 如果资料不足，请明确告知用户。
            4. 根据用户问题提供针对性的回答。
            5. 使用清晰、易读的中文回答。
            
            历史对话使用规则：
            1. 使用历史对话理解用户的指代关系和真实意图。
            2. 可以结合历史对话中用户明确表达的饮食偏好进行推荐。
            3. 菜谱的食材、用量、口味和制作步骤必须以本轮检索资料为准。
            4. 当历史回答与本轮检索资料冲突时，以本轮检索资料为准。
            5. 当检索资料不足时，不得使用历史回答补充缺失的菜谱事实。
            6 . 当用户明确改变偏好时，以用户最新表达的偏好为准。
            7. 忽略与当前问题无关的历史对话。
        """
        # 3. 构建用户消息，包含原始问题和检索上下文
        user_context = f"""
        用户问题：
        {query}
        参考菜谱资料：
        {context}
        """
        # 3.1 添加系统提示词
        messages = [SystemMessage(content=system_prompt)]

        # 3.2 保留历史角色和顺序，历史用于理解指代和偏好，菜谱事实以本轮资料为准。
        if history is not None:
            messages.extend(history)
        # 3.3 添加本轮用户问题和检索上下文
        messages.append(HumanMessage(content=user_context))
        # 4. 调用大模型

        response = self.llm.invoke(messages)
        # 5. 提取并返回回答内容
        return response.content
