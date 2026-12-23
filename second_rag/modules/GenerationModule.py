"""
GenerationModule.py
功能描述：Prompt构建与大模型生成
作者：chb
创建时间：2026/12/21
"""
from langchain_core.messages import SystemMessage, HumanMessage


class GenerationModule:
    def __init__(self, llm):
        self.llm = llm

    def generate(self, query: str, context: str) -> str:
        """根据用户的问题和检索上下文生成回答"""
        # 1. 判断上下文是否为空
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
        """
        # 3. 构建用户消息，包含原始问题和检索上下文
        user_context = f"""
        用户问题：
        {query}
        参考菜谱资料：
        {context}
        """
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_context)
        ]
        # 4. 调用大模型

        response = self.llm.invoke(messages)
        # 5. 提取并返回回答内容
        return response.content
