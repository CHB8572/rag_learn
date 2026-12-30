"""
ConversationMemoryModule.py
功能描述：
作者：chb
创建时间：2026/12/28
"""
from typing import List

from langchain_core.messages import AIMessage, HumanMessage, BaseMessage


class ConversationMemoryModule:

    def __init__(self, max_turns: int = 3):
        # 1. 校验 max_turns 是否为正整数
        if type(max_turns) is not int or max_turns <= 0:
            raise ValueError("max_turns 必须为正整数")
        # 2. 保存最大对话轮数
        self.max_turns = max_turns
        # 3. 初始化当前实例的历史消息列表
        self.history = []

    def add_turn(self, query: str, answer: str):
        """添加一轮用户问题和助手回答"""
        self.history.append(HumanMessage(content=query))
        self.history.append(AIMessage(content=answer))
        self.history = self.history[-self.max_turns*2:]

    def get_history(self) -> List[BaseMessage]:
        """获取历史消息"""
        # 使用浅拷贝 避免其他模块清空内部的历史消息
        return self.history.copy()

    def clear(self):
        """清空历史记录"""
        self.history.clear()

