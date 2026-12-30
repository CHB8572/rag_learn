"""
ConversationMemoryModule.py
功能描述：按完整问答轮次维护当前会话的内存滑动窗口。
作者：chb
创建时间：2026/12/28
"""
from typing import List

from langchain_core.messages import AIMessage, HumanMessage, BaseMessage


class ConversationMemoryModule:

    def __init__(self, max_turns: int = 3):
        # 严格检查类型，避免把 True 当作整数 1。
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
        # 一轮包含用户和助手两条消息，按两条一组淘汰，澄清追问也算一轮。
        self.history = self.history[-self.max_turns*2:]

    def get_history(self) -> List[BaseMessage]:
        """获取历史消息"""
        # 浅拷贝隔离列表的增删操作，消息对象仍共享，调用方应避免原地修改内容。
        return self.history.copy()

    def clear(self):
        """清空历史记录"""
        self.history.clear()

