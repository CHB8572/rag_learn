"""
ContextBuilderModule.py
功能描述：上下文构建与压缩
作者：chb
创建时间：2026/12/21
"""

from modules.GraphRetrievalModule import RetrievalResult
from modules.QueryUnderstandingModule import QueryIntent


class ContextBuilderModule:
    """根据用户查询意图构建大模型所需的上下文。"""

    def build_context(
        self,
        intent: QueryIntent,
        results: list[RetrievalResult]
    ) -> str:
        """统一的上下文构建入口。"""
        contexts = []  # 保存所有菜谱的上下文

        for result in results:
            sections = []  # 保存当前一道菜的各部分信息

            if "ingredients" in intent.intents:
                sections.append(self._format_ingredients(result))

            if "steps" in intent.intents:
                sections.append(self._format_steps(result))

            if "general" in intent.intents or "recommendation" in intent.intents:
                sections.append(self._format_overview(result))
            # 去掉字符的首尾空白字符，包括换行符，空格 制表符
            sections = [section.strip() for section in sections if section.strip()]
            if not sections:
                continue
            sections.insert(0, f"菜名：{result.name}")
            recipe_context = "\n".join(sections)
            contexts.append(recipe_context)
        return "\n\n".join(contexts)


    @staticmethod
    def _format_ingredients(result: RetrievalResult) -> str:
        """格式化食材信息。"""
        # 1.判断是否存在结构化食材数据
        if not result.ingredients:
            if result.matched_chunk_type == "ingredients":
                # 因为matched_text保存的是它的源文本，所以不需要格式化 直接发给llm就行
                return result.matched_text.removeprefix(f"菜名：{result.name}").strip()
            return ""
        # 2.创建保存每行文本的列表
        lines = ["食材："]

        # 3.遍历食材并提取名称、数量和单位
        for item in result.ingredients:
            name = item.get("name") or ""
            amount = item.get("amount")
            unit = item.get("unit") or ""

            # 只替换None，保留数值0
            amount = amount if amount is not None else ""

            # 4.将格式化后的食材添加到列表
            lines.append(f"- {name} {amount}{unit}".strip())
        # 5.使用换行符拼接并返回
        return '\n'.join(lines)

    @staticmethod
    def _format_steps(result: RetrievalResult) -> str:
        """格式化烹饪步骤。"""

        # 如果不存在格式化文本，就返回原文，并且删去菜名和空白字符
        if not result.steps:
            if result.matched_chunk_type == "steps":
                return result.matched_text.removeprefix(f"菜名：{result.name}").strip()
            return ""

        lines = ["制作步骤："]
        for index, item in enumerate(result.steps, start=1):
            lines.append(f"第{index}步：{item['text']}".strip())
        return '\n'.join(lines)

    @staticmethod
    def _format_overview(result: RetrievalResult) -> str:
        """根据菜谱基础属性构建概述信息。"""
        lines = []

        if result.category:
            lines.append(f"分类：{result.category}")

        if result.difficulty is not None:
            lines.append(f"难度：{result.difficulty:g}星")

        if result.description:
            lines.append(f"描述：{result.description}")

        return '\n'.join(lines)

