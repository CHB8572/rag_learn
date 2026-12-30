"""
GraphDataPreparationModule.py
功能描述：从 Neo4j 准备菜谱内容分块和名称索引所需的记录。
作者：chb
创建时间：2026/12/15
"""
from typing import List

from langchain_core.documents import Document
from neo4j import Driver


class GraphDataPreparationModule:
    def __init__(self, driver: Driver, database: str = "neo4j"):
        self.driver = driver
        self.database = database

    def load_documents(self, name: str | None = None) -> list[Document]:
        """传入菜名可观察单道菜的转换过程，省略时读取全部实际菜谱。"""
        # 排除“菜谱”分类根节点。分别收集两组邻居，避免食材和步骤两两组合。
        query = """
        MATCH (r:Recipe)
        WHERE r.nodeId <> '200000000' AND ($name IS NULL OR r.name = $name)
        RETURN r.nodeId AS id, r.name AS name, r.category AS category,
               r.difficulty AS difficulty, r.description AS description,
               [(r)-[rel:REQUIRES]->(i:Ingredient) |
                  {name: i.name, amount: rel.amount, unit: rel.unit}] AS ingredients,
               [(r)-[rel:CONTAINS_STEP]->(s:CookingStep) |
                  {number: coalesce(rel.stepOrder, s.stepNumber),
                   text: coalesce(s.description, s.name)}] AS steps
        ORDER BY id
        """
        # 查询结果依赖会话，在会话关闭前完成转换。
        with self.driver.session(database=self.database) as session:
            documents = []
            results = session.run(query, name=name)
            for row in results:
                documents.extend(self._to_documents(row))
            return documents

    @staticmethod
    def _to_documents(row) -> list[Document]:
        """正文用于语义检索，元数据保留回查图谱所需的节点 ID 和筛选字段。"""
        # 1.提取所有子文档共有的元数据
        base_metadata = {
            "recipe_id": row["id"],
            "name": row["name"],
            "category": row["category"],
            "difficulty": row["difficulty"]
        }
        # 2. 每个分块都保留菜名，即使描述为空，概述也有可检索的正文。
        title = f"菜名：{row['name']}"
        overview = [title]
        if row["category"]:
            overview.append(f"分类：{row['category']}")
        if row["difficulty"] is not None:
            overview.append(f"难度：{row['difficulty']:g} 星")
        if row["description"]:
            overview.append(row["description"])
        overview_doc = Document(
            page_content="\n".join(overview),
            metadata={
                **base_metadata,
                "chunk_id": f"{row['id']}_overview",
                "chunk_type": "overview"
            }
        )
        # 3. 把每条关系上的用量和单位拼到食材名称后面。
        ingredients = []
        for item in row["ingredients"]:
            amount = item["amount"] if item["amount"] is not None else ""
            unit = item["unit"] or ""
            ingredients.append(f"{item['name']} {amount}{unit}".strip())
        ingredient_text = "、".join(sorted(ingredients))
        ingredients_doc = Document(
            page_content=f"{title}\n食材：{ingredient_text}",
            metadata={
                **base_metadata,
                "chunk_id": f"{row['id']}_ingredients",
                "chunk_type": "ingredients"
            }
        )

        # 4. 图查询不保证步骤顺序，先按原序号排序，缺少序号的放最后。
        steps = sorted(row["steps"], key=lambda s: (s["number"] is None, s["number"]))
        step_lines = [title]
        for index, step in enumerate(steps, start=1):
            step_lines.append(f"步骤{index}：{step['text']}")
        steps_doc = Document(
            page_content="\n".join(step_lines),
            metadata={
                **base_metadata,
                "chunk_id": f"{row['id']}_steps",
                "chunk_type": "steps"
            }
        )
        return [overview_doc, ingredients_doc, steps_doc]

    def load_recipe_name(self) -> List[dict]:
        """将每道菜的标准名和别名展开为多条记录，保留标准名供展示。"""
        run_sql = """
        MATCH (r:Recipe)
        WHERE r.nodeId <> '200000000'
        RETURN r.nodeId AS id, r.name AS name, r.aliases AS aliases
        """
        alias_names = []
        with self.driver.session(database=self.database) as session:
            results = session.run(run_sql)
            for record in results:
                name = record["name"]
                aliases = record["aliases"] or []
                names = [name] + aliases
                # 仅在当前菜谱内按原顺序去重，同名的不同菜谱仍需保留各自的 ID。
                names = list(dict.fromkeys(names))
                for matched_name in names:
                    alias_names.append({
                        "recipe_id": record["id"],
                        "name": name,
                        "matched_name": matched_name
                    })
        return alias_names


