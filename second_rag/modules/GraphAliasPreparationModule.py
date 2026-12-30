"""
GraphAliasPreparationModule.py
功能描述：解析 Neo4j 中的 synonyms，按菜谱 ID 批量覆盖 aliases 属性。
作者：chb
创建时间：2026/12/24
"""
import ast
from typing import List

from neo4j import Driver


class GraphAliasPreparationModule:
    """负责知识图谱菜谱别名的清洗和标准化"""

    def __init__(self, driver: Driver, database: str = "neo4j"):
        self.driver = driver
        self.database = database

    @staticmethod
    def _parse_synonyms(synonyms: str | None) -> List[str]:
        """将原始同义词字符串转换为菜谱别名列表"""
        # 1. 判断原始数据是否为空
        if not synonyms:
            return []
        try:
            # 2. 使用 ast.literal_eval 解析字符串
            datas = ast.literal_eval(synonyms)

            if not isinstance(datas, list):
                return []
            items = []
            # 3. 遍历解析后的字典列表，提取 term 字段
            for data in datas:
                if not isinstance(data, dict):
                    continue  # 跳过不是字典的元素

                # 只保留非空字符串，按首次出现的顺序去重。
                term = data.get("term")
                if not isinstance(term, str):
                    continue
                term = term.strip()  # 去掉空白字符
                if term and term not in items:  # 判断是否重复存在
                    items.append(term)

            # 4. 返回别名列表
            return items
        except (ValueError, SyntaxError) as e:
            print(f"别名数据解析失败：{e}")
            return []

    def _load_recipe_synonyms(self) -> List[dict]:
        """从neo4j批量读取菜谱ID和原始别名"""
        # 1. 编写Cypher查询语句
        search_sql = """
        MATCH (r:Recipe)
        WHERE r.nodeId <> '200000000'
        RETURN r.nodeId AS recipe_id, r.synonyms AS synonyms
        ORDER BY recipe_id
        
        """
        # 2. 创建session
        with self.driver.session(database=self.database) as session:
            # 3. 执行查询
            results = session.run(search_sql)
            synonyms = []
            for result in results:
                data = result.data()
                synonyms.append(data)
            return synonyms

    def _prepare_aliases(self) -> List[dict]:
        """构建待写入Neo4j的菜谱别名数据"""

        # 1. 调用_load_recipe_synonyms获取原始数据
        all_synonyms = self._load_recipe_synonyms()
        # 2. 创建保存待更新数据的列表
        prepare_update = []
        # 3. 遍历每一条菜谱数据
        for item in all_synonyms:
            # 3.1 获取recipe_id
            recipe_id = item.get("recipe_id")
            # 3.2 调用_parse_synonyms清洗别名
            alias = self._parse_synonyms(item.get("synonyms"))
            # 3.3 解析失败也会生成空列表，写回时会清空该节点原有的 aliases。
            alias_dicts = {
                "recipe_id": recipe_id,
                "aliases": alias
            }
            prepare_update.append(alias_dicts)
        # 4. 返回待更新的数据列表
        return prepare_update

    def _save_aliases(self, items: List[dict]) -> int:
        """批量更新Neo4j菜谱节点的别名属性。"""

        # 1. 判断传入的数据是否为空
        if not items:
            return 0
        # 2. 编写批量更新的Cypher语句
        cypher = """
        UNWIND $items AS item
        MATCH (r:Recipe {nodeId: item.recipe_id})
        SET r.aliases = item.aliases
        RETURN count(r) AS updated_count
        """
        # 3. 创建session并执行查询
        with self.driver.session(database=self.database) as session:
            record = session.run(cypher, items=items).single()
            # 4. 获取并返回匹配更新的记录数量
            return record["updated_count"]

    def run(self) -> int:
        """执行菜谱别名的清洗与批量更新。"""

        # 1. 调用_prepare_aliases获取待更新数据
        update_aliases = self._prepare_aliases()

        # 2. 统计待更新的数据数量
        prepare_count = len(update_aliases)
        # 3. 调用_save_aliases执行批量更新
        update_count = self._save_aliases(update_aliases)
        # 4. 比较预期更新数量和实际匹配数量
        if prepare_count != update_count:
            print(
                f"警告：预计更新{prepare_count}条数据，"
                f"实际匹配{update_count}条数据。"
            )
        else:
            print(f"菜谱别名更新完成，共匹配{update_count}条数据。")
        # 5. 返回实际匹配数量
        return update_count
