"""
GraphRetrievalModule.py
功能描述：
作者：chb
创建时间：2026/12/19
"""
from typing import List
from neo4j import Driver

class GraphRetrievalModule:

    def __init__(self, embeddings, collection, driver: Driver, database: str = "neo4j"):
        # 初始化模型和数据库连接
        self.embeddings = embeddings
        self.collection = collection
        self.driver = driver
        self.database = database
        pass

    def vector_search(self, query, is_deduplicate: bool = False, chunk_type: str | None = None,
                      max_difficulty: float | None = None, top_k=5) -> List[dict]:
        # Milvus向量检索
        if top_k <= 0:
            return []
        # 1.将用户问题转化为向量
        query_vector = self.embeddings.embed_query(query)

        # 2.定义检索参数
        # 根据用户传入的筛选条件
        expr = self._build_filter_expr(chunk_type, max_difficulty)

        # 当需要去重为true且chunk_type为空的话 才超额召回
        fetch_k = top_k * 3 if is_deduplicate and chunk_type is None else top_k
        results = self.collection.search(
            data=[query_vector],
            anns_field="embedding",
            param={
                "metric_type": "COSINE",
                "params": {}
            },
            limit=fetch_k,
            expr=expr,
            output_fields=[
                "recipe_id",
                "chunk_type",
                "name",
                "category",
                "difficulty",
                "text"
            ]
        )
        # 3.创建空列表保存检索结果
        search_results = []
        # 4.遍历result[0],将每条hit转换为字典
        for hit in results[0]:
            result = {
                "chunk_id": hit.id,
                "recipe_id": hit.entity.get("recipe_id"),
                "chunk_type": hit.entity.get("chunk_type"),
                "name": hit.entity.get("name"),
                "category": hit.entity.get("category"),
                "difficulty": hit.entity.get("difficulty"),
                "text": hit.entity.get("text"),
                "score": hit.distance
            }
            search_results.append(result)
        # 5.先判断是否需要去重，返回经过函数_deduplicate_results函数去重后的查询列表
        if is_deduplicate:
            return self._deduplicate_results(search_results, top_k)
        else:
            return search_results

    @staticmethod
    def _deduplicate_results(search_results: List[dict], top_k: int) -> List[dict]:
        # 根据recipe_id去重
        deduplicate_ids = set()
        unique_result = []

        for result in search_results:
            if result["recipe_id"] not in deduplicate_ids:
                unique_result.append(result)
                deduplicate_ids.add(result["recipe_id"])
                if len(unique_result) >= top_k:
                    break

        return unique_result

    def graph_search(self, recipe_ids: List[str]) -> List[dict]:
        """根据菜谱id进行图谱扩展查询"""
        # 1.判断recipe_ids是否为空
        if len(recipe_ids) <= 0:
            return []

        query = """
        MATCH (r:Recipe)
        WHERE r.nodeId IN $recipe_ids

        RETURN
            r.nodeId AS recipe_id,
            r.name AS name,
            r.category AS category,
            r.difficulty AS difficulty,
            r.description AS description,

            [(r)-[rel:REQUIRES]->(i:Ingredient) |
                {
                    name: i.name,
                    amount: rel.amount,
                    unit: rel.unit
                }
            ] AS ingredients,

            [(r)-[rel:CONTAINS_STEP]->(s:CookingStep) |
                {
                    number: coalesce(rel.stepOrder, s.stepNumber),
                    text: coalesce(s.description, s.name)
                }
            ] AS steps
        """
        with self.driver.session(database=self.database) as session:
            recipes = []
            results = session.run(query, recipe_ids=recipe_ids)
            for record in results:
                recipe = record.data()
                recipe["steps"] = sorted(recipe["steps"], key=lambda s: (s["number"] is None, s["number"]))
                recipes.append(recipe)
            return recipes

    def hybrid_search(self, query: str, top_k: int = 5) -> List[dict]:
        """融合向量检索和图谱检索结果"""
        # 1.调用vector_search获取去重后的候选菜谱
        vector_results = self.vector_search(query=query, is_deduplicate=True, top_k=top_k)
        # 2.通过列表推导式提取所有recipe_id
        recipe_ids = [vec["recipe_id"] for vec in vector_results]
        # 3.通过graph_search批量查询知识图谱
        graph_results = self.graph_search(recipe_ids=recipe_ids)
        # 4.通过字典推导式构建graph_map
        graph_map = {result["recipe_id"]: result for result in graph_results}
        # 5.按照向量检索结果的原始顺序遍历,按照recipe_id匹配图谱数据
        hybrid_results = []
        for vector in vector_results:
            # 根据菜谱id获取对应的图谱数据
            recipe = graph_map.get(vector["recipe_id"])
            # 跳过不存在的菜谱
            if recipe is None:
                continue
            # 合并相似度分数与图谱数据
            hybrid_results.append({
                **recipe,
                "score": vector["score"],
                "matched_text": vector["text"],
                "matched_chunk_type": vector["chunk_type"]
            })

        return hybrid_results

    @staticmethod
    def _build_filter_expr(chunk_type: str | None = None, max_difficulty: float | None = None) -> str | None:
        """根据检索条件动态创建Milvus过滤表达式"""
        conditions = []
        if chunk_type is not None:
            if chunk_type not in {"overview", "ingredients", "steps"}:
                raise ValueError("不支持的子文档类型")
            conditions.append(f'chunk_type == "{chunk_type}"')

        if max_difficulty is not None:
            conditions.append(f"difficulty <= {float(max_difficulty)}")

        # 用 and 拼接所有过滤条件
        expr = " and ".join(conditions) if conditions else None
        return expr
