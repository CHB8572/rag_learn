"""
GraphRetrievalModule.py
功能描述：
作者：chb
创建时间：2026/12/19
"""
from typing import List
from neo4j import Driver
from pydantic import BaseModel, Field
from modules.GraphIndexConstructionModule import GraphIndexConstructionModule
from modules.QueryUnderstandingModule import QueryIntent


class RetrievalResult(BaseModel):
    """统一向量检索和混合检索的返回数据结构"""
    # 菜谱基础信息
    recipe_id: str
    name: str
    category: str | None = None
    difficulty: float | None = None
    description: str | None = None

    # 向量检索信息
    score: float | None = None
    matched_text: str | None = None
    matched_chunk_type: str | None = None

    # 图谱扩展信息
    ingredients: list[dict] = Field(default_factory=list)
    steps: list[dict] = Field(default_factory=list)


class GraphRetrievalModule:

    def __init__(self, driver: Driver, score_threshold: float | None = None,
                 database: str = "neo4j"):
        # 初始化模型和数据库连接
        self.driver = driver
        self.score_threshold = score_threshold
        self.database = database
        # 延迟初始化向量检索资源
        self.index_construction = None   # collection和embedding都在self.index_construction里
        pass

    def vector_search(self, query, is_deduplicate: bool = False, chunk_type: str | None = None,
                      max_difficulty: float | None = None, top_k=5) -> List[RetrievalResult]:
        # Milvus向量检索
        if top_k <= 0:
            return []
        # 确保向量检索资源已经初始化
        self._ensure_vector_ready()

        # 1.将用户问题转化为向量
        query_vector = self.index_construction.embeddings.embed_query(query)
        # 2.定义检索参数
        # 根据用户传入的筛选条件
        expr = self._build_filter_expr(chunk_type, max_difficulty)

        # 当需要去重为true且chunk_type为空的话 才超额召回
        fetch_k = top_k * 3 if is_deduplicate and chunk_type is None else top_k
        results = self.index_construction.collection.search(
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
            # 4.1 判断是否开启相似度阈值过滤
            if self.score_threshold:
                # 判断当前相似度低于阈值 跳过这个结果
                if hit.distance < self.score_threshold:
                    continue

            result = RetrievalResult(
                recipe_id=hit.entity.get("recipe_id"),
                name=hit.entity.get("name"),
                category=hit.entity.get("category"),
                difficulty=hit.entity.get("difficulty"),
                score=hit.distance,
                matched_text=hit.entity.get("text"),
                matched_chunk_type=hit.entity.get("chunk_type")
            )

            search_results.append(result)
        # 5.先判断是否需要去重，返回经过函数_deduplicate_results函数去重后的查询列表
        if is_deduplicate:
            return self._deduplicate_results(search_results, top_k)
        else:
            return search_results

    @staticmethod
    def _deduplicate_results(search_results: List[RetrievalResult], top_k: int) -> List[RetrievalResult]:
        # 根据recipe_id去重
        deduplicate_ids = set()
        unique_result = []

        for result in search_results:
            if result.recipe_id not in deduplicate_ids:
                unique_result.append(result)
                deduplicate_ids.add(result.recipe_id)
                if len(unique_result) >= top_k:
                    break

        return unique_result

    def graph_search(self, recipe_ids: List[str] | None = None, recipe_name: str | None = None) -> List[dict]:
        """根据菜谱id进行图谱扩展查询"""
        # 1.判断recipe_ids和recipe_name是否都为空

        # where_clause 保存查询条件
        # params保存查询参数
        if recipe_name:  # 1.判断是否传入菜名
            where_clause = "r.name = $recipe_name"
            params = {"recipe_name": recipe_name}
        elif recipe_ids:  # 2.判断是否传入菜谱列表
            where_clause = "r.nodeId IN $recipe_ids"
            params = {"recipe_ids": recipe_ids}
        else:  # 3.没有有效查询条件
            return []

        query = f"""
        MATCH (r:Recipe)
        WHERE {where_clause}

        RETURN
            r.nodeId AS recipe_id,
            r.name AS name,
            r.category AS category,
            r.difficulty AS difficulty,
            r.description AS description,

            [(r)-[rel:REQUIRES]->(i:Ingredient) |
                {{
                    name: i.name,
                    amount: rel.amount,
                    unit: rel.unit
                }}
            ] AS ingredients,

            [(r)-[rel:CONTAINS_STEP]->(s:CookingStep) |
                {{
                    number: coalesce(rel.stepOrder, s.stepNumber),
                    text: coalesce(s.description, s.name)
                }}
            ] AS steps
        """
        with self.driver.session(database=self.database) as session:
            recipes = []
            results = session.run(query, **params)
            for record in results:
                recipe = record.data()
                recipe["steps"] = sorted(recipe["steps"],
                                         key=lambda s: (s["number"] is None, s["number"]))  # 对知识图谱得到的步骤进行排序
                recipes.append(recipe)
            return recipes

    def hybrid_search(self, query: str, max_difficulty: float | None = None, top_k: int = 5) -> List[RetrievalResult]:
        """融合向量检索和图谱检索结果"""
        # 1.调用vector_search获取去重后的候选菜谱
        vector_results = self.vector_search(query=query, is_deduplicate=True, max_difficulty=max_difficulty,
                                            top_k=top_k)
        # 2.通过列表推导式提取所有recipe_id
        recipe_ids = [vec.recipe_id for vec in vector_results]
        # 3.通过graph_search批量查询知识图谱
        graph_results = self.graph_search(recipe_ids=recipe_ids)
        # 4.通过字典推导式构建graph_map
        graph_map = {result["recipe_id"]: result for result in graph_results}
        # 5.按照向量检索结果的原始顺序遍历,按照recipe_id匹配图谱数据
        hybrid_results = []
        for vector in vector_results:
            # 根据菜谱id获取对应的图谱数据
            recipe = graph_map.get(vector.recipe_id)
            # 跳过不存在的菜谱
            if recipe is None:
                continue
            # 6.将图谱信息和向量检索信息封装为统一对象
            hybrid_results.append(
                RetrievalResult(
                    **recipe,
                    score=vector.score,
                    matched_text=vector.matched_text,
                    matched_chunk_type=vector.matched_chunk_type
                )
            )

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

    def retrieve(self, intent: QueryIntent) -> List[RetrievalResult]:
        """根据用户意图自动选择合适的检索策略"""

        # 1.获取用户的意图列表
        if intent is None:
            return []

        # 如果用户指定了菜名，优先进行图谱精确查询
        if intent.recipe_name:
            graph_results = self.graph_search(recipe_name=intent.recipe_name)
            return [RetrievalResult(**graph_result) for graph_result in graph_results]

        # 2.判断是否为多意图列表
        if len(intent.intents) > 1:
            return self.hybrid_search(query=intent.search_query, max_difficulty=intent.max_difficulty,
                                      top_k=intent.top_k)
        # 3.判断是否为食材查询
        if "ingredients" in intent.intents:
            return self.vector_search(query=intent.search_query, chunk_type="ingredients",
                                      max_difficulty=intent.max_difficulty, top_k=intent.top_k)
        # 4. 判断是否为步骤查询
        if "steps" in intent.intents:
            return self.vector_search(query=intent.search_query, chunk_type="steps",
                                      max_difficulty=intent.max_difficulty, top_k=intent.top_k)
        # 5. 判断是否为菜谱推荐
        if "recommendation" in intent.intents:
            return self.hybrid_search(query=intent.search_query, max_difficulty=intent.max_difficulty,
                                      top_k=intent.top_k)
        # 6. 其他情况使用混合检索

        return self.hybrid_search(query=intent.search_query, max_difficulty=intent.max_difficulty, top_k=intent.top_k)

    def _ensure_vector_ready(self):
        """确保向量检索所需的资源已经初始化"""

        # 1.判断是否已经初始化
        if self.index_construction is None:
            # 2.创建GraphIndexConstructionModule对象
            index_construction = GraphIndexConstructionModule()
            # 3. 加载 Milvus 集合
            index_construction.collection.load()
            # 4.赋值给self
            self.index_construction = index_construction



