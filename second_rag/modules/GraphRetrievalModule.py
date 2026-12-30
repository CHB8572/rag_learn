"""
GraphRetrievalModule.py
功能描述：结合知识图谱与向量检索查找菜谱，并处理菜名匹配。
作者：chb
创建时间：2026/12/19
"""
from typing import List, Literal
import math
from neo4j import Driver
from pydantic import BaseModel, Field, model_validator
from modules.GraphIndexConstructionModule import GraphIndexConstructionModule
from modules.QueryUnderstandingModule import QueryIntent


class RetrievalResult(BaseModel):
    """单条菜谱记录。名称候选和完整检索结果共用此结构。"""
    # 同一道菜的不同别名共用 recipe_id，按该 ID 去重并回查图谱。
    recipe_id: str
    name: str
    category: str | None = None
    difficulty: float | None = None
    description: str | None = None

    # 内容检索记录命中的文本和分块类型，名称检索用 matched_name 记录命中的标准名或别名。
    score: float | None = None
    matched_text: str | None = None
    matched_chunk_type: str | None = None
    matched_name: str | None = None

    # 名称候选通常尚未回查图谱，空列表不代表原菜谱没有食材或步骤。
    ingredients: list[dict] = Field(default_factory=list)
    steps: list[dict] = Field(default_factory=list)


StatusType = Literal[
    "matched",
    "ambiguous",
    "not_found"
]


class NameMatchResult(BaseModel):
    """菜谱名称匹配结果"""
    status: StatusType = Field(
        min_length=1,
        description="表示匹配状态"
    )

    recipe_id: str | None = Field(
        default=None,
        description="保存唯一匹配的菜谱ID"
    )

    candidates: list[RetrievalResult] = Field(
        default_factory=list,
        description="保存候选菜谱列表"
    )

    @model_validator(mode="after")
    def validate_match_result(self):
        """校验菜谱名称匹配状态与匹配结果是否一致"""
        # 1. 唯一匹配成功
        if self.status == "matched":
            # 1.1 判断 recipe_id 是否为 None、空字符串或纯空格
            if not self.recipe_id or not self.recipe_id.strip():
                raise ValueError("recipe_id不能为空值")
            # 1.2 判断候选列表是否为空
            if self.candidates:
                raise ValueError("候选列表应该为空")
        # 2. 存在多个候选菜谱
        elif self.status == "ambiguous":
            # 2.1 判断 recipe_id 是否为 None
            if self.recipe_id is not None:
                raise ValueError("当ambiguous时，应该没有recipe_id")
            # 检查是否存在无效的菜谱ID
            if any(not recipe.recipe_id.strip() for recipe in self.candidates):
                raise ValueError("候选菜谱ID不能为空")

            # 获取不同的菜谱ID
            deduplicate_ids = {
                recipe.recipe_id
                for recipe in self.candidates
            }
            if len(deduplicate_ids) < 2:
                raise ValueError("存在歧义时，至少需要两道不同的候选菜谱")

        # 3. 未找到可靠匹配
        elif self.status == "not_found":
            # 3.1 判断 recipe_id 是否为 None
            if self.recipe_id is not None:
                raise ValueError("当not_found时，应该没有recipe_id")
            # 3.2 判断候选列表是否为空
            if self.candidates:
                raise ValueError("当not_found时，应该没有candidates")
        return self


RetrievalStatus = Literal[
    "success",
    "ambiguous",
    "not_found"
]


class RetrievalResponse(BaseModel):
    """一次检索的响应。调用方根据状态决定生成回答、追问用户或提示未找到。"""

    status: RetrievalStatus = Field(
        description="success 表示检索成功，ambiguous 表示需要澄清，not_found 表示未找到可靠结果"
    )

    results: List[RetrievalResult] = Field(
        default_factory=list,
        description="仅在检索成功时提供，用于构建本轮回答的上下文"
    )

    candidates: List[RetrievalResult] = Field(
        default_factory=list,
        description="仅在菜名有歧义时提供，按检索顺序展示给用户选择"
    )

    @model_validator(mode="after")
    def validate_retrieval_response(self):
        """校验状态与两个列表的对应关系，避免把待确认的候选当作回答依据。"""
        if self.status == "success":
            # 推荐多道菜也属于成功，不能仅凭结果数量判断是否需要澄清。
            if self.candidates:
                raise ValueError("检索成功时，候选列表应该为空")
            if not self.results:
                raise ValueError("检索成功时，检索结果不应该为空")

        elif self.status == "ambiguous":
            # 用户尚未选定菜谱，此时只能展示候选。
            if self.results:
                raise ValueError("需要澄清时，检索结果列表必须为空")
            # 多个别名可能指向同一道菜，按菜谱 ID 统计可选项。
            if any(not item.recipe_id.strip() for item in self.candidates):
                raise ValueError("候选菜谱 ID 不能为空")
            if len({item.recipe_id for item in self.candidates}) < 2:
                raise ValueError("需要澄清时，至少应有两道不同的候选菜谱")

        elif self.status == "not_found":
            # 没有可靠匹配时，两个列表都应保留空值。
            if self.candidates or self.results:
                raise ValueError("未找到可靠结果时，检索结果和候选列表都必须为空")
        return self


class GraphRetrievalModule:

    def __init__(self, driver: Driver, score_threshold: float | None = None,
                 database: str = "neo4j"):
        # 复用调用方传入的 Neo4j 驱动，精确查询命中时无需初始化向量资源。
        self.driver = driver
        self.score_threshold = score_threshold
        self.database = database
        # 延迟初始化向量检索资源
        self.index_construction = None  # collection和embedding都在self.index_construction里
        pass

    def vector_search(self, query, is_deduplicate: bool = False, chunk_type: str | None = None,
                      max_difficulty: float | None = None, top_k=5, apply_threshold: bool = True) -> List[
        RetrievalResult]:
        """检索菜谱内容分块，可按类型和难度筛选，并按需合并同一道菜的命中。"""
        if top_k <= 0:
            return []
        # 确保向量检索资源已经初始化
        self._ensure_vector_ready()

        # 1.将用户问题转化为向量
        query_vector = self.index_construction.embeddings.embed_query(query)
        # 2.定义检索参数
        # 根据用户传入的筛选条件
        expr = self._build_filter_expr(chunk_type, max_difficulty)

        # 跨分块检索时，同一道菜可能多次命中。需要去重时先取三倍结果，降低候选不足的概率。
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
        # 4. 本次只传入一个查询向量，遍历第一组命中并构造 RetrievalResult。
        for hit in results[0]:
            # 4.1 判断是否开启相似度阈值过滤
            if self.score_threshold and apply_threshold:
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
        # 5. 按需保留每道菜排名最高的命中。
        if is_deduplicate:
            return self._deduplicate_results(search_results, top_k)
        else:
            return search_results

    @staticmethod
    def _deduplicate_results(search_results: List[RetrievalResult], top_k: int) -> List[RetrievalResult]:
        """按输入排名保留每个菜谱 ID 的首次命中，最多返回 top_k 道菜。"""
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
        """按标准名、别名或一组菜谱 ID 查询图谱，返回食材和排序后的步骤。"""
        # 同时提供名称和 ID 时优先按名称查询。两者都为空时不执行全图查询。
        if recipe_name:  # 1.判断是否传入菜名
            where_clause = "r.name = $recipe_name OR $recipe_name IN coalesce(r.aliases,[])"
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
        """用向量检索确定候选和排名，再按 ID 从图谱补全菜谱详情。"""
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
            # 向量记录可能尚未与图谱同步，跳过无法回查的候选。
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

    def retrieve(self, intent: QueryIntent) -> RetrievalResponse:
        """优先定位明确菜名，否则按意图检索内容。返回成功、待澄清或未命中状态。"""

        # 没有查询意图时直接返回，避免访问检索服务。
        if intent is None:
            return RetrievalResponse(status="not_found")

        # 明确菜名时只走名称匹配路径，防止用其他菜谱的相似内容回答。
        if intent.recipe_name:
            # 1. 优先使用标准菜名和别名进行图谱精确查询
            graph_results = self.graph_search(
                recipe_name=intent.recipe_name
            )
            # 2. 精确匹配失败时，使用名称向量检索进行兜底
            if not graph_results:
                name_matched_results = self._resolve_recipe_name(recipe_name=intent.recipe_name)
                if name_matched_results.status == "matched":
                    recipe_id = name_matched_results.recipe_id
                    # 2.1. 获得可信的菜谱ID后，回查知识图谱
                    if isinstance(recipe_id, str) and recipe_id.strip():
                        graph_results = self.graph_search(
                            recipe_ids=[recipe_id]
                        )
                elif name_matched_results.status == "ambiguous":
                    # 用户尚未确定具体菜谱，直接返回名称候选
                    return RetrievalResponse(status="ambiguous", candidates=name_matched_results.candidates)

                else:
                    return RetrievalResponse(status="not_found")
            # 名称向量命中后，图谱回查仍可能为空。只有非空资料可以标记为 success。
            results = [RetrievalResult(**graph_result)for graph_result in graph_results]
            if not results:
                return RetrievalResponse(status="not_found")
            return RetrievalResponse(status="success", results=results)

        # 多个意图可能跨越食材和步骤分块，用混合检索补全同一道菜的信息。
        if len(intent.intents) > 1:
            results = self.hybrid_search(query=intent.search_query, max_difficulty=intent.max_difficulty,
                                      top_k=intent.top_k)
            if not results:
                return RetrievalResponse(status="not_found")
            return RetrievalResponse(status="success", results=results)
        # 3.判断是否为食材查询
        if "ingredients" in intent.intents:
            results = self.vector_search(query=intent.search_query, chunk_type="ingredients",
                                      max_difficulty=intent.max_difficulty, top_k=intent.top_k)
            if not results:
                return RetrievalResponse(status="not_found")
            return RetrievalResponse(status="success", results=results)
        # 4. 判断是否为步骤查询
        if "steps" in intent.intents:
            results = self.vector_search(query=intent.search_query, chunk_type="steps",
                                      max_difficulty=intent.max_difficulty, top_k=intent.top_k)
            if not results:
                return RetrievalResponse(status="not_found")
            return RetrievalResponse(status="success", results=results)
        # 5. 判断是否为菜谱推荐
        if "recommendation" in intent.intents:
            results = self.hybrid_search(query=intent.search_query, max_difficulty=intent.max_difficulty,
                                      top_k=intent.top_k)
            if not results:
                return RetrievalResponse(status="not_found")
            return RetrievalResponse(status="success", results=results)
        # 6. 其他情况使用混合检索

        results = self.hybrid_search(query=intent.search_query, max_difficulty=intent.max_difficulty, top_k=intent.top_k)
        if not results:
            return RetrievalResponse(status="not_found")
        return RetrievalResponse(status="success", results=results)

    def _ensure_vector_ready(self):
        """确保向量检索所需的资源已经初始化"""

        # 1.判断是否已经初始化
        if self.index_construction is None:
            # 2.创建GraphIndexConstructionModule对象
            index_construction = GraphIndexConstructionModule()
            # 3. 加载 Milvus 集合
            index_construction.collection.load()
            index_construction.name_collection.load()
            # 4.赋值给self
            self.index_construction = index_construction

    def _resolve_recipe_name(self, recipe_name: str, min_score: float = 0.70, min_margin: float = 0.05) -> NameMatchResult:
        """在最多五道不同菜谱中判断是否能唯一匹配，无法区分时返回候选供用户选择。"""
        if not recipe_name:
            return NameMatchResult(status="not_found")

        vector_results = self._search_recipe_names(recipe_name=recipe_name, top_k=5)
        # 没有候选结果
        if not vector_results:
            return NameMatchResult(status="not_found")

        top1 = vector_results[0]
        # 最高相似度低于最低阈值，判定为没有可靠匹配
        if top1.score < min_score:
            return NameMatchResult(status="not_found")

        # min_score 只约束第一名。其他候选始终与第一名比较，避免相邻分差逐步累积。
        candidates = [top1]
        # 从第二名开始遍历，避免重复添加第一名
        for result in vector_results[1:]:
            margin = top1.score - result.score
            # 分差必须严格小于阈值。将浮点误差范围内的相等值视为达到边界。
            if margin <= min_margin and not math.isclose(
                margin, min_margin, abs_tol=1e-7
            ):
                candidates.append(result)
            else:
                # 已按相似度降序排列，后续候选的分差只会更大或相等。
                break
        if len(candidates) >= 2:
            return NameMatchResult(status="ambiguous", candidates=candidates)

        return NameMatchResult(status="matched", recipe_id=top1.recipe_id)

    def _search_recipe_names(self, recipe_name: str, top_k: int = 5) -> List[RetrievalResult]:
        """通过动态超额召回获取不同菜谱的名称候选"""
        # 1.参数校验
        if top_k <= 0 or not recipe_name.strip():
            return []
        # 2.确保向量检索资源已经初始化
        self._ensure_vector_ready()
        # 3.生成查询向量，只执行一次
        query_vector = self.index_construction.embeddings.embed_query(recipe_name)

        # 4.初始化召回数量和最大召回上限
        max_fetch_k = 100
        fetch_k = min(top_k * 2, max_fetch_k)

        while True:
            # 5.调用Milvus检索，limit使用fetch_k
            results = self.index_construction.name_collection.search(
                data=[query_vector],
                anns_field="embedding",
                param={
                    "metric_type": "COSINE",
                    "params": {}
                },
                limit=fetch_k,
                output_fields=[
                    "recipe_id",
                    "name",
                    "matched_name",
                    "name_id"
                ]
            )
            search_results = []
            for hit in results[0]:
                result = RetrievalResult(
                    recipe_id=hit.entity.get("recipe_id"),
                    name=hit.entity.get("name"),
                    matched_name=hit.entity.get("matched_name"),
                    score=hit.distance
                )
                search_results.append(result)
            deduplicated_results = self._deduplicate_results(search_results, top_k)

            # 同一菜谱的多个别名会占用召回名额。去重后若仍不足，扩大查询范围，
            # 直到取够、达到上限，或本次返回数小于请求量（已无更多命中）。
            if len(deduplicated_results) >= top_k \
                    or fetch_k >= max_fetch_k \
                    or len(search_results) < fetch_k:
                return deduplicated_results
            fetch_k = min(fetch_k * 2, max_fetch_k)
