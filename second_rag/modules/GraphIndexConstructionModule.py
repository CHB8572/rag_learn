"""
GraphIndexConstructionModule.py
功能描述：加载本地向量模型，分别构建菜谱内容索引和名称索引。
作者：chb
创建时间：2026/12/16
"""
from pathlib import Path
from dotenv import load_dotenv
import os
import hashlib
from langchain_huggingface import HuggingFaceEmbeddings
from typing import List
from langchain_core.documents import Document
from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection
)

# 模型目录位于当前模块同级的 models 下，使用文件路径避免依赖启动目录。
MODEL_PATH = Path(__file__).resolve().parents[0] / "models/bge-small-zh-v1.5"


class GraphIndexConstructionModule:

    def __init__(self, model_name: str = str(MODEL_PATH), index_save_path: str = "./vector_index"):
        load_dotenv()
        self.model_name = model_name
        self.index_save_str = index_save_path
        self.embeddings = None
        self.vectorstore = None
        self.collection = None
        self.name_collection = None
        self._load_embedding_model()
        self._connect_milvus()
        self._create_name_collection()
        self._create_collection()

    def _load_embedding_model(self):
        """加载Embedding模型"""
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={'normalize_embeddings': True}
        )

    def _connect_milvus(self):
        # 连接Milvus数据库
        # 1.建立Milvus连接
        connections.connect(
            alias="default",
            host=os.getenv("MILVUS_HOST"),
            port=os.getenv("MILVUS_PORT")
        )
        # 2.获取当前数据库中的所有集合
        collections = utility.list_collections()

        # 3.打印连接成功信息和集合列表
        print(f"连接成功!!! 现在的集合是{collections}")

    def _create_collection(self):
        # 创建集合并定义字段
        # 1.定义集合名称
        collection_name = "recipe_chunks"

        # 2.判断集合是否已经存在
        if utility.has_collection(collection_name):
            self.collection = Collection(collection_name)
            return

        # 3.定义8个字段
        fields = [
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=128, is_primary=True, auto_id=False),
            FieldSchema(name="recipe_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="chunk_type", dtype=DataType.VARCHAR, max_length=32),
            FieldSchema(name="name", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=128, nullable=True),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=512),
            FieldSchema(name="difficulty", dtype=DataType.FLOAT, nullable=True),
        ]
        # 4.创建CollectionSchema
        schema = CollectionSchema(
            fields=fields,
            description="中式菜谱知识图谱向量集合",
            enable_dynamic_field=False
        )
        # 5.创建Collection并保存到self.collection
        print("开始创建RecipeChunksCollection...")
        self.collection = Collection(schema=schema, name=collection_name)

    def _generate_embeddings(self, documents: List[Document]) -> List[List[float]]:
        # 批量生成文档向量
        texts = [doc.page_content for doc in documents]
        return self.embeddings.embed_documents(texts)

    def build_index(self, documents):
        """按分块主键写入内容向量，创建缺失的索引并加载集合。"""
        if not documents:
            print("没有需要构建索引的文档")
            return

        # 1.批量生成文档向量,并组装为Milvus实体
        entities = self._prepare_entities(documents, self._generate_embeddings(documents))

        # 2.使用upsert写入Milvus
        result = self.collection.upsert(entities)

        # 3.执行flush刷新数据
        self.collection.flush()
        print(f"成功写入{result.upsert_count}条数据")

        # 4.创建向量索引

        index_params = {
            "index_type": "FLAT",  # 索引算法
            "metric_type": "COSINE",  # 相似度计算方式
            "params": {
            }
        }
        if not self.collection.has_index():
            self.collection.create_index(
                field_name="embedding",
                index_params=index_params
            )

        # 5.加载集合供后续检索
        self.collection.load()
        print("向量索引构建完成，集合已加载")

    @staticmethod
    def _prepare_entities(documents: List[Document], vectors: List[List[float]]) -> List[dict]:
        """将文档，元数据和向量组装为Milvus实体"""
        entities = []
        for doc, vector in zip(documents, vectors, strict=True):
            # 严格按输入顺序配对，文档与向量数量不一致时由 strict=True 报错。
            entity = {
                **doc.metadata,
                "embedding": vector,
                "text": doc.page_content
            }
            entities.append(entity)

        return entities

    def _create_name_collection(self):
        """创建或获取菜谱名称向量集合。"""
        # 1. 定义集合名称
        collection_name = "recipe_names"
        # 2. 判断集合是否已经存在
        if utility.has_collection(collection_name):
            self.name_collection = Collection(collection_name)
            return
        # 3. 定义集合字段
        fields = [
            FieldSchema(name="recipe_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="matched_name", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="name_id", dtype=DataType.VARCHAR, max_length=128, is_primary=True, auto_id=False),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=512),
            FieldSchema(name="name", dtype=DataType.VARCHAR, max_length=512)
        ]
        # 4. 创建CollectionSchema
        collection_schema = CollectionSchema(
            fields=fields,
            description="中式菜谱别名向量集合"
        )
        # 5. 创建集合并赋值给self.name_collection
        print("开始创建RecipeNameCollection...")
        self.name_collection = Collection(schema=collection_schema, name=collection_name)

    @staticmethod
    def _generate_name_id(recipe_id: str, matched_name: str) -> str:
        """根据菜谱ID和名称生成稳定的向量记录主键。"""
        # 1. 将菜谱 ID 与命中名称共同作为主键来源，区分不同菜谱的同名记录。
        text = f"{recipe_id}: {matched_name.strip()}"

        # 2. 将字符串转换为UTF-8字节数据
        text_bytes = text.encode("utf-8")

        # 3. 计算SHA-256摘要并返回十六进制字符串
        return hashlib.sha256(text_bytes).hexdigest()

    def _generate_name_embeddings(self, records: List[dict]) -> List[List[float]]:
        """将菜谱标准名称和别名批量转换为向量。"""

        # 1. 判断输入是否为空
        if not records:
            return []
        # 2. 提取所有需要向量化的名称
        texts = [record["matched_name"] for record in records]
        # 3. 调用Embedding模型进行批量向量化,并返回
        return self.embeddings.embed_documents(texts)

    def _prepare_name_entities(self, records: List[dict], vectors: List[List[float]]) -> List[dict]:
        """将菜谱名称记录和向量组装为Milvus实体数据。"""
        # 1. 创建保存实体的列表
        name_entities = []
        # 2. 使用zip同时遍历名称记录和向量
        for record, vector in zip(records, vectors, strict=True):
            # 3. 调用_generate_name_id生成稳定主键
            name_id = self._generate_name_id(record["recipe_id"], record["matched_name"])
            # 4. 构建包含五个字段的实体字典
            entity = {
                **record,
                "name_id": name_id,
                "embedding": vector
            }

            # 5. 将实体添加到列表
            name_entities.append(entity)
        # 6. 返回实体列表
        return name_entities

    def build_name_index(self, records: List[dict]):
        """构建菜谱名称向量索引。"""

        # 1. 判断原始记录是否为空
        if not records:
            return
        # 2. 调用_generate_name_embeddings生成向量
        embeddings = self._generate_name_embeddings(records)
        # 3. 调用_prepare_name_entities构建实体
        entities = self._prepare_name_entities(records, embeddings)
        # 4. 按主键新增或更新名称向量。已从图谱删除的别名不会被本次 upsert 清除。
        result = self.name_collection.upsert(entities)
        # 5. 持久化数据
        self.name_collection.flush()   # 将已写入的数据进行持久化，并封闭当前的数据段
        print(f"成功写入{result.upsert_count}条名称向量")
        # 6. 创建向量索引
        name_index_params = {
            "index_type": "FLAT",
            "metric_type": "COSINE",  # 相似度计算方式
            "params": {
            }
        }
        if not self.name_collection.has_index():
            self.name_collection.create_index(
                field_name="embedding",
                index_params=name_index_params
            )
        # 7. 加载集合
        self.name_collection.load()



