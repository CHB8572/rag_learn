"""
GraphIndexConstructionModule.py
功能描述：加载本地向量模型，为菜谱子文档构建索引。
作者：chb
创建时间：2026/12/16
"""
from pathlib import Path
from dotenv import load_dotenv
import os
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

# 从当前文件定位仓库根目录，避免启动目录变化导致模型路径失效。
MODEL_PATH = Path(__file__).resolve().parents[0] / "models/bge-small-zh-v1.5"


class GraphIndexConstructionModule:

    def __init__(self, model_name: str = str(MODEL_PATH), index_save_path: str = "./vector_index"):
        load_dotenv()
        self.model_name = model_name
        self.index_save_str = index_save_path
        self.embeddings = None
        self.vectorstore = None
        self.collection = None
        self._load_embedding_model()
        self._connect_milvus()
        self._create_collection()

    def _load_embedding_model(self):
        # 加载Embedding模型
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
        print("开始创建Collection...")
        self.collection = Collection(schema=schema, name=collection_name)

    def _generate_embeddings(self, documents: List[Document]) -> List[List[float]]:
        # 批量生成文档向量
        texts = [doc.page_content for doc in documents]
        return self.embeddings.embed_documents(texts)

    def build_index(self, documents):
        # 将数据写入Milvus并构建索引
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
                # "nlist" :16   # 聚类的数量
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
            # 取出文档的元数据
            entity = {
                **doc.metadata,
                "embedding": vector,
                "text": doc.page_content
            }
            entities.append(entity)

        return entities

