"""
config.py
功能描述：
作者：chb
创建时间：2026/12/11
"""
from dataclasses import dataclass


@dataclass
class RAGConfig:
    temperature: float = 0.1
    max_tokens: int = 2048
    top_k: int = 3
    data_path: str = "./data/cook"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    index_save_path: str = "./vector_index"
    llm_model: str = "deepseek-flash"


DEFAULT_CONFIG = RAGConfig()


