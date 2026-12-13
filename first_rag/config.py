"""
config.py
功能描述：
作者：chb
创建时间：2026/12/11
"""
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


@dataclass
class RAGConfig:
    temperature: float = 0.1
    max_tokens: int = 2048
    top_k: int = 3
    data_path: str = "./data/cook"
    # 使用仓库内已有的本地模型，避免每次启动联网下载
    embedding_model: str = str(BASE_DIR / "modules" / "models" / "bge-small-zh-v1.5")
    index_save_path: str = "./vector_index"
    llm_model: str = "deepseek-flash"


DEFAULT_CONFIG = RAGConfig()


