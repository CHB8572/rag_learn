"""
main.py
功能描述：
作者：chb
创建时间：2026/11/28
"""

from modules.data_preparation import DataPreparationModule
from modules.generation_intergration import GenerationIntegrationModule
from modules.index_construction import IndexConstructionModule
from modules.retrieval_optimization import RetrievalOptimizationModule


class RecipeRAGSystem:
    """食谱RAG系统主类"""
    def __init__(self, config=None):
        self.config = config
        self.data_module = None
        self.index_module = None
        self.retrival_module = None
        self.generation_module = None


    def initialize_system(self):
        self.data_module



