"""
main.py
功能描述：
作者：chb
创建时间：2026/11/28
"""
import os
from pathlib import Path
import logging

from dotenv import load_dotenv

from config import RAGConfig, DEFAULT_CONFIG
from modules.data_preparation import DataPreparationModule
from modules.generation_intergration import GenerationIntegrationModule
from modules.index_construction import IndexConstructionModule
from modules.retrieval_optimization import RetrievalOptimizationModule

# 加载环境变量
load_dotenv()

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RecipeRAGSystem:
    """食谱RAG系统主类"""

    def __init__(self, config: RAGConfig = None):
        self.config = config or DEFAULT_CONFIG
        self.data_module = None
        self.index_module = None
        self.retrieval_module = None
        self.generation_module = None

        # 检查数据路径
        if not Path(self.config.data_path).exists():
            raise FileNotFoundError(f"数据路径不存在：{self.config.data_path}")

        # 检查密钥
        if not os.getenv("DEEPSEEK_API_KEY"):
            raise ValueError(f"DEEPSEEK密钥不存在")

    def initialize_system(self):
        """初始化所有模块"""
        print("🚀 正在初始化RAG系统...")
        # 1.初始化数据准备模块
        print("初始化数据准备模块...")
        self.data_module = DataPreparationModule(self.config.data_path)

        # 2.初始化索引构建模块
        print("初始化索引构建模块...")
        self.index_module = IndexConstructionModule(model_name=self.config.embedding_model,
                                                    index_save_path=self.config.index_save_path)
        # 3. 初始化生成集成模块
        print("🤖 初始化生成集成模块...")
        self.generation_module = GenerationIntegrationModule(model_name=self.config.llm_model,
                                                             temperature=self.config.temperature,
                                                             max_tokens=self.config.max_tokens)
        print("✅ 系统初始化完成！")

    def build_knowledge_base(self):
        """构建知识库"""
        print("\n正在构建知识库...")

        # 先生成当前分块，用于校验缓存身份及正文是否仍与源文件一致。
        print("加载食谱文档...")
        self.data_module.load_document()
        print("进行文本分块...")
        chunks = self.data_module._markdown_header_split()
        vectorstore = self.index_module.load_index(chunks)

        if vectorstore is not None:
            print("✅ 成功加载已保存的向量索引！")
        else:
            print("未找到有效的缓存索引，开始构建新索引...")

            # 4. 构建向量索引
            print("构建向量索引...")
            vectorstore = self.index_module.build_vector_index(chunks)

            # 5. 保存索引
            print("保存向量索引...")
            self.index_module.save_index()

        # 6. 初始化检索优化模块
        print("初始化检索优化...")
        self.retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)

        # 7. 显示统计信息
        # stats = self.data_module.get_statistics()
        # print(f"\n📊 知识库统计:")
        # print(f"   文档总数: {stats['total_documents']}")
        # print(f"   文本块数: {stats['total_chunks']}")
        # print(f"   菜品分类: {list(stats['categories'].keys())}")
        # print(f"   难度分布: {stats['difficulties']}")

        print("✅ 知识库构建完成！")

    def ask_with_source(self, question: str, stream: bool = False):
        """回答用户问题"""
        # 返回结果 answers:llm返回的答案  sources:相关子文档的路径来源
        result = {}

        # 1. 查询路由
        route_type = self.generation_module.query_router(question)

        # 2. 智能查询重写（根据路由类型）
        if route_type == 'list':
            rewritten_query = question  # 列表查询保持原样
        else:
            rewritten_query = self.generation_module.query_rewrite(question)

        # 3. 检索相关子块
        relevant_chunks = self.retrieval_module.hybrid_search(rewritten_query, top_k=self.config.top_k)
        result["sources"] = [doc.metadata["source"] for doc in relevant_chunks]

        # 4. 根据路由类型选择回答方式
        if route_type == 'list':
            # 列表查询：返回菜品名称列表
            relevant_docs = self.data_module.get_parent_documents(relevant_chunks)
            result["answers"] = self.generation_module.generate_list_answer(question, relevant_docs)
        else:
            # 详细查询：获取完整文档并生成详细回答
            relevant_docs = self.data_module.get_parent_documents(relevant_chunks)

            if route_type == "detail":
                # 详细查询使用分步指导模式
                result["answers"] = self.generation_module.generate_step_by_step_answer(question, relevant_docs)

            else:
                # 一般查询使用基础回答模式
                result["answers"] = self.generation_module.generate_basic_answer(question, relevant_docs)
        return result

    def ask_question(self, question: str, stream: bool = False):
        re = self.ask_with_source(question, stream)
        return re["answers"]

    def run_interactive(self):

        """运行交互式问答"""
        print("=" * 60)
        print("🍽️  尝尝咸淡RAG系统 - 交互式问答  🍽️")
        print("=" * 60)
        print("💡 解决您的选择困难症，告别'今天吃什么'的世纪难题！")

        # 初始化系统和构建知识库
        self.initialize_system()
        self.build_knowledge_base()

        while True:
            user_input = input("\n您的问题: ").strip()
            if user_input.lower() in ['退出', 'quit', 'exit']:
                break

            # 询问是否使用流式输出
            stream_choice = input("是否使用流式输出? (y/n, 默认y): ").strip().lower()
            use_stream = stream_choice != 'n'

            if use_stream:
                # 流式输出，实时显示生成过程
                for chunk in self.ask_question(user_input, stream=True):
                    print(chunk, end="", flush=True)
            else:
                # 普通输出
                answer = self.ask_question(user_input, stream=False)
                print(answer)


def main():
    """主函数"""
    try:
        # 创建RAG系统
        rag_system = RecipeRAGSystem()
        # rag_system.initialize_system()
        # rag_system.build_knowledge_base()

        # 运行交互式问答
        rag_system.run_interactive()

    except Exception as e:
        logger.error(f"系统运行出错: {e}")
        print(f"系统错误: {e}")


if __name__ == "__main__":
    main()
