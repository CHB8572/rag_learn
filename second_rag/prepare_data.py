"""
prepare_data.py
功能描述：更新 Neo4j 菜谱别名，再将标准名与别名写入 Milvus 名称集合。
作者：chb
创建时间：2026/12/24
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

from modules.GraphAliasPreparationModule import GraphAliasPreparationModule
from modules.GraphIndexConstructionModule import GraphIndexConstructionModule
from modules.GraphDataPreparationModule import GraphDataPreparationModule

# 1. 加载环境变量
load_dotenv(Path(__file__).with_name(".env"))


def main():
    """执行离线写入。本入口只更新名称索引，不重建菜谱内容索引。"""
    # 2. 获取Neo4j认证信息
    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
    # 3. 创建Neo4j Driver
    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth) as driver:
        database = os.getenv("NEO4J_DATABASE") or "neo4j"
        # 4. 实例化GraphAliasPreparationModule
        alias_preparation = GraphAliasPreparationModule(driver=driver,
                                                        database=database)

        # 5. 调用run方法完成知识图谱中的别名更新
        alias_preparation.run()

        # 6. 读取刚更新的 aliases，每个标准名和别名分别生成向量。
        data_preparation = GraphDataPreparationModule(driver, database=database)
        index_construct = GraphIndexConstructionModule()

        recipe_names = data_preparation.load_recipe_name()

        index_construct.build_name_index(recipe_names)


if __name__ == "__main__":
    main()


