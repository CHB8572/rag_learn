"""
main.py
功能描述：预览一份从知识图谱生成的菜谱文档。
作者：chb
创建时间：2026/12/15
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

from modules.GraphDataPreparationModule import GraphDataPreparationModule


def main():
    load_dotenv(Path(__file__).with_name(".env"))
    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth) as driver:
        preparation = GraphDataPreparationModule(driver, os.getenv("NEO4J_DATABASE") or "neo4j")
        documents = preparation.load_documents("咖喱炒蟹")
        if not documents:
            print("没有找到咖喱炒蟹，请检查菜谱是否已导入。")
        for document in documents:
            print(document.metadata)
            print(document.page_content)


if __name__ == "__main__":
    main()
