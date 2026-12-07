"""
main.py
功能描述：
作者：chb
创建时间：2026/11/28
"""

from modules.data_preparation import DataPreparationModule
from modules.data_preparation import MarkdownHeaderTextSplitter

data_module = DataPreparationModule("./data")
documents = data_module.load_document()
# 切分子文档
chunks = data_module._markdown_header_split()

print(len(documents))
print(len(chunks))
print(len(data_module.parent_child_map))

if documents:
    print(documents[0].page_content)

if chunks:
    print("子文档")
    print(chunks[0].page_content)


print(f"共加载了{len(documents)}个文档")
