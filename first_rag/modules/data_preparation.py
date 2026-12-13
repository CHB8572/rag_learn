"""
data_preparation.py
功能描述：
作者：chb
创建时间：2026/11/28
"""
import uuid
import hashlib
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter
from pathlib import Path


class DataPreparationModule:

    def __init__(self, data_path: str):
        self.data_path = data_path
        self.documents = []
        self.chunks = []
        self.parent_child_map = {}
        self.parent_docs_map = {}

    def load_document(self) -> List[Document]:
        # 清空历史数据
        self.documents.clear()
        self.parent_docs_map.clear()
        self.chunks.clear()
        self.parent_child_map.clear()

        data_path = Path(self.data_path)
        for file_path in data_path.rglob("*.md"):
            content = file_path.read_text(encoding="utf-8")
            # 相对路径保证跨启动一致；正文摘要让内容修改后旧索引自动失效。
            relative_path = file_path.relative_to(data_path).as_posix()
            content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            parent_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{relative_path}:{content_hash}"))
            doc = Document(page_content=content, metadata={
                "source": str(file_path),
                "parent_id": parent_id,
                "name": file_path.stem,
                "category": self._extract_category(file_path),
                "doc_type": "parent"

            })
            self.documents.append(doc)

        # 建立parent_id和对应parent文档的document对象的映射
        for doc in self.documents:
            self.parent_docs_map[doc.metadata["parent_id"]] = doc

        return self.documents

    def _markdown_header_split(self) -> List[Document]:
        # 重复分块时重建映射，避免同一批文档被重复加入。
        self.chunks.clear()
        self.parent_child_map.clear()
        head_spliter = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3")
        ]

        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=head_spliter,
            strip_headers=False
        )
        # 1.遍历self.documents 获取正文并切分 获取子文档
        for doc in self.documents:
            chunks = splitter.split_text(doc.page_content)

            for index, chunk in enumerate(chunks):
                # 先继承
                chunk.metadata.update(doc.metadata)
                # 后修改 会覆盖掉父文档原有的metadata
                chunk.metadata["doc_type"] = "child"
                chunk.metadata["chunk_id"] = str(uuid.uuid5(
                    uuid.UUID(doc.metadata["parent_id"]), f"{index}:{chunk.page_content}"
                ))
                chunk.metadata["chunk_index"] = index

                self.chunks.append(chunk)
                # 父文档与子文档的映射
                chunk_id = chunk.metadata["chunk_id"]
                parent_id = doc.metadata["parent_id"]
                self.parent_child_map[chunk_id] = parent_id

        return self.chunks

    def get_parent_documents(self, child_chunks: List[Document]) -> List[Document]:
        # 统计每个文档被提到的次数
        parent_relevance = {}
        for chunk in child_chunks:
            parent_id = chunk.metadata.get("parent_id")
            parent_relevance[parent_id] = parent_relevance.get(parent_id, 0) + 1

        # key:parent_id  value:count
        sorted_parent_ids = sorted(parent_relevance.keys(), key=lambda x: parent_relevance[x], reverse=True)

        # 按次数从多到少的顺序返回父文档document对象
        parent_docs = []
        for parent_id in sorted_parent_ids:
            if parent_id in self.parent_docs_map:
                parent_docs.append(self.parent_docs_map[parent_id])
        return parent_docs

    def _extract_category(self, file_path: Path) -> str:
        # 提取文档路径上的category字段
        parts = file_path.parts
        if "dishes" in parts:
            index = parts.index("dishes")
            if index + 1 < len(parts) - 1:
                return parts[index + 1]
        return file_path.parent.name
