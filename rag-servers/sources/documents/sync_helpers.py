"""提供同步流程使用的纯数据转换工具。

主要 Input：MinIO 对象键、文档分块和对应向量。
主要 Output：对象键中的业务标识和可写入 Milvus 的数据行。
"""

import os

from sources.documents.vector_schema import chunk_content_hash


# ===========一、对象键解析==========
def extract_name_from_key(object_key: str) -> str:
    """提取对象键中的原始文件名。

    Args:
        object_key: MinIO 对象键。
    Returns:
        对象键最后一段表示的文件名。
    """
    return os.path.basename(object_key)


def extract_kb_from_key(object_key: str) -> str:
    """提取对象键中的知识库标识。

    Args:
        object_key: MinIO 对象键。
    Returns:
        对象键第一段表示的知识库标识；无路径分隔符时返回空字符串。
    """
    return object_key.split("/")[0] if "/" in object_key else ""


# ===========二、向量行组装==========
def build_vector_rows(
    chunks: list[dict],
    dense_vectors: list[list[float]],
    sparse_vectors: list[dict[int, float]],
) -> list[dict]:
    """组装与 Milvus 分块 Schema 对应的数据行。

    Args:
        chunks: 文档分块及溯源字段列表。
        dense_vectors: 与分块逐条对应的稠密向量。
        sparse_vectors: 与分块逐条对应的稀疏向量。
    Returns:
        可直接批量写入 Milvus 的字段字典列表。每项包含分块标识、
        稠密和稀疏向量、父子文本、知识库与文档溯源字段、文本哈希、
        业务来源、标题和时间戳。
    """
    rows = []
    for chunk, dense_vector, sparse_vector in zip(
        chunks, dense_vectors, sparse_vectors
    ):
        rows.append(
            {
                "id": chunk["id"],
                "dense_vector": dense_vector,
                "sparse_vector": sparse_vector,
                "text": chunk["text"],
                "parent_id": chunk["parent_id"],
                "parent_content": chunk["parent_content"],
                "knowledge_id": chunk["knowledge_id"],
                "doc_id": chunk["doc_id"],
                "object_key": chunk["object_key"],
                "content_hash": chunk_content_hash(chunk["text"]),
                "source": chunk["source"],
                "title": chunk["title"],
                "timestamp": chunk["timestamp"],
            }
        )
    return rows
