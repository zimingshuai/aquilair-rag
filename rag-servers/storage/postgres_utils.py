"""提供 PostgreSQL 账本使用的纯标识工具。

主要 Input：知识库标识与原始文件名。
主要 Output：可稳定复算的文档标识。
"""

import hashlib


# ===========一、文档标识==========
def stable_doc_id(knowledge_id: str, name: str) -> str:
    """根据知识库标识与原始文件名生成稳定文档标识。

    Args:
        knowledge_id: 文档所属知识库标识。
        name: 对象键最后一段表示的原始文件名。
    Returns:
        知识库与文件名组合值 SHA-1 摘要的前 16 位。
    """
    # identity：使用空字符分隔两个业务字段，避免简单拼接产生边界歧义。
    identity = f"{knowledge_id}\0{name}"
    return hashlib.sha1(identity.encode("utf-8")).hexdigest()[:16]
