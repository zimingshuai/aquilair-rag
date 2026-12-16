"""文档库数据源包：文档解析、切分、向量存储、同步与检索编排。

主要 Input：文档、查询文本、知识库标识与文档元数据。
主要 Output：文档库检索编排（``rag_system``）、检索服务（``query_service``）、
向量存储（``vector_store``）、MinIO 客户端（``minio_client``）与文档账本
（``document_ledger``）等子模块能力。
"""
