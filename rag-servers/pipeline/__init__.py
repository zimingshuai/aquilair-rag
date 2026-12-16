"""通用 RAG 流水线包：承载文档库与本体知识库共用的底座与检索服务。

主要 Input：无（包说明模块，不承载运行逻辑）。
主要 Output：向调用方导出通用子模块——``pipeline.store``（集合底座与共享
常量）、``pipeline.ledger``（占位向量账本基类）、``pipeline.retriever``
（统一检索服务与共享编排常量）、``pipeline.embedding_client``（向量编码）、
``pipeline.hybrid_search``（混合检索力学）、``pipeline.filters``（过滤表达式
与 JSON 数组序列化）、``pipeline.llm_client``（评估裁判 LLM 客户端）。
"""
