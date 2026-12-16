"""通用 RAG 流水线包：提供与具体数据源无关的 Milvus 存储底座。

主要 Input：无（包说明模块，不承载运行逻辑）。
主要 Output：向调用方导出 ``pipeline.store``（集合底座）与
``pipeline.ledger``（占位向量账本基类）两个子模块。
"""
