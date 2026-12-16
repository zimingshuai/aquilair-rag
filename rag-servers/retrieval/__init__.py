"""查询检索模块：统一检索服务、混合检索力学、文档库与本体检索入口。

主要 Input：查询文本、检索目标、过滤表达式与检索参数。
主要 Output：``retrieval.service``（统一检索服务与常量）、``retrieval.hybrid_search``
（混合检索与归一化）、``retrieval.knowledge``（文档库检索与共享查询服务）、
``retrieval.ontology``（本体检索与共享查询服务）。
"""
