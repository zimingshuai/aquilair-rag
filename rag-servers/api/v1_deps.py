"""v1 API 共享依赖单例：配置与账本/存储入口（测试可替换模块属性）。

主要 Input：项目配置单例与存储层单例。
主要 Output：供 v1 目录与检索服务读取的配置、账本与向量存储对象。
"""

from base.config import Config, OntologyConfig
from vector_store.collections import vector_store as vector_store
from vector_store.document_ledger import document_ledger as document_ledger
from vector_store.ontology_ledger import OntologyLedger


config = Config()
ontology_config = OntologyConfig()
ontology_ledger = OntologyLedger()
