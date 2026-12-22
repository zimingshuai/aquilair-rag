"""v1 查询接口共享依赖单例：本体配置与账本（测试可替换模块属性）。

主要 Input：项目配置单例。
主要 Output：供 v1 目录与检索服务读取的本体配置与账本对象。
"""

from base.config import shared_ontology_config
from vector_store.ontology_ledger import OntologyLedger


ontology_config = shared_ontology_config()
ontology_ledger = OntologyLedger()
