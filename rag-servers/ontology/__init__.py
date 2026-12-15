"""本体元数据检索包：从本体管理平台拉取工作区模型，向量化后供 Agent 检索。

主要 Input：config.ini 的 ``[ontology]`` 段配置、环境变量
``RAG_METADATA_API_TOKEN``（平台接口令牌）与本体平台的工作区模型接口。
主要 Output：本体平台工作区模型（实体、属性、关系、规则、动作、算法、
函数七类元素）在 Milvus 元素集合与 Milvus 模型账本中的检索单元，以及
语义检索、精确列举与精确取元素三类查询能力。

模块一览（按依赖方向自底向上）：
- ``config``：读取并校验 ``[ontology]`` 段配置（fail-fast）；
- ``ledger``：Milvus 模型账本集合（每项目一行：修订号 / 状态 / 快照哈希 /
  失败原因 / 同步时间）与元素集合的精确列举、单元素查询；
- ``metadata_client``：调用本体平台接口拉取工作区模型，区分鉴权、请求与
  业务三类失败；
- ``model`` / ``operands``：工作区模型索引（正向与反向引用索引）与动作
  步骤的引用扫描；
- ``validate``：引用完整性校验，产出拒绝入库的错误与知会的警告；
- ``render``：操作数、条件、表达式与语法树的可读文本渲染；
- ``element_text`` / ``element_text_entity`` / ``element_text_rule`` /
  ``element_text_action`` / ``element_text_logic``：七类元素的可读全文与
  编码文本渲染（``element_text_decision`` 为规则决策表的可读行渲染）；
- ``element_text_extra``：嵌套节点未知键保真的通用原语（操作数与表达式
  语法树未知键收集、保真行渲染）；
- ``schema`` / ``store``：Milvus 本体集合的字段定义与存储层（字段、索引
  一致性校验）；
- ``element_payload`` / ``elements``：检索单元构建（标识、载荷、哈希、
  按字节长度校验）；
- ``indexer``：同步编排（拉取 → 变更检测 → 校验 → 单元化 → 分批编码 →
  写 Milvus → 写账本）；
- ``retriever``：检索编排（语义检索、精确列举、精确取元素）。
"""
