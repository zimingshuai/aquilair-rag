"""本体知识库 /v1 API 的请求/响应契约模型（OpenAPI 单一事实源）。

主要 Input：HTTP 请求体的 pydantic 校验模型。
主要 Output：响应数据模型（Envelope、检索结果、知识库目录、条目详情）。

所有响应沿用统一信封 ``{code, message, data}``；错误时 data 为 null。
模型字段带中文说明，供 OpenAPI 生成与 MCP 封装同事阅读。
"""

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

# MAX_TOP_K：单次检索返回条数上限（读取 config.ini [retrieval] max_top_k）。
from retrieval.service import MAX_TOP_K


T = TypeVar("T")


class Envelope(BaseModel, Generic[T]):
    """成功响应统一信封。"""

    code: int = 0
    message: str = "ok"
    data: T


class ErrorEnvelope(BaseModel):
    """失败响应统一信封（code 为 HTTP 状态码，data 为 null）。"""

    code: int
    message: str
    data: Any = None


class Citation(BaseModel):
    """一条检索结果的稳定引用信息。"""

    source: str = Field(description="来源标识：本体项目的知识库 ID（ontology:<项目ID>）")
    locator: str = Field(default="", description="来源内定位：元素的引用码 ref_code")
    title: str = Field(default="", description="元素名称")


class KnowledgeBaseItem(BaseModel):
    """知识库目录条目（一个本体项目一条）。"""

    knowledge_id: str = Field(description="规范 ID：ontology:<项目ID>")
    name: str = Field(description="展示名称（平台未给出项目名称时为项目 ID）")
    description: str = Field(default="", description="描述")
    status: str = Field(description="同步状态：ingested/failed/not_synced")
    stats: dict[str, Any] = Field(
        default_factory=dict, description="统计信息：入库元素数 element_count 与修订号 revision"
    )
    config: dict[str, Any] = Field(default_factory=dict, description="可公开的配置摘要")
    created_at: str | None = Field(default=None, description="创建时间（ISO 8601）")
    updated_at: str | None = Field(default=None, description="最近同步时间（ISO 8601）")


class KnowledgeBaseListData(BaseModel):
    """知识库目录列表数据。"""

    count: int
    knowledge_bases: list[KnowledgeBaseItem]


class RetrievalFilters(BaseModel):
    """检索过滤条件。"""

    element_types: list[str] | None = Field(
        default=None,
        description="按元素类型过滤（rule/action/function）；缺省不过滤",
    )
    include_disabled: bool = Field(default=False, description="是否包含已停用元素")


class RetrievalSearchRequest(BaseModel):
    """按项目检索本体知识库的请求。"""

    query: str = Field(min_length=1, description="查询文本（去空白后为空返回 400）")
    knowledge_ids: list[str] = Field(
        min_length=1,
        description=(
            "目标本体项目列表（必填，至少 1 项），每项写 ontology:<项目ID>；"
            "不指定则整个请求被拒绝，不做任何默认检索"
        ),
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=MAX_TOP_K,
        description=f"最终返回条数上限（1~{MAX_TOP_K}，默认 5）",
    )
    score_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="每个项目内归一化融合分阈值（0=不过滤）；在合并前按项目生效",
    )
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    include_payload: bool = Field(
        default=True, description="是否返回元素完整结构化 payload（默认返回）"
    )


class RetrievalItem(BaseModel):
    """一条检索结果（一个本体元素）。"""

    knowledge_id: str = Field(description="规范知识库 ID（ontology:<项目ID>）")
    item_id: str = Field(
        description="稳定条目 ID：元素 id（可传给 /v1/retrieval/fetch）"
    )
    score: float = Field(description="项目内归一化融合分（0~1，仅用于排序参考）")
    score_source: str = Field(description="分数体系标记（当前为 fusion_normalized）")
    title: str = Field(default="", description="元素名称")
    payload: dict[str, Any] | None = Field(
        default=None,
        description="本体元素完整结构化载荷（元素定义 + 派生关联；请求 include_payload=true 时返回）",
    )
    citation: Citation
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalIssue(BaseModel):
    """单个项目检索失败时的错误条目（部分成功时返回）。"""

    knowledge_id: str
    message: str


class RetrievalSearchData(BaseModel):
    """检索响应数据。"""

    request_id: str = Field(description="请求标识（响应头 X-Request-ID 同值，可用于日志反查）")
    trace_ids: list[str] = Field(
        default_factory=list, description="各项目检索过程 trace ID（日志 retrieval_trace 行可查）"
    )
    query: str
    knowledge_ids: list[str] = Field(description="实际检索的本体项目规范 ID 列表")
    count: int
    results: list[RetrievalItem]
    errors: list[RetrievalIssue] = Field(
        default_factory=list, description="部分项目失败时的错误列表（全部失败返回 502）"
    )
    truncated: bool = Field(default=False, description="合并后是否因 top_k 截断了候选结果")
    elapsed_ms: float


class RetrievalFetchRequest(BaseModel):
    """按知识库 + 条目 ID 读取完整定义。"""

    knowledge_id: str = Field(description="规范知识库 ID（ontology:<项目ID>）")
    item_id: str = Field(min_length=1, description="检索结果中的 item_id（或本体 ref_code）")


class RetrievalFetchData(BaseModel):
    """条目详情数据。"""

    request_id: str
    knowledge_id: str
    item_id: str
    title: str = ""
    payload: dict[str, Any] | None = Field(default=None, description="本体元素完整结构化载荷")
    citation: Citation
    metadata: dict[str, Any] = Field(default_factory=dict)


class V1Error(Exception):
    """v1 服务层业务错误：携带 HTTP 状态码与可返回给调用方的消息。"""

    def __init__(self, status_code: int, message: str) -> None:
        """保存状态码与消息。"""
        super().__init__(message)
        self.status_code = status_code
        self.message = message
