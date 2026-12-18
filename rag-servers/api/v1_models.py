"""知识库引擎 /v1 API 的请求/响应契约模型（OpenAPI 单一事实源）。

主要 Input：HTTP 请求体的 pydantic 校验模型。
主要 Output：响应数据模型（Envelope、检索结果、知识库目录、详情）。

所有响应沿用统一信封 ``{code, message, data}``；错误时 data 为 null。
模型字段带中文说明，供 OpenAPI 生成与 MCP 封装同事阅读。
"""

from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field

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

    source: str = Field(description="来源标识：文档为 MinIO 对象键，本体为知识库 ID")
    locator: str = Field(default="", description="来源内定位：文档为 parent_id，本体为 ref_code")
    title: str = Field(default="", description="来源标题")


class KnowledgeBaseItem(BaseModel):
    """知识库目录条目。"""

    knowledge_id: str = Field(description="规范 ID：documents:<知识库ID> 或 ontology:<项目ID>")
    kind: Literal["document", "ontology"] = Field(description="知识库类型")
    name: str = Field(description="展示名称（文档库当前以知识库 ID 作为名称）")
    description: str = Field(default="", description="描述")
    status: str = Field(
        description="状态：文档库 empty/syncing/degraded/ready；本体库 ingested/failed/not_synced"
    )
    stats: dict[str, Any] = Field(default_factory=dict, description="统计信息")
    config: dict[str, Any] = Field(default_factory=dict, description="可公开的配置摘要")
    created_at: str | None = Field(default=None, description="创建时间（ISO 8601）")
    updated_at: str | None = Field(default=None, description="更新时间（ISO 8601）")


class KnowledgeBaseListData(BaseModel):
    """知识库目录列表数据。"""

    count: int
    knowledge_bases: list[KnowledgeBaseItem]


class RetrievalFilters(BaseModel):
    """检索过滤条件（按知识库类型生效，不适用的字段会被忽略）。"""

    element_types: list[str] | None = Field(
        default=None,
        description="仅本体知识库生效：按元素类型过滤（rule/action/function）；缺省不过滤",
    )
    include_disabled: bool = Field(
        default=False, description="仅本体知识库生效：是否包含已停用元素"
    )
    doc_id: str | None = Field(
        default=None, description="仅文档知识库生效：只检索指定文档 ID 的片段"
    )


class RetrievalSearchRequest(BaseModel):
    """统一检索请求（跨文档库/本体库）。"""

    query: str = Field(min_length=1, description="查询文本（去空白后为空返回 400）")
    knowledge_ids: list[str] | None = Field(
        default=None,
        description=(
            "目标知识库规范 ID 列表；缺省时：配置了 knowledge_ids 的 API Key 取其允许集合，"
            "全量密钥只检索默认本体项目（文档库需显式指定 documents:<知识库ID>）"
        ),
    )
    top_k: int = Field(
        default=5, ge=1, le=MAX_TOP_K, description="最终返回条数上限（1~20，默认 5）"
    )
    score_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="每个知识库内归一化融合分阈值（0=不过滤）；在合并前按知识库生效",
    )
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    include_content: bool = Field(
        default=False, description="文档结果是否返回完整父块正文（默认仅返回 snippet）"
    )
    include_payload: bool = Field(
        default=True, description="本体结果是否返回完整结构化 payload（默认返回）"
    )
    snippet_max_chars: int = Field(
        default=400, ge=50, le=2000, description="snippet 最大字符数（默认 400）"
    )


class RetrievalItem(BaseModel):
    """一条统一检索结果。"""

    knowledge_id: str = Field(description="规范知识库 ID")
    knowledge_kind: Literal["document", "ontology"]
    item_id: str = Field(
        description="稳定条目 ID：文档为 chunk_id，本体为元素 id（可传给 /v1/retrieval/fetch）"
    )
    score: float = Field(description="知识库内归一化融合分（0~1，仅用于排序参考）")
    score_source: str = Field(description="分数体系标记（当前为 fusion_normalized）")
    title: str = ""
    snippet: str = Field(default="", description="紧凑片段（文档截断正文；本体为标题）")
    content: str | None = Field(default=None, description="完整父块正文（仅文档且请求 include_content）")
    payload: dict[str, Any] | None = Field(
        default=None, description="本体元素完整结构化载荷（请求 include_payload=true 时）"
    )
    citation: Citation | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalIssue(BaseModel):
    """单个知识库检索失败时的错误条目（部分成功时返回）。"""

    knowledge_id: str
    message: str


class RetrievalSearchData(BaseModel):
    """统一检索响应数据。"""

    request_id: str = Field(description="请求标识（响应头 X-Request-ID 同值，可用于日志反查）")
    trace_ids: list[str] = Field(
        default_factory=list, description="各知识库检索过程 trace ID（日志 retrieval_trace 行可查）"
    )
    query: str
    knowledge_ids: list[str] = Field(description="实际检索的知识库规范 ID 列表")
    count: int
    results: list[RetrievalItem]
    errors: list[RetrievalIssue] = Field(
        default_factory=list, description="部分知识库失败时的错误列表（全部失败返回 502）"
    )
    truncated: bool = Field(default=False, description="合并后是否因 top_k 截断了候选结果")
    elapsed_ms: float


class RetrievalFetchRequest(BaseModel):
    """按知识库 + 条目 ID 读取完整内容。"""

    knowledge_id: str = Field(description="规范知识库 ID")
    item_id: str = Field(min_length=1, description="检索结果中的 item_id（或本体 ref_code）")


class RetrievalFetchData(BaseModel):
    """条目详情数据。"""

    request_id: str
    knowledge_id: str
    knowledge_kind: Literal["document", "ontology"]
    item_id: str
    title: str = ""
    snippet: str = ""
    content: str | None = None
    payload: dict[str, Any] | None = None
    citation: Citation | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class V1Error(Exception):
    """v1 服务层业务错误：携带 HTTP 状态码与可返回给调用方的消息。"""

    def __init__(self, status_code: int, message: str) -> None:
        """保存状态码与消息。"""
        super().__init__(message)
        self.status_code = status_code
        self.message = message
