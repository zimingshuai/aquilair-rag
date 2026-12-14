"""本体元数据账本的 PostgreSQL 读写封装。

主要 Input：本体项目模型快照（修订号、状态、原始响应）与切分后的元素列表。
主要 Output：ontology_model 与 ontology_element 两张账本表的查询结果与整库替换结果。
"""

import json
from datetime import datetime, timezone

from psycopg2.extras import RealDictCursor, execute_values

from base.create_logger import logger
from storage import postgres_schema
from storage.postgres_client import PostgresClient, postgres_client


# ONTOLOGY_STATUS_INGESTED：成功入库后写入 ontology_model.status 的状态值。
ONTOLOGY_STATUS_INGESTED = "ingested"
# ERROR_MSG_MAX_LENGTH：失败原因入库前的最大字符数（超出部分截断）。
ERROR_MSG_MAX_LENGTH = 1000


# ===========一、本体账本读写==========
class OntologyLedger:
    """维护本体模型与本体元素两张账本表的读写。

    Input: 本体项目模型快照（含修订号与原始响应）与切分后的元素列表。
    Return: 模型状态查询、单事务整库替换、失败标记与元素的精确查询/列举/计数能力。
    """

    def __init__(self, client: PostgresClient | None = None) -> None:
        """初始化本体账本。

        Args:
            client: 可选账本客户端；缺省复用 PostgreSQL 账本包级单例。
        Returns:
            None。
        """
        # client：模型与元素读写共用的连接池客户端。
        self.client = client or postgres_client
        self.logger = logger

    def get_model(self, model_id: str) -> dict | None:
        """按项目 ID 查询本体模型行。

        Args:
            model_id: 本体项目 ID（平台 projectId）。
        Returns:
            模型字段字典；项目不存在时返回 ``None``。
        Raises:
            psycopg2.Error: 查询失败时抛出。
        """
        with self.client.connection() as connection:
            with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(postgres_schema.GET_ONTOLOGY_MODEL_SQL, (model_id,))
                row = cursor.fetchone()
        return dict(row) if row else None

    def replace_model(self, model: dict, elements: list[dict]) -> None:
        """单事务替换本体模型行并整库重建其元素行。

        Args:
            model: 模型数据，键为 ``id``（本体项目 ID）、``name``（项目名称）、
                ``platform_url``（平台接口根地址）、``revision``（工作区修订号）、
                ``element_count``（元素数量）、``snapshot``（工作区原始响应字典）、
                ``content_hash``（快照内容哈希）。
            elements: 元素列表；每项键为 ``id``（元素 ID）、``model_id``（所属项目）、
                ``element_type``（元素类型）、``ref_code``（平台引用标识）、
                ``name``（元素名称）、``enabled``（是否启用）、``parent_id``（父元素 ID）、
                ``search_text``（送编码的检索文本，原样入库）、
                ``content``（返回与重排用的可读全文，原样入库）、
                ``payload``（结构化载荷字典）、``content_hash``（载荷哈希）。
        Returns:
            None。
        Raises:
            KeyError: 元素缺少必需键时原样抛出（调用方契约，不做兜底默认值）。
            psycopg2.Error: 任一写入步骤失败时回滚并原样抛出。
        """
        # snapshot_json：JSONB 列所需的快照序列化文本。
        snapshot_json = json.dumps(model["snapshot"], ensure_ascii=False)
        # element_rows：按 INSERT 列顺序整理的元素参数行
        # （search_text/content 为纯文本列原样入库；仅 payload 需序列化）。
        element_rows = [
            (
                element["id"],                # 元素 ID（与 Milvus 主键一致）
                element["model_id"],          # 所属本体项目 ID
                element["element_type"],      # 元素类型
                element["ref_code"],          # 平台稳定引用标识
                element["name"],              # 元素名称
                element["enabled"],           # 是否启用
                element["parent_id"],         # 父元素 ID
                element["search_text"],       # 送编码的检索文本
                element["content"],           # 返回与重排用的可读全文
                json.dumps(element["payload"], ensure_ascii=False),  # 结构化载荷
                element["content_hash"],      # 载荷哈希
            )
            for element in elements
        ]
        with self.client.connection(autocommit=False) as connection:
            try:
                with connection.cursor() as cursor:
                    #   1. 覆盖写入模型行：状态置为 ingested 并刷新同步时间
                    cursor.execute(
                        postgres_schema.UPSERT_ONTOLOGY_MODEL_SQL,
                        (
                            model["id"],                 # 本体项目 ID
                            model["name"],               # 项目名称
                            model["platform_url"],       # 平台接口根地址
                            model["revision"],           # 工作区修订号
                            ONTOLOGY_STATUS_INGESTED,    # 成功入库状态
                            model["element_count"],      # 元素数量
                            snapshot_json,               # 快照序列化文本
                            model["content_hash"],       # 快照内容哈希
                            None,                        # 成功入库清空失败原因
                            datetime.now(timezone.utc),  # 本次同步时间
                        ),
                    )
                    #   2. 清空该项目旧元素行（整库替换语义）
                    cursor.execute(
                        postgres_schema.DELETE_ONTOLOGY_ELEMENTS_SQL,
                        (model["id"],),
                    )
                    #   3. 批量写入新元素行（空列表跳过，避免空 VALUES 报错）
                    if element_rows:
                        execute_values(
                            cursor,
                            postgres_schema.INSERT_ONTOLOGY_ELEMENTS_SQL,
                            element_rows,
                        )
                connection.commit()
            except Exception:
                # 任一步失败即整体回滚，不留半替换状态
                connection.rollback()
                raise
        self.logger.info(
            "====本体模型账本替换完成==: 项目 %s，修订号 %s，元素 %s 个",
            model["id"],
            model["revision"],
            len(elements),
        )

    def mark_failed(self, model_id: str, platform_url: str, error_msg: str) -> None:
        """把本体模型行标记为失败态（不覆盖已有修订号与快照）。

        Args:
            model_id: 本体项目 ID。
            platform_url: 平台接口根地址。
            error_msg: 失败原因；入库前截断到固定上限。
        Returns:
            None。
        Raises:
            psycopg2.Error: 写入失败时抛出。
        """
        # truncated_msg：截断后的失败原因，避免超长异常文本撑爆账本行。
        truncated_msg = error_msg[:ERROR_MSG_MAX_LENGTH]
        with self.client.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    postgres_schema.MARK_ONTOLOGY_MODEL_FAILED_SQL,
                    (model_id, platform_url, truncated_msg),
                )
            connection.commit()
        self.logger.info("====本体模型账本标记失败==: 项目 %s", model_id)

    def list_elements(
        self,
        model_id: str,
        element_type: str | None = None,
        include_disabled: bool = False,
    ) -> list[dict]:
        """列举本体项目的元素行（可按类型与启用状态过滤）。

        Args:
            model_id: 本体项目 ID。
            element_type: 可选元素类型过滤；为空时不过滤类型。
            include_disabled: 是否包含停用元素；默认仅返回启用元素。
        Returns:
            元素字段字典列表。
        Raises:
            psycopg2.Error: 查询失败时抛出。
        """
        # element_filters：按条件依次追加的过滤片段；params 与片段顺序一一对应。
        element_filters: list[str] = []
        params: list[str] = [model_id]
        if element_type is not None:
            element_filters.append(postgres_schema.ELEMENT_TYPE_FILTER_SQL)
            params.append(element_type)
        if not include_disabled:
            element_filters.append(postgres_schema.ENABLED_ONLY_FILTER_SQL)
        # list_sql：基础列举语句拼接过滤片段后的最终查询。
        list_sql = postgres_schema.LIST_ONTOLOGY_ELEMENTS_SQL + "".join(element_filters)
        with self.client.connection() as connection:
            with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(list_sql, tuple(params))
                rows = cursor.fetchall()
        return [dict(row) for row in rows]

    def get_element(self, model_id: str, ref_code: str) -> dict | None:
        """按项目与引用码精确查询单个元素。

        Args:
            model_id: 本体项目 ID。
            ref_code: 平台稳定引用标识。
        Returns:
            元素字段字典；不存在时返回 ``None``。
        Raises:
            psycopg2.Error: 查询失败时抛出。
        """
        with self.client.connection() as connection:
            with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(
                    postgres_schema.GET_ONTOLOGY_ELEMENT_SQL, (model_id, ref_code)
                )
                row = cursor.fetchone()
        return dict(row) if row else None

    def count_elements_by_type(self, model_id: str) -> dict[str, int]:
        """统计本体项目各元素类型的行数。

        Args:
            model_id: 本体项目 ID。
        Returns:
            元素类型到数量的映射；无元素时返回空字典。
        Raises:
            psycopg2.Error: 查询失败时抛出。
        """
        with self.client.connection() as connection:
            with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(
                    postgres_schema.COUNT_ONTOLOGY_ELEMENTS_BY_TYPE_SQL, (model_id,)
                )
                rows = cursor.fetchall()
        # element_type → total：count(*) 经 RealDictCursor 返回后转映射
        return {row["element_type"]: row["total"] for row in rows}
