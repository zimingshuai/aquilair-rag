"""验证 ``[ontology]`` 段配置解析与 fail-fast 校验。

主要 Input：tmp_path 写出的最小 INI 配置文件与 monkeypatch 管理的
令牌环境变量。
主要 Output：必填项缺失报错、默认值回退、归一化与违规项一次性报出的
断言结果。

不连接任何真实服务；令牌经 monkeypatch 注入 / 删除，不依赖真实 .env
中该变量的取值。测试常量均为假值（真实平台地址与项目 ID 只进
config.ini，不出现在代码与测试中）。
"""

import pytest

import base.ontology_config as ontology_config_mod
from base.config import (
    OntologyConfig,
    append_project_id_to_config,
    shared_ontology_config,
)


# ===========一、测试常量==========
# MOCK_BASE_URL：测试用平台根地址（假值，非真实服务；真实地址只进 config.ini）。
MOCK_BASE_URL = "https://ontology-mock.example.com/metadata"
# MOCK_PROJECT_ID / MOCK_PROJECT_ID_2：测试用本体项目 ID（全零/全一 UUID 假值）。
MOCK_PROJECT_ID = "00000000-0000-0000-0000-000000000000"
MOCK_PROJECT_ID_2 = "11111111-1111-1111-1111-111111111111"
# DEFAULT_INDEXED_TYPES：临时配置默认写入的入库元素类型（当前部署的取值）。
DEFAULT_INDEXED_TYPES = "rule,action,function"
# MOCK_DATABASE_NAME：测试用本体 Milvus database 名（假值，符合 Milvus 命名约束）。
MOCK_DATABASE_NAME = "ontology_db_test"
# TOKEN_ENV_NAME：本体平台接口令牌的环境变量名（被测模块约定的注入口）。
TOKEN_ENV_NAME = "RAG_METADATA_API_TOKEN"


# ===========一 A、测试辅助==========
def _write_ini(
    tmp_path,
    ontology_lines=None,
    base_url=MOCK_BASE_URL,
    project_id=MOCK_PROJECT_ID,
    indexed_types=DEFAULT_INDEXED_TYPES,
    database_name=MOCK_DATABASE_NAME,
) -> str:
    """写出临时 INI 配置文件；必填项默认写假值，传 None 去掉对应行。

    Args:
        tmp_path: pytest 提供的临时目录。
        ontology_lines: ``[ontology]`` 段内的额外配置行；为 None 时整个
            段都不写（用于构造「无段」场景）。
        base_url: ``platform_base_url`` 行的取值；None 表示不写该行。
        project_id: ``project_id``（旧键，单项目）行的取值；None 表示不写
            该行。需要多项目配置时经 ``ontology_lines`` 传 ``project_ids`` 行。
        indexed_types: ``indexed_element_types`` 行的取值；None 表示不写
            该行（构造缺省报错场景）。
        database_name: ``database_name`` 行的取值；None 表示不写该行。
    Returns:
        临时配置文件的绝对路径字符串。
    """
    text = "[logger]\nlog_file = logs/app.log\n"
    if ontology_lines is not None:
        text += "[ontology]\n"
        if database_name is not None:
            text += f"database_name = {database_name}\n"
        if base_url is not None:
            text += f"platform_base_url = {base_url}\n"
        if project_id is not None:
            text += f"project_id = {project_id}\n"
        if indexed_types is not None:
            text += f"indexed_element_types = {indexed_types}\n"
        if ontology_lines:
            text += f"{ontology_lines}\n"
    path = tmp_path / "config.ini"
    path.write_text(text, encoding="utf-8")
    return str(path)


# ===========二、必填项校验==========
def test_missing_section_reports_all_required_fields(tmp_path) -> None:
    """验证配置文件无 [ontology] 段时一次性报出全部必填项未配置。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；漏报任一必填项即失败。
    """
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path))
    message = str(excinfo.value)
    assert "database_name 未配置" in message
    assert "platform_base_url 未配置" in message
    assert "project_ids 未配置" in message
    assert "indexed_element_types 未配置" in message


def test_missing_project_id_reports_not_configured(tmp_path) -> None:
    """验证地址合法但缺项目配置时只报 project_ids 未配置。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；误报其他必填项或漏报即失败。
    """
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, "", project_id=None))
    message = str(excinfo.value)
    assert "project_ids 未配置" in message
    assert "platform_base_url 未配置" not in message


def test_blank_project_ids_reports_not_configured(tmp_path) -> None:
    """验证 project_ids 只有空白与逗号时视为未配置（解析后为空）。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；空白值被当作有效项目即失败。
    """
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, "project_ids = , ,, "))
    assert "project_ids 未配置" in str(excinfo.value)


def test_missing_database_name_reports_not_configured(tmp_path) -> None:
    """验证 database_name 键缺失时报「database_name 未配置」。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；缺失被静默放行或误报其他必填项即失败。
    """
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, "", database_name=None))
    message = str(excinfo.value)
    assert "database_name 未配置" in message
    assert "platform_base_url 未配置" not in message


# ===========三、默认值与令牌==========
def test_defaults_with_required_fields_only(tmp_path, monkeypatch) -> None:
    """验证只写两个必填项时各调参项取默认值，令牌缺失不报错。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具（删除令牌环境变量）。
    Returns:
        None；任一默认值不符即失败。
    """
    monkeypatch.delenv(TOKEN_ENV_NAME, raising=False)
    config = OntologyConfig(_write_ini(tmp_path, ""))
    assert config.PLATFORM_BASE_URL == MOCK_BASE_URL
    assert config.PROJECT_ID == MOCK_PROJECT_ID
    # 入库元素类型：默认写当前部署取值（rule/action/function）。
    assert config.INDEXED_ELEMENT_TYPES == ("rule", "action", "function")
    # 集合前缀默认值与账本集合名：规格规定的调参默认（elements / ledger）。
    assert config.COLLECTION_PREFIX == "elements"
    assert config.LEDGER_COLLECTION_NAME == "ledger"
    # database 名取夹具假值（必填项由配置注入，代码无默认值）。
    assert config.DATABASE_NAME == MOCK_DATABASE_NAME
    assert config.METRIC_TYPE == "IP"
    assert config.RETRIEVAL_K == 5
    assert config.RECALL_RATIO == 3
    # 编码批大小默认值：同步分批编码的调参默认（64 条/批）。
    assert config.ENCODE_BATCH_SIZE == 64
    assert config.TIMEOUT_SECONDS == 30
    assert config.API_TOKEN == ""


def test_index_tuning_attributes_removed(tmp_path) -> None:
    """验证已下线的 [ontology] 配置属性（索引调参项、默认检索项目）已被移除。

    Returns:
        None；断言失败说明旧属性残留（调用方可能误用）。
    """
    config = OntologyConfig(_write_ini(tmp_path, ""))
    for gone in (
        "DENSE_INDEX_TYPE",
        "NLIST",
        "NPROBE",
        "HNSW_M",
        "HNSW_EF_CONSTRUCTION",
        "HNSW_EF",
        "DEFAULT_PROJECT_ID",
    ):
        assert not hasattr(config, gone), gone


def test_ledger_collection_name_read_from_ini(tmp_path) -> None:
    """验证 ledger_collection_name 配置行被读取为 LEDGER_COLLECTION_NAME。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；读取值不符即失败。
    """
    path = _write_ini(tmp_path, "ledger_collection_name = test-ledger-collection")
    config = OntologyConfig(path)
    assert config.LEDGER_COLLECTION_NAME == "test-ledger-collection"


def test_collection_prefix_read_from_ini(tmp_path) -> None:
    """验证 collection_prefix 配置行被读取为 COLLECTION_PREFIX。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；读取值不符即失败。
    """
    path = _write_ini(tmp_path, "collection_prefix = custom_elements")
    config = OntologyConfig(path)
    assert config.COLLECTION_PREFIX == "custom_elements"


@pytest.mark.parametrize("bad_prefix", ["1elements", "ele-ments", "ele ments", ""])
def test_invalid_collection_prefix_reports_violation(tmp_path, bad_prefix) -> None:
    """验证集合前缀不以字母/下划线开头或含非法字符时报错。

    Args:
        tmp_path: pytest 提供的临时目录。
        bad_prefix: 非法前缀取值（数字开头 / 连字符 / 空格 / 空串）。
    Returns:
        None；非法前缀被放行即失败。
    """
    lines = f"collection_prefix = {bad_prefix}"
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, lines))
    message = str(excinfo.value)
    assert "collection_prefix" in message


# ===========三 A、database 名==========
def test_database_name_read_from_ini(tmp_path) -> None:
    """验证 database_name 配置行被读取为 DATABASE_NAME。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；读取值不符即失败。
    """
    path = _write_ini(tmp_path, "", database_name="custom_ontology_db")
    config = OntologyConfig(path)
    assert config.DATABASE_NAME == "custom_ontology_db"


def test_trailing_slashes_stripped(tmp_path) -> None:
    """验证 platform_base_url 尾部所有斜杠被去除。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；拼接 URL 时才会出现双斜杠问题，此处提前拦截。
    """
    path = _write_ini(tmp_path, "", base_url=f"{MOCK_BASE_URL}///")
    config = OntologyConfig(path)
    assert config.PLATFORM_BASE_URL == MOCK_BASE_URL


def test_token_read_from_env(tmp_path, monkeypatch) -> None:
    """验证令牌从环境变量读取：设置后取值，删除后为空串且不报错。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具（注入 / 删除令牌环境变量）。
    Returns:
        None；令牌缺失抛错即违背「配置期不校验令牌」的规格。
    """
    path = _write_ini(tmp_path, "")
    monkeypatch.setenv(TOKEN_ENV_NAME, "t")
    config = OntologyConfig(path)
    assert config.API_TOKEN == "t"
    monkeypatch.delenv(TOKEN_ENV_NAME, raising=False)
    reloaded = OntologyConfig(path)
    assert reloaded.API_TOKEN == ""


# ===========四、fail-fast 校验==========
def test_multiple_violations_listed_together(tmp_path) -> None:
    """验证多项非法时一次性报出，指向 [ontology] 段且不误报未配置。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；漏报任一违规项、段名指向错误或混入「未配置」即失败。
    """
    # 两个互不相关的违规：度量枚举、非正数（必填项均已写全）。
    lines = "metric_type = DOT\nretrieval_k = 0"
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, lines, base_url="ftp://x"))
    message = str(excinfo.value)
    assert "ftp" in message
    assert "DOT" in message
    assert "retrieval_k" in message
    assert "[ontology]" in message
    assert "未配置" not in message


def test_invalid_metric_type_reports_enum(tmp_path) -> None:
    """验证度量方式不在枚举内时报错并列出可选值。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；非法度量被接受或可选值缺失即失败。
    """
    lines = "metric_type = DOT"
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, lines))
    message = str(excinfo.value)
    assert "metric_type" in message
    assert "IP" in message
    assert "COSINE" in message
    assert "L2" in message


def test_lowercase_metric_type_normalized(tmp_path) -> None:
    """验证 metric_type 小写输入被归一化为大写并通过校验。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；小写值被拒绝或未归一化即失败。
    """
    path = _write_ini(tmp_path, "metric_type = ip")
    config = OntologyConfig(path)
    assert config.METRIC_TYPE == "IP"


def test_non_positive_encode_batch_size_raises(tmp_path) -> None:
    """验证 encode_batch_size 写成 0 或负数时报「必须为正数」。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；非正数被接受即失败。
    """
    for value in ("0", "-4"):
        lines = f"encode_batch_size = {value}"
        with pytest.raises(ValueError, match="必须为正数"):
            OntologyConfig(_write_ini(tmp_path, lines))


# ===========五、多项目解析==========
def test_project_ids_multi_value_parsing(tmp_path) -> None:
    """验证 project_ids 逗号分隔解析：去空白、去空段、去重保序。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；解析结果与 PROJECT_ID（首项）不符即失败。
    """
    lines = f"project_ids = {MOCK_PROJECT_ID_2} , {MOCK_PROJECT_ID} ,, {MOCK_PROJECT_ID_2}"
    config = OntologyConfig(_write_ini(tmp_path, lines, project_id=None))
    assert config.PROJECT_IDS == (MOCK_PROJECT_ID_2, MOCK_PROJECT_ID)
    assert config.PROJECT_ID == MOCK_PROJECT_ID_2  # 首项即主项目


def test_project_ids_single_value_matches_legacy_semantics(tmp_path) -> None:
    """验证 project_ids 单值时与旧键 project_id 语义一致。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；PROJECT_IDS 或 PROJECT_ID 不符即失败。
    """
    config = OntologyConfig(_write_ini(tmp_path, f"project_ids = {MOCK_PROJECT_ID}", project_id=None))
    assert config.PROJECT_IDS == (MOCK_PROJECT_ID,)
    assert config.PROJECT_ID == MOCK_PROJECT_ID


def test_project_ids_fallback_to_legacy_key(tmp_path) -> None:
    """验证未配置 project_ids 时回退读旧键 project_id（向后兼容）。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；回退未生效或 PROJECT_ID 不符即失败。
    """
    config = OntologyConfig(_write_ini(tmp_path, ""))
    assert config.PROJECT_IDS == (MOCK_PROJECT_ID,)
    assert config.PROJECT_ID == MOCK_PROJECT_ID


def test_project_ids_takes_precedence_over_legacy_key(tmp_path) -> None:
    """验证 project_ids 与 project_id 同时存在时新键优先。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；误用旧键值即失败。
    """
    lines = f"project_ids = {MOCK_PROJECT_ID_2}"
    config = OntologyConfig(_write_ini(tmp_path, lines))
    assert config.PROJECT_IDS == (MOCK_PROJECT_ID_2,)


def test_project_id_property_empty_when_ids_missing(tmp_path, monkeypatch) -> None:
    """验证皆缺项目配置报错之外，PROJECT_ID 在解析空列表时为空串。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具（删除令牌环境变量）。
    Returns:
        None；空串语义丢失即失败（校验在 _validate 统一兜底）。
    """
    from base.config import parse_project_ids

    monkeypatch.delenv(TOKEN_ENV_NAME, raising=False)
    assert parse_project_ids("") == ()
    assert parse_project_ids(" , ") == ()


# ===========六、入库元素类型解析==========
def test_indexed_types_parsing_normalization(tmp_path) -> None:
    """验证 indexed_element_types 解析：去空白、小写归一、去空段、去重保序。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；归一化结果与首项不符即失败。
    """
    config = OntologyConfig(_write_ini(tmp_path, "", indexed_types="Rule , ACTION ,,rule ,  , function"))
    assert config.INDEXED_ELEMENT_TYPES == ("rule", "action", "function")


def test_indexed_types_missing_reports_not_configured(tmp_path) -> None:
    """验证未配置 indexed_element_types（键缺失或纯空白）时报「未配置」。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；缺失被静默放行或误报其他项即失败。
    """
    #   1. 键缺失：不写该行。
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, "", indexed_types=None))
    assert "indexed_element_types 未配置" in str(excinfo.value)
    #   2. 值为纯空白与逗号：解析后为空同样视为未配置。
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, "", indexed_types=" , ,, "))
    assert "indexed_element_types 未配置" in str(excinfo.value)


def test_indexed_types_unknown_value_reports_enum(tmp_path) -> None:
    """验证含可入库类型之外取值时报错并点名非法值、列出可选三类。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；非法值被接受或可选值缺失即失败。
    """
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, "", indexed_types="rule,widget"))
    message = str(excinfo.value)
    assert "widget" in message
    # 可选值只列出可入库三类，逐项出现在提示中。
    for element_type in ("rule", "action", "function"):
        assert element_type in message
    assert "entity" not in message and "algorithm" not in message


def test_indexed_types_accepts_all_indexable_types(tmp_path) -> None:
    """验证可入库三类任意组合可通过校验，不可入库类型被拒绝。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；合法组合被拒绝或不可入库类型被放行即失败。
    """
    config = OntologyConfig(_write_ini(tmp_path, "", indexed_types="rule,action,function"))
    assert config.INDEXED_ELEMENT_TYPES == ("rule", "action", "function")
    for illegal in ("entity", "property", "relation", "algorithm"):
        with pytest.raises(ValueError) as excinfo:
            OntologyConfig(_write_ini(tmp_path, "", indexed_types=f"rule,{illegal}"))
        assert illegal in str(excinfo.value)


def test_parse_indexed_element_types_raw() -> None:
    """验证解析函数本身对空串与纯分隔符输入返回空元组。

    Args:
        无。
    Returns:
        None；空输入被误解析为有效类型即失败。
    """
    from base.config import parse_indexed_element_types

    assert parse_indexed_element_types("") == ()
    assert parse_indexed_element_types(" , ") == ()


# ===========七、项目追加与共享配置==========
def test_append_project_id_preserves_other_lines_and_returns_tuple(tmp_path) -> None:
    """追加项目 ID：仅改目标行值，其它段 / 注释 / 行顺序原样保留并返回新元组。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；返回值、其他行内容或注释被改动即失败。
    """
    path = tmp_path / "config.ini"
    # original：含多段、注释与空行的完整配置原文（LF 换行）。
    original = (
        "; 顶部注释\n"
        "[logger]\n"
        "log_dir = logs\n\n"
        "[ontology]\n"
        "; 项目列表注释\n"
        f"project_ids = {MOCK_PROJECT_ID}\n"
        "indexed_element_types = rule,action,function\n"
        "[app]\n"
        "host = 0.0.0.0\n"
    )
    path.write_bytes(original.encode("utf-8"))
    result = append_project_id_to_config(MOCK_PROJECT_ID_2, str(path))
    assert result == (MOCK_PROJECT_ID, MOCK_PROJECT_ID_2)
    expected = original.replace(
        f"project_ids = {MOCK_PROJECT_ID}\n",
        f"project_ids = {MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}\n",
    )
    assert path.read_bytes().decode("utf-8") == expected


def test_append_project_id_rejects_duplicate(tmp_path) -> None:
    """追加已在列表内的项目 ID 抛 ValueError 且文件保持不变。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；重复项目被再次写入或未抛错即失败。
    """
    path = tmp_path / "config.ini"
    original = f"[ontology]\nproject_ids = {MOCK_PROJECT_ID}\n"
    path.write_bytes(original.encode("utf-8"))
    with pytest.raises(ValueError, match="已在配置"):
        append_project_id_to_config(MOCK_PROJECT_ID, str(path))
    assert path.read_bytes().decode("utf-8") == original


def test_append_project_id_rewrites_legacy_key(tmp_path) -> None:
    """仅有旧键 project_id 时改写为 project_ids 并追加新 ID（保留缩进与分隔风格）。"""
    path = tmp_path / "config.ini"
    path.write_bytes(b"[ontology]\n  project_id = old-id\n")
    result = append_project_id_to_config("new-id", str(path))
    assert result == ("old-id", "new-id")
    assert path.read_bytes().decode("utf-8") == (
        "[ontology]\n  project_ids = old-id,new-id\n"
    )


def test_append_project_id_preserves_inline_comment(tmp_path) -> None:
    """行尾注释在追加后保留在值末尾（不丢失注释文本）。"""
    path = tmp_path / "config.ini"
    path.write_bytes(b"[ontology]\nproject_ids = old-id ; keep comment\n")
    result = append_project_id_to_config("new-id", str(path))
    assert result == ("old-id", "new-id")
    assert path.read_bytes().decode("utf-8") == (
        "[ontology]\nproject_ids = old-id,new-id ; keep comment\n"
    )


def test_append_project_id_missing_file_section_or_key(tmp_path) -> None:
    """文件不存在、缺 [ontology] 段或段内缺键时一律抛 ValueError。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；任一场景未抛 ValueError 即失败。
    """
    with pytest.raises(ValueError, match="不存在"):
        append_project_id_to_config(MOCK_PROJECT_ID_2, str(tmp_path / "missing.ini"))
    no_section = tmp_path / "no_section.ini"
    no_section.write_bytes(b"[logger]\nlog_dir = logs\n")
    with pytest.raises(ValueError, match=r"缺少 \[ontology\] 段"):
        append_project_id_to_config(MOCK_PROJECT_ID_2, str(no_section))
    no_key = tmp_path / "no_key.ini"
    no_key.write_bytes(b"[ontology]\nplatform_base_url = https://x.example.com\n")
    with pytest.raises(ValueError, match="缺少 project_ids"):
        append_project_id_to_config(MOCK_PROJECT_ID_2, str(no_key))


def test_append_project_id_preserves_crlf(tmp_path) -> None:
    """原文为 CRLF 时写回仍为 CRLF（不引入裸 LF，不改变换行风格）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；换行风格被改变即失败。
    """
    path = tmp_path / "config.ini"
    original = (
        f"[ontology]\r\nproject_ids = {MOCK_PROJECT_ID}\r\nmetric_type = IP\r\n"
    )
    path.write_bytes(original.encode("utf-8"))
    result = append_project_id_to_config(MOCK_PROJECT_ID_2, str(path))
    assert result == (MOCK_PROJECT_ID, MOCK_PROJECT_ID_2)
    assert path.read_bytes().decode("utf-8") == (
        f"[ontology]\r\nproject_ids = {MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}\r\n"
        "metric_type = IP\r\n"
    )


def test_append_project_id_keeps_original_on_replace_failure(tmp_path, monkeypatch) -> None:
    """原子替换失败时原文件不被破坏且临时文件被清理，异常原样上抛。

    Args:
        tmp_path: pytest 临时目录。
        monkeypatch: pytest 属性替换工具（注入 os.replace 故障）。
    Returns:
        None；原文件被改坏或残留临时文件即失败。
    """
    path = tmp_path / "config.ini"
    original = f"[ontology]\nproject_ids = {MOCK_PROJECT_ID}\n"
    path.write_bytes(original.encode("utf-8"))

    def _boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(ontology_config_mod.os, "replace", _boom)
    with pytest.raises(OSError, match="replace failed"):
        append_project_id_to_config(MOCK_PROJECT_ID_2, str(path))
    assert path.read_bytes().decode("utf-8") == original
    assert [item.name for item in tmp_path.iterdir()] == ["config.ini"]


def test_reload_refreshes_instance_in_place(tmp_path) -> None:
    """reload 原地刷新同一实例的 PROJECT_IDS 并保留 CONFIG_FILE。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；对象身份、路径或刷新结果不符即失败。
    """
    path = _write_ini(tmp_path, f"project_ids = {MOCK_PROJECT_ID}", project_id=None)
    config = OntologyConfig(path)
    append_project_id_to_config(MOCK_PROJECT_ID_2, path)
    config.reload()
    assert config.CONFIG_FILE == path
    assert config.PROJECT_IDS == (MOCK_PROJECT_ID, MOCK_PROJECT_ID_2)


def test_shared_ontology_config_caches_single_instance(tmp_path, monkeypatch) -> None:
    """shared_ontology_config 首次构造后缓存，后续调用返回同一实例。

    Args:
        tmp_path: pytest 临时目录。
        monkeypatch: pytest 属性替换工具（重置共享缓存避免受其它用例影响）。
    Returns:
        None；返回不同实例或路径不符即失败。
    """
    monkeypatch.setattr(ontology_config_mod, "_SHARED_ONTOLOGY_CONFIG", None)
    path = _write_ini(tmp_path, "")
    first = shared_ontology_config(path)
    second = shared_ontology_config(str(tmp_path / "other.ini"))
    assert second is first
    assert first.CONFIG_FILE == path
