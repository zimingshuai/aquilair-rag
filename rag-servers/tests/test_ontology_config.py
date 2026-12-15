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

from ontology.config import OntologyConfig


# ===========一、测试常量==========
# MOCK_BASE_URL：测试用平台根地址（假值，非真实服务；真实地址只进 config.ini）。
MOCK_BASE_URL = "https://ontology-mock.example.com/metadata"
# MOCK_PROJECT_ID：测试用本体项目 ID（全零 UUID 假值）。
MOCK_PROJECT_ID = "00000000-0000-0000-0000-000000000000"
# TOKEN_ENV_NAME：本体平台接口令牌的环境变量名（被测模块约定的注入口）。
TOKEN_ENV_NAME = "RAG_METADATA_API_TOKEN"


# ===========一 A、测试辅助==========
def _write_ini(tmp_path, ontology_lines=None, base_url=MOCK_BASE_URL, project_id=MOCK_PROJECT_ID) -> str:
    """写出临时 INI 配置文件；两个必填项默认写假值，传 None 去掉对应行。

    Args:
        tmp_path: pytest 提供的临时目录。
        ontology_lines: ``[ontology]`` 段内的额外配置行；为 None 时整个
            段都不写（用于构造「无段」场景）。
        base_url: ``platform_base_url`` 行的取值；None 表示不写该行。
        project_id: ``project_id`` 行的取值；None 表示不写该行。
    Returns:
        临时配置文件的绝对路径字符串。
    """
    text = "[logger]\nlog_file = logs/app.log\n"
    if ontology_lines is not None:
        text += "[ontology]\n"
        if base_url is not None:
            text += f"platform_base_url = {base_url}\n"
        if project_id is not None:
            text += f"project_id = {project_id}\n"
        if ontology_lines:
            text += f"{ontology_lines}\n"
    path = tmp_path / "config.ini"
    path.write_text(text, encoding="utf-8")
    return str(path)


# ===========二、必填项校验==========
def test_missing_section_reports_both_required_fields(tmp_path) -> None:
    """验证配置文件无 [ontology] 段时一次性报出两个必填项未配置。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；漏报任一必填项即失败。
    """
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path))
    message = str(excinfo.value)
    assert "platform_base_url 未配置" in message
    assert "project_id 未配置" in message


def test_missing_project_id_reports_not_configured(tmp_path) -> None:
    """验证地址合法但缺 project_id 时只报 project_id 未配置。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；误报其他必填项或漏报即失败。
    """
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, "", project_id=None))
    message = str(excinfo.value)
    assert "project_id 未配置" in message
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
    # 集合名默认值：规格规定的调参默认（rag_ontology / rag_ontology_ledger）。
    assert config.COLLECTION_NAME == "rag_ontology"
    assert config.LEDGER_COLLECTION_NAME == "rag_ontology_ledger"
    assert config.DENSE_INDEX_TYPE == "FLAT"
    assert config.METRIC_TYPE == "IP"
    assert config.NLIST == 10
    assert config.NPROBE == 2
    assert config.HNSW_M == 16
    assert config.HNSW_EF_CONSTRUCTION == 200
    assert config.HNSW_EF == 128
    assert config.RETRIEVAL_K == 5
    assert config.RECALL_RATIO == 3
    # 编码批大小默认值：同步分批编码的调参默认（64 条/批）。
    assert config.ENCODE_BATCH_SIZE == 64
    assert config.TIMEOUT_SECONDS == 30
    assert config.API_TOKEN == ""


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
    # 三个互不相关的违规：URL 协议、索引类型枚举、非正数（必填项均已写全）。
    lines = "dense_index_type = IVF_PQ\nretrieval_k = 0"
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, lines, base_url="ftp://x"))
    message = str(excinfo.value)
    assert "ftp" in message
    assert "IVF_PQ" in message
    assert "retrieval_k" in message
    assert "[ontology]" in message
    assert "[retrieval]" not in message
    assert "未配置" not in message


def test_ivf_probe_exceeds_list_reports_ontology_section(tmp_path) -> None:
    """验证 IVF_FLAT 下 nprobe > nlist 的违规指向 [ontology] 段。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；core 校验消息段名未被改写时即失败。
    """
    lines = "dense_index_type = IVF_FLAT\nnlist = 4\nnprobe = 8"
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, lines))
    message = str(excinfo.value)
    assert "nprobe" in message
    assert "[ontology]" in message
    assert "[retrieval]" not in message


def test_lowercase_index_type_normalized(tmp_path) -> None:
    """验证 dense_index_type 小写输入被归一化为大写并通过校验。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；小写值被拒绝或未归一化即失败。
    """
    path = _write_ini(tmp_path, "dense_index_type = flat")
    config = OntologyConfig(path)
    assert config.DENSE_INDEX_TYPE == "FLAT"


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


# ===========五、HNSW 索引参数路径==========
def test_valid_hnsw_config_passes(tmp_path) -> None:
    """验证 HNSW 索引下合法 hnsw 参数可构造且取到配置值。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；HNSW 路径构造失败或参数未透传即失败。
    """
    # 32 与 256 均落在 core 校验合法区间（m ∈ [2, 2048]，ef_construction ∈ [8, 4096]）。
    lines = "dense_index_type = HNSW\nhnsw_m = 32\nhnsw_ef_construction = 256"
    config = OntologyConfig(_write_ini(tmp_path, lines))
    assert config.DENSE_INDEX_TYPE == "HNSW"
    assert config.HNSW_M == 32
    assert config.HNSW_EF_CONSTRUCTION == 256


def test_invalid_hnsw_ef_construction_reports_ontology_section(tmp_path) -> None:
    """验证 HNSW 下 ef_construction 低于 core 合法下界时报错且指向 [ontology]。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；core 校验违规未被捕获改写（指向 [retrieval] 或抛错类型
        不符）即失败——守护 hnsw_m / ef_construction 的传参键名不被改错。
    """
    # 4 为正数（不触发本模块正数清单），但低于 core 区间下界 8，
    # 违规应只来自 core 校验并经段名改写后并入。
    lines = "dense_index_type = HNSW\nhnsw_ef_construction = 4"
    with pytest.raises(ValueError) as excinfo:
        OntologyConfig(_write_ini(tmp_path, lines))
    message = str(excinfo.value)
    assert "hnsw_ef_construction" in message
    assert "[ontology]" in message
    assert "[retrieval]" not in message
