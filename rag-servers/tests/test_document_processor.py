"""DocumentProcessor 父子分块行为的单元测试。

主要 Input：临时目录中的 .txt / .md 样例文件与分块参数。
主要 Output：对 ``process`` / ``process_nodes`` 产出结构与父子
对应关系的断言结果。

父块策略按测试目的选择：``recursive`` 走真实递归切分；
``semantic`` + 带标题 Markdown 命中结构切分路径。两者均不触发
达摩院语义模型推理。
"""

from pathlib import Path

import pytest

from sources.documents.document_processor import DocumentProcessor


# ===========一、测试夹具与样例工具==========
@pytest.fixture()
def recursive_processor() -> DocumentProcessor:
    """构造走真实递归切分的处理器实例。

    Returns:
        父块策略覆盖为 ``recursive`` 的 ``DocumentProcessor``，
        避免测试触发语义模型推理。
    """
    chunk_processor = DocumentProcessor()
    # parent_split_strategy：覆盖配置默认的 semantic，走纯递归路径。
    chunk_processor.parent_split_strategy = "recursive"
    return chunk_processor


def _write_text_file(directory: Path, name: str, content: str) -> str:
    """在临时目录写入样例文件并返回路径字符串。

    Args:
        directory: pytest 提供的临时目录。
        name: 样例文件名（扩展名决定加载器与切分路由）。
        content: 样例文本内容。
    Returns:
        样例文件的绝对路径字符串。
    """
    sample_file = directory / name
    sample_file.write_text(content, encoding="utf-8")
    return str(sample_file)


# ===========二、process 分块字段测试==========
def test_process_short_text_chunk_fields(recursive_processor, tmp_path):
    """短文本（≤子块大小）走完 process 后字段集合与父子对应正确。"""
    sample_path = _write_text_file(
        tmp_path,
        "sample.txt",
        "条款编号１２３：本条款用于验证字段与父子对应关系。",
    )

    chunks = recursive_processor.process(
        sample_path,
        knowledge_id="kb-test",
        doc_id="doc-1",
        object_key="kb-test/doc-1/sample.txt",
        title="样例文档",
    )

    #   1. 单父块单子块：字段集合完整
    assert len(chunks) == 1
    chunk = chunks[0]
    assert set(chunk.keys()) == {
        "id",
        "parent_id",
        "parent_content",
        "text",
        "knowledge_id",
        "doc_id",
        "object_key",
        "source",
        "title",
        "timestamp",
    }
    #   2. 全角字符经 NFKC 归一化，id 与父子对应正确
    expected_text = "条款编号123:本条款用于验证字段与父子对应关系。"
    assert chunk["id"] == "doc_doc-1_parent_0_child_0"
    assert chunk["parent_id"] == "doc_doc-1_parent_0"
    assert chunk["parent_content"] == expected_text
    assert chunk["text"] == expected_text
    #   3. 溯源字段与时间戳类型正确；source 缺省回退 knowledge_id
    assert chunk["knowledge_id"] == "kb-test"
    assert chunk["doc_id"] == "doc-1"
    assert chunk["object_key"] == "kb-test/doc-1/sample.txt"
    assert chunk["source"] == "kb-test"
    assert chunk["title"] == "样例文档"
    assert isinstance(chunk["timestamp"], int)


def test_process_id_stable(recursive_processor, tmp_path):
    """同一输入两次调用产生完全一致的子块 id 序列。"""
    sample_path = _write_text_file(tmp_path, "sample.txt", "稳定标识验证文本。")

    chunks_first = recursive_processor.process(
        sample_path,
        knowledge_id="kb-test",
        doc_id="doc-1",
        object_key="kb-test/doc-1/sample.txt",
        title="样例文档",
    )
    chunks_second = recursive_processor.process(
        sample_path,
        knowledge_id="kb-test",
        doc_id="doc-1",
        object_key="kb-test/doc-1/sample.txt",
        title="样例文档",
    )

    assert [chunk["id"] for chunk in chunks_first] == [
        chunk["id"] for chunk in chunks_second
    ]


def test_process_empty_text(recursive_processor, tmp_path):
    """纯空白文本不产出分块，process 与 process_nodes 均返回空。"""
    sample_path = _write_text_file(tmp_path, "empty.txt", "   \n\t\n")

    assert (
        recursive_processor.process(
            sample_path,
            knowledge_id="kb-test",
            doc_id="doc-1",
            object_key="kb-test/doc-1/empty.txt",
            title="空文档",
        )
        == []
    )
    parents, children = recursive_processor.process_nodes(
        sample_path,
        knowledge_id="kb-test",
        doc_id="doc-1",
        object_key="kb-test/doc-1/empty.txt",
        title="空文档",
    )
    assert parents == []
    assert children == []


# ===========三、process_nodes 父子关系测试==========
def test_process_nodes_parents_children_consistency(recursive_processor, tmp_path):
    """多父块场景下 process_nodes 的父子关系一致。"""
    # lines：每行约 55 字符的正文，总长约 1700 字符（> 父块大小 1200）。
    lines = [
        f"第{index}行：{'句子内容用于填充长度。' * 5}" for index in range(1, 31)
    ]
    sample_path = _write_text_file(tmp_path, "sample.txt", "\n".join(lines))

    parents, children = recursive_processor.process_nodes(
        sample_path,
        knowledge_id="kb-test",
        doc_id="doc-2",
        object_key="kb-test/doc-2/sample.txt",
        title="长文档",
        source="test-source",
    )

    #   1. 超过父块大小：至少产生两个父块，父子 id 集合对应
    assert len(parents) >= 2
    parent_ids = {parent["id"] for parent in parents}
    assert parent_ids == {child["parent_id"] for child in children}
    #   2. 子块 id 前缀与父块一致，parent_content 与父块 text 一致
    parent_by_id = {parent["id"]: parent for parent in parents}
    for child in children:
        assert child["id"].startswith(f"{child['parent_id']}_child_")
        assert child["parent_content"] == parent_by_id[child["parent_id"]]["text"]
        assert child["source"] == "test-source"
    #   3. 父块字典结构与溯源元数据正确
    for parent in parents:
        assert set(parent.keys()) == {"id", "text", "metadata"}
        assert parent["metadata"]["doc_id"] == "doc-2"
        assert isinstance(parent["metadata"]["timestamp"], int)


def test_process_markdown_structure_parents(tmp_path):
    """semantic 策略下带标题的 Markdown 命中结构切分路径，父块以标题行开头。"""
    # markdown_content：正文各约 640 字符，两段合并会超过父块大小，保持两父块。
    markdown_content = (
        "# 标题一\n\n" + "段落甲。" * 160 + "\n\n# 标题二\n\n" + "段落乙。" * 160 + "\n"
    )
    sample_path = _write_text_file(tmp_path, "sample.md", markdown_content)
    structure_processor = DocumentProcessor()

    parents, children = structure_processor.process_nodes(
        sample_path,
        knowledge_id="kb-test",
        doc_id="doc-3",
        object_key="kb-test/doc-3/sample.md",
        title="结构文档",
    )

    #   1. 结构切分保住标题边界：两个父块各以标题行开头
    assert len(parents) == 2
    assert parents[0]["text"].startswith("# 标题一")
    assert parents[1]["text"].startswith("# 标题二")
    #   2. 每个父块下都有子块且 id 对应
    assert {child["parent_id"] for child in children} == {
        parent["id"] for parent in parents
    }
