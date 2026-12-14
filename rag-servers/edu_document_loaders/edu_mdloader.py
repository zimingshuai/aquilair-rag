"""读取 Markdown 文本文件并包装为 LangChain 文档。

主要 Input：本地 .md/.markdown 文件路径。
主要 Output：包含原文文本和来源路径的 LangChain ``Document``。

Markdown 本身即纯文本，按 UTF-8 原文读入即可；
标题层级交给后续父子切分与 §12 结构化抽取消费。
若将来需要 AST 级解析，可替换为 UnstructuredMarkdownLoader，
本类保持 BaseLoader 协议不变（设计文档 §5.2）。
"""

from typing import Iterator

from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader


# ===========一、Markdown 加载器==========
class MarkdownFileLoader(BaseLoader):
    """从 Markdown 文件提取原文并包装为 LangChain 文档。

    Input:
        filepath: 待解析的本地 Markdown 文件路径。
    Return:
        通过 ``lazy_load`` 产出一个包含全文的 ``Document``。
    """

    def __init__(self, filepath: str) -> None:
        """初始化 Markdown 加载器。

        Args:
            filepath: 待解析的本地 Markdown 文件路径。
        Returns:
            None。
        """
        # filepath：当前加载器处理的 Markdown 文件路径。
        self.filepath = filepath

    def lazy_load(self) -> Iterator[Document]:
        """按 LangChain 加载器协议生成文档。

        Yields:
            ``page_content`` 为 Markdown 原文、
            ``metadata.source`` 为文件路径的 ``Document`` 对象。
        Raises:
            OSError: 文件不存在或不可读时透传对应异常。
            UnicodeDecodeError: 文件不是合法 UTF-8 时抛出。
        """
        # 知识库文档统一按 UTF-8 解码，不猜测编码。
        with open(self.filepath, "r", encoding="utf-8") as md_file:
            yield Document(
                page_content=md_file.read(),
                metadata={"source": self.filepath},
            )


# ===========二、模块调试入口==========
if __name__ == "__main__":
    markdown_loader = MarkdownFileLoader(filepath="../samples/ocr_05.md")
    documents = markdown_loader.load()
    print(documents)
