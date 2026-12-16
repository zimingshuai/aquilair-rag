"""读取纯文本文件并包装为 LangChain 文档。

主要 Input：本地 .txt 文件路径。
主要 Output：包含原文文本和来源路径的 LangChain ``Document``。
"""

from typing import Iterator

from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader


# ===========一、文本文件加载器==========
class TextFileLoader(BaseLoader):
    """从纯文本文件提取原文并包装为 LangChain 文档。

    Input:
        filepath: 待解析的本地文本文件路径。
    Return:
        通过 ``lazy_load`` 产出一个包含全文的 ``Document``。
    """

    def __init__(self, filepath: str) -> None:
        """初始化文本文件加载器。

        Args:
            filepath: 待解析的本地文本文件路径。
        Returns:
            None。
        """
        # filepath：当前加载器处理的文本文件路径。
        self.filepath = filepath

    def lazy_load(self) -> Iterator[Document]:
        """按 LangChain 加载器协议生成文档。

        Yields:
            ``page_content`` 为文件原文、``metadata.source`` 为文件路径的
            ``Document`` 对象。
        Raises:
            OSError: 文件不存在或不可读时透传对应异常。
            UnicodeDecodeError: 文件不是合法 UTF-8 时抛出。
        """
        # 知识库文档统一按 UTF-8 解码，不猜测编码。
        with open(self.filepath, "r", encoding="utf-8") as text_file:
            yield Document(
                page_content=text_file.read(),
                metadata={"source": self.filepath},
            )


# ===========二、模块调试入口==========
if __name__ == "__main__":
    text_loader = TextFileLoader(filepath="../samples/ocr_06.txt")
    documents = text_loader.load()
    print(documents)
