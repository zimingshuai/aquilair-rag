"""提取 HTML 文件的正文文本并包装为 LangChain 文档。

主要 Input：本地 .html 文件路径。
主要 Output：包含纯文本内容和来源路径的 LangChain ``Document``。
"""

from typing import Iterator

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader


# ===========一、HTML 加载器==========
class HTMLLoader(BaseLoader):
    """从 HTML 文件提取去标签后的正文文本。

    Input:
        filepath: 待解析的本地 HTML 文件路径。
    Return:
        通过 ``lazy_load`` 产出一个包含正文纯文本的 ``Document``。
    """

    def __init__(self, filepath: str) -> None:
        """初始化 HTML 加载器。

        Args:
            filepath: 待解析的本地 HTML 文件路径。
        Returns:
            None。
        """
        # filepath：当前加载器处理的 HTML 文件路径。
        self.filepath = filepath

    def lazy_load(self) -> Iterator[Document]:
        """按 LangChain 加载器协议生成文档。

        Yields:
            ``page_content`` 为去标签正文、``metadata.source`` 为文件路径的
            ``Document`` 对象。
        Raises:
            OSError: 文件不存在或不可读时透传对应异常。
        """
        # 知识库文档统一按 UTF-8 解码，不猜测编码。
        with open(self.filepath, "r", encoding="utf-8") as html_file:
            soup = BeautifulSoup(html_file.read(), "html.parser")
        # 先移除脚本/样式等非正文节点，再取块级文本。
        for noise_tag in soup(["script", "style", "noscript", "template"]):
            noise_tag.decompose()
        yield Document(
            page_content=soup.get_text(separator="\n"),
            metadata={"source": self.filepath},
        )


# ===========二、模块调试入口==========
if __name__ == "__main__":
    html_loader = HTMLLoader(filepath="../samples/ocr_08.html")
    documents = html_loader.load()
    print(documents)
