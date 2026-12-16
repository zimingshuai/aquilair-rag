"""将单张图片交给豆包视觉模型转写为 LangChain 文档。

主要 Input：本地图片路径。
主要 Output：包含识别文本和来源路径的 ``Document`` 对象。
"""

from typing import Iterator

from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader

from sources.documents.edu_document_loaders.edu_vlm_ocr import recognize_image


# ===========一、图片加载器==========
class OCRIMGLoader(BaseLoader):
    """从图片提取文本并包装为 LangChain 文档。

    Input:
        img_path: 待识别的本地图片路径。
    Return:
        通过 ``lazy_load`` 产出一个包含 OCR 文本的 ``Document``。
    """

    def __init__(self, img_path: str) -> None:
        """初始化图片加载器。

        Args:
            img_path: 待识别的本地图片路径。
        Returns:
            None。
        """
        # img_path：当前加载器处理的图片路径。
        self.img_path = img_path

    def lazy_load(self) -> Iterator[Document]:
        """按 LangChain 加载器协议生成文档。

        Yields:
            ``page_content`` 为 OCR 文本、``metadata.source`` 为图片路径的
            ``Document`` 对象。
        """
        extracted_text = self.img2text()
        yield Document(
            page_content=extracted_text,
            metadata={"source": self.img_path},
        )

    def img2text(self) -> str:
        """用豆包视觉模型识别图片中的文本。

        Returns:
            按阅读顺序转写的文本；图中无文字时返回空字符串。
        Raises:
            RuntimeError: 豆包视觉 OCR 调用失败时抛出，由同步链路
                标记文档 failed 并在下轮重试。
        """
        return recognize_image(self.img_path)


# ===========二、模块调试入口==========
if __name__ == "__main__":
    image_loader = OCRIMGLoader(img_path="../samples/ocr_04.png")
    documents = image_loader.load()
    print(documents)
