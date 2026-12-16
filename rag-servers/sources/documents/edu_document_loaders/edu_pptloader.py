"""提取 PowerPoint 中的文本、表格和图片 OCR 文本。

主要 Input：本地 PPTX 文件路径。
主要 Output：包含提取文本和来源路径的 LangChain ``Document`` 对象。
"""

from io import BytesIO
from typing import Iterator

from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from tqdm import tqdm

from sources.documents.edu_document_loaders.edu_vlm_ocr import recognize_image


# ===========一、PPT 加载器==========
class OCRPPTLoader(BaseLoader):
    """从 PPTX 中按视觉顺序提取文本与图片 OCR 结果。

    Input:
        filepath: 待解析的本地 PPTX 文件路径。
    Return:
        通过 ``lazy_load`` 产出一个包含全部文本的 ``Document``。
    """

    def __init__(self, filepath: str) -> None:
        """初始化 PPT 加载器。

        Args:
            filepath: 待解析的本地 PPTX 文件路径。
        Returns:
            None。
        """
        # filepath：当前加载器处理的演示文稿路径。
        self.filepath = filepath

    def lazy_load(self) -> Iterator[Document]:
        """按 LangChain 加载器协议生成文档。

        Yields:
            ``page_content`` 为提取文本、``metadata.source`` 为文件路径的
            ``Document`` 对象。
        """
        extracted_text = self.ppt2text(self.filepath)
        yield Document(
            page_content=extracted_text,
            metadata={"source": self.filepath},
        )

    def ppt2text(self, filepath: str) -> str:
        """按幻灯片和形状的视觉顺序提取文本。

        Args:
            filepath: 待解析的本地 PPTX 文件路径。
        Returns:
            按幻灯片顺序拼接的文本。
        Raises:
            RuntimeError: 豆包视觉 OCR 调用失败时抛出。
            Exception: 演示文稿读取失败时透传对应异常。
        """
        presentation = Presentation(filepath)
        text_parts = []

        def extract_text(shape) -> list[str]:
            """递归提取单个形状及其子形状中的文本。

            Args:
                shape: python-pptx 形状对象。
            Returns:
                当前形状内按阅读顺序提取的文本列表。
            """
            shape_texts = []

            if shape.has_text_frame:
                shape_texts.append(shape.text.strip())

            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        for paragraph in cell.text_frame.paragraphs:
                            shape_texts.append(paragraph.text.strip())

            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                image = Image.open(BytesIO(shape.image.blob))
                image_text = recognize_image(image)
                if image_text:
                    shape_texts.append(image_text)
            elif shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                for child_shape in shape.shapes:
                    shape_texts.extend(extract_text(child_shape))
            return shape_texts

        #   1. 按幻灯片及形状视觉顺序提取内容
        progress_bar = tqdm(total=len(presentation.slides))

        for slide_index, slide in enumerate(presentation.slides):
            progress_bar.set_description(f"PPT 幻灯片索引: {slide_index}")
            progress_bar.refresh()

            sorted_shapes = sorted(
                slide.shapes,
                key=lambda shape: (shape.top, shape.left),
            )

            for shape in sorted_shapes:
                text_parts.extend(extract_text(shape))

            progress_bar.update(1)

        progress_bar.close()
        return "\n".join(text_parts)


# ===========二、模块调试入口==========
if __name__ == "__main__":
    ppt_loader = OCRPPTLoader(filepath="../samples/ocr_01.pptx")
    documents = ppt_loader.load()
    print(documents)
