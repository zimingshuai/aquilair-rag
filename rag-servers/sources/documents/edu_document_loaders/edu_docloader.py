"""提取 Word 文档中的段落、表格文本和图片 OCR 文本。

主要 Input：本地 DOCX 文件路径。
主要 Output：包含提取文本和来源路径的 LangChain ``Document`` 对象。
"""

from io import BytesIO
from typing import Iterator

from docx import Document as load_docx
from docx import ImagePart
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from PIL import Image
from tqdm import tqdm

from sources.documents.edu_document_loaders.edu_vlm_ocr import recognize_image


# ===========一、Word 加载器==========
class OCRDOCLoader(BaseLoader):
    """从 DOCX 文档提取文本和图片 OCR 结果。
    Input:
        filepath: 待解析的本地 DOCX 文件路径。
    Return:
        通过 ``lazy_load`` 产出一个包含全部文本的 ``Document``。
    """

    def __init__(self, filepath: str) -> None:
        """初始化 Word 加载器。
        Args:
            filepath: 待解析的本地 DOCX 文件路径。
        Returns:
            None。
        """
        # filepath：当前加载器处理的 Word 文档路径。
        self.filepath = filepath

    def _ocr_element_images(self, docx_document, element) -> str:
        """用豆包视觉识别指定 Word XML 元素下的全部内嵌图片。

        Args:
            docx_document: 已打开的 python-docx 文档对象。
            element: 待扫描的 XML 元素（段落或表格单元格）。
        Returns:
            按出现顺序换行拼接的图片 OCR 文本；元素内无图片时为空字符串。
        Raises:
            RuntimeError: 豆包视觉 OCR 调用失败时抛出。
        """
        ocr_lines = []
        for image_element in element.xpath(".//pic:pic"):
            relationship_ids = image_element.xpath(".//a:blip/@r:embed")
            for relationship_id in relationship_ids:
                image_part = docx_document.part.related_parts[relationship_id]
                if isinstance(image_part, ImagePart):
                    embedded_image = Image.open(BytesIO(image_part._blob))
                    image_text = recognize_image(embedded_image)
                    if image_text:
                        ocr_lines.append(image_text)
        return "\n".join(ocr_lines)

    def lazy_load(self) -> Iterator[Document]:
        """按 LangChain 加载器协议生成文档。

        Yields:
            ``page_content`` 为提取文本、``metadata.source`` 为文件路径的
            ``Document`` 对象。
        """
        extracted_text = self.doc2text(self.filepath)
        yield Document(
            page_content=extracted_text,
            metadata={"source": self.filepath},
        )

    def doc2text(self, filepath: str) -> str:
        """按文档顺序提取段落、表格和图片文本。

        Args:
            filepath: 待解析的本地 DOCX 文件路径。
        Returns:
            按原文档块顺序拼接的文本。
        Raises:
            ValueError: 遇到不支持的 Word XML 块父类型时抛出。
            RuntimeError: 豆包视觉 OCR 调用失败时抛出。
            Exception: 文档读取失败时透传对应异常。
        """
        #   1. 打开文档并准备文本缓冲区
        document = load_docx(filepath)
        extracted_text = ""

        def iter_block_items(parent: DocxDocument | _Cell):
            """按 XML 顺序遍历文档或单元格中的段落与表格。"""
            if isinstance(parent, DocxDocument):
                parent_element = parent.element.body
            elif isinstance(parent, _Cell):
                parent_element = parent._tc
            else:
                raise ValueError("Word 文档块父类型不受支持")

            for child in parent_element.iterchildren():
                if isinstance(child, CT_P):
                    yield Paragraph(child, parent)
                elif isinstance(child, CT_Tbl):
                    yield Table(child, parent)

        #   2. 按块提取段落、图片和表格文本
        progress_bar = tqdm(total=len(document.paragraphs) + len(document.tables))

        for block_index, block in enumerate(iter_block_items(document)):
            progress_bar.set_description(f"Word 文档块索引: {block_index}")
            progress_bar.refresh()

            if isinstance(block, Paragraph):
                extracted_text += block.text.strip() + "\n"
                extracted_text += self._ocr_element_images(document, block._element)
            elif isinstance(block, Table):
                for row in block.rows:
                    for cell in row.cells:
                        for paragraph in cell.paragraphs:
                            extracted_text += paragraph.text.strip() + "\n"
                        # 单元格内嵌图片同样走 OCR（此前仅段落分支处理）
                        extracted_text += self._ocr_element_images(document, cell._tc)

            progress_bar.update(1)
        progress_bar.close()
        return extracted_text


# ===========二、模块调试入口==========
if __name__ == "__main__":
    docx_loader = OCRDOCLoader(filepath="../samples/ocr_02.docx")
    documents = docx_loader.load()
    print(documents)
