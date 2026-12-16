"""提取 Excel 工作簿的单元格文本并包装为 LangChain 文档。

主要 Input：本地 .xlsx 文件路径。
主要 Output：包含逐行拼接文本和来源路径的 LangChain ``Document``。
"""

from typing import Iterator

from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from openpyxl import load_workbook


# ===========一、Excel 加载器==========
class XLSXLoader(BaseLoader):
    """从 Excel 工作簿按表序逐行提取单元格文本。

    Input:
        filepath: 待解析的本地 .xlsx 文件路径。
    Return:
        通过 ``lazy_load`` 产出一个包含全部工作表文本的 ``Document``。
    """

    def __init__(self, filepath: str) -> None:
        """初始化 Excel 加载器。

        Args:
            filepath: 待解析的本地 .xlsx 文件路径。
        Returns:
            None。
        """
        # filepath：当前加载器处理的工作簿路径。
        self.filepath = filepath

    def lazy_load(self) -> Iterator[Document]:
        """按 LangChain 加载器协议生成文档。

        Yields:
            ``page_content`` 为逐行拼接的工作表文本、
            ``metadata.source`` 为文件路径的 ``Document`` 对象。
        Raises:
            Exception: 工作簿打开或读取失败时透传对应异常。
        """
        yield Document(
            page_content=self.xlsx2text(),
            metadata={"source": self.filepath},
        )

    def xlsx2text(self) -> str:
        """按表序逐行提取全部工作表的单元格文本。

        Returns:
            每个非空单元格占一行、空单元格跳过、行与表之间以空行
            分隔的拼接文本。
        Raises:
            Exception: 工作簿打开或读取失败时透传对应异常。
        """
        # read_only：流式读取大工作簿，降低内存占用。
        workbook = load_workbook(self.filepath, read_only=True, data_only=True)
        try:
            text_lines = []
            for worksheet in workbook.worksheets:
                for row in worksheet.iter_rows(values_only=True):
                    # row_cells：当前行按列序的单元格值（None 表示空）。
                    row_cells = [
                        str(cell)
                        for cell in row
                        if cell is not None and str(cell).strip()
                    ]
                    if row_cells:
                        text_lines.append("\t".join(row_cells))
                # 表与表之间插入空行，给切分器提供段落边界。
                text_lines.append("")
            return "\n".join(text_lines)
        finally:
            workbook.close()


# ===========二、模块调试入口==========
if __name__ == "__main__":
    excel_loader = XLSXLoader(filepath="../samples/ocr_07.xlsx")
    documents = excel_loader.load()
    print(documents)
