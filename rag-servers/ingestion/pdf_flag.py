"""文档类型判断辅助函数。

主要 Input：文件路径或扩展名。
主要 Output：是否 PDF 类型的布尔判断。
"""

import os


def is_pdf_extension(file_path: str) -> bool:
    """判断文件路径是否为 PDF 扩展名。

    Args:
        file_path: 待判断的本地文件路径。
    Returns:
        扩展名为 ``.pdf`` 时返回 ``True``。
    """
    return os.path.splitext(file_path)[1].lower() == ".pdf"
