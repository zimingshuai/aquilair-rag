"""文档上传落盘辅助：有界流式复制到临时文件。

主要 Input：上传文件对象、扩展名与最大允许字节数。
主要 Output：已落盘的临时文件路径；超限时抛 ``UploadTooLargeError`` 且
不留下临时文件。
"""

import os
import tempfile
from typing import BinaryIO


# CHUNK_SIZE：单次读取块大小（1 MiB），避免大文件一次性读入内存。
CHUNK_SIZE = 1024 * 1024


class UploadTooLargeError(Exception):
    """上传内容超过配置上限；异常消息可直接作为 413 响应消息。"""


def save_upload_to_temp(source: BinaryIO, suffix: str, max_bytes: int) -> str:
    """把上传内容流式复制到临时文件，超过上限立即中止并清理。

    Args:
        source: 上传文件对象（支持 seek/read）。
        suffix: 临时文件扩展名（保留原扩展名供加载器识别）。
        max_bytes: 允许的最大字节数（正数）。
    Returns:
        临时文件路径。
    Raises:
        UploadTooLargeError: 累计字节数超过 ``max_bytes`` 时抛出。
        OSError: 临时文件创建或写入失败时抛出。
    """
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    path = tmp.name
    total = 0
    try:
        source.seek(0)
        while True:
            chunk = source.read(CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise UploadTooLargeError(
                    f"文件超过上传上限（{max_bytes // CHUNK_SIZE} MB）"
                )
            tmp.write(chunk)
    except BaseException:
        tmp.close()
        try:
            os.remove(path)
        except OSError:
            pass
        raise
    tmp.close()
    return path
