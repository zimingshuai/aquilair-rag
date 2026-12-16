"""SHA-1 哈希工具集合（文档库多处哈希实现的单一来源）。

主要 Input：二进制内容、本地文件路径与待哈希文本。
主要 Output：SHA-1 十六进制摘要字符串。

文档库的 MinIO 内容哈希、同步变更检测（文件内容指纹）与分块文本哈希
共用同一套 SHA-1 实现：本模块是唯一实现处，各调用方一律委托到这里，
避免多处手写 ``hashlib.sha1`` 造成摘要口径漂移。
"""

import hashlib


# ===========一、SHA-1 哈希函数==========
def sha1_hex(data: bytes) -> str:
    """计算二进制内容的 SHA-1 十六进制摘要。

    Args:
        data: 待计算的二进制内容。
    Returns:
        40 位十六进制摘要字符串。
    """
    return hashlib.sha1(data).hexdigest()


def sha1_file(local_path: str, block_size: int = 1024 * 1024) -> str:
    """分块流式读取本地文件并计算 SHA-1 十六进制摘要。

    Args:
        local_path: 本地文件路径。
        block_size: 每次读取的字节数（默认 1 MiB，避免大文件占满内存）。
    Returns:
        文件内容的 40 位十六进制摘要字符串。
    Raises:
        OSError: 文件不存在或不可读时透传操作系统异常。
    """
    digest = hashlib.sha1()
    with open(local_path, "rb") as source_file:
        for block in iter(lambda: source_file.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def chunk_text_hash(text: str) -> str:
    """计算分块文本的 SHA-1 十六进制摘要（UTF-8 编码口径）。

    Args:
        text: 待哈希文本。
    Returns:
        UTF-8 编码后的 40 位十六进制摘要字符串。
    """
    return sha1_hex(text.encode("utf-8"))


# ===========二、模块调试入口==========
if __name__ == "__main__":
    # sample_text：用于人工核对摘要值的示例文本。
    sample_text = "冷链运输温度要求"
    print("sha1_hex(b'abc') =", sha1_hex(b"abc"))
    print("sha1_hex(b'') =", sha1_hex(b""))
    print("chunk_text_hash =", chunk_text_hash(sample_text))
