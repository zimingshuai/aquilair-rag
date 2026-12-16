"""验证 SHA-1 哈希工具：二进制、文件流式与分块文本摘要的已知值一致性。

主要 Input：已知摘要的固定字节串、tmp_path 临时文件与样例文本。
主要 Output：``base.hashing`` 三个哈希函数与已知 SHA-1 常量一致、三处
委托入口输出与单一实现一致的验证结果。

覆盖口径：空输入与 RFC 3174 已知常量；文件流式分块读取与整体计算
等值；分块文本哈希与 UTF-8 字节摘要一致；MinIO 内容哈希、同步文件
指纹与分块文本哈希三处委托入口与 ``base.hashing`` 输出一致。
"""

import hashlib

from base.hashing import chunk_text_hash, sha1_file, sha1_hex
from sources.documents.sync_service import SyncService
from sources.documents.vector_schema import chunk_content_hash
from sources.documents.minio_client import MinioClient


# ===========一、已知常量校验==========
def test_sha1_hex_known_vectors() -> None:
    """验证空输入与 RFC 3174 样例字节串的摘要与已知 SHA-1 常量一致。

    Returns:
        None；断言失败说明哈希实现口径漂移。
    """
    assert sha1_hex(b"") == "da39a3ee5e6b4b0d3255bfef95601890afd80709"
    assert sha1_hex(b"abc") == "a9993e364706816aba3e25717850c26c9cd0d89d"


def test_sha1_file_matches_whole_digest(tmp_path) -> None:
    """验证流式分块读取的文件摘要与整体计算一致（含多块场景）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；断言失败说明分块流式读取破坏了摘要口径。
    """
    # payload：跨越多个读取块的字节串（传小 block_size 强制多块读取）。
    payload = b"abc" * 10000
    path = tmp_path / "payload.bin"
    path.write_bytes(payload)

    assert sha1_file(str(path)) == hashlib.sha1(payload).hexdigest()
    assert sha1_file(str(path), block_size=1024) == sha1_hex(payload)


def test_chunk_text_hash_matches_utf8_bytes() -> None:
    """验证分块文本哈希与 UTF-8 字节串的 SHA-1 摘要一致。

    Returns:
        None；断言失败说明文本编码口径漂移。
    """
    expected = hashlib.sha1("文本".encode("utf-8")).hexdigest()
    assert chunk_text_hash("文本") == expected
    assert chunk_text_hash("文本") == sha1_hex("文本".encode("utf-8"))


# ===========二、委托入口一致性==========
def test_delegating_entries_match_base_hashing(tmp_path) -> None:
    """验证三处委托入口（minio / sync / vector_schema）与 base.hashing 输出一致。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；断言失败说明委托链断掉或各入口口径不一致。
    """
    payload = b"payload-bytes"
    path = tmp_path / "payload.bin"
    path.write_bytes(payload)

    # MinioClient.sha1_hex / content_hash：二进制内容摘要入口。
    assert MinioClient.sha1_hex(payload) == sha1_hex(payload)
    assert MinioClient.content_hash(payload) == sha1_hex(payload)
    # SyncService._hash_file：同步文件指纹入口（流式读取）。
    assert SyncService._hash_file(str(path)) == sha1_file(str(path))
    # chunk_content_hash：分块文本摘要入口。
    assert chunk_content_hash("文本") == chunk_text_hash("文本")
