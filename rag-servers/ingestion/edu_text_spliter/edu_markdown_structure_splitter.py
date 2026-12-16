"""按 Markdown 标题层级做结构化父块切分。

主要 Input：Markdown 原文。
主要 Output：以标题边界为主的文本段列表；无标题时返回空列表，
由调用方回退语义/递归路径。

设计要点：
- 仅识别 ATX 标题（``#{1,6}`` 开头）；Setext 下划线标题不支持；
- 围栏代码块（`` ``` ``）内的 ``#`` 注释不视为标题；
- 首个标题前的前言单独成段，标题行归属其所在段；
- 段内不再细分：超长段（大表格/长代码块）由调用方用递归切分器兜底；
- 相邻段贪心合并至 ``parent_chunk_size`` 由 document_processor 统一执行，
  本类只负责"把边界找准"。
"""

import re


# ===========一、标题识别==========
# HEADING_PATTERN：ATX 标题行（1-6 级，`#` 后必须有空格）。
HEADING_PATTERN = re.compile(r"^#{1,6}\s+")


# ===========二、结构切分器==========
class MarkdownStructureSplitter:
    """按标题边界把 Markdown 全文切成结构段。

    Input:
        Markdown 原文文本。
    Return:
        提供 ``split_text`` 方法返回结构段列表；
        全文无任何标题时返回空列表表示"无结构可用"。
    """

    def split_text(self, text: str) -> list[str]:
        """按标题边界切分 Markdown 文本。

        Args:
            text: Markdown 原文全文。
        Returns:
            结构段列表（顺序保持原文）；无任何标题时为空列表。
        """
        segments: list[str] = []
        current: list[str] = []
        in_fence = False
        heading_count = 0

        def flush() -> None:
            """把当前累积行收敛为一个结构段。"""
            segment = "\n".join(current).strip()
            if segment:
                segments.append(segment)
            current.clear()

        for line in text.split("\n"):
            #   1. 围栏代码块状态切换：块内 `#` 注释不是标题
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                current.append(line)
                continue
            if not in_fence and HEADING_PATTERN.match(line):
                flush()
                current.append(line)
                heading_count += 1
                continue
            current.append(line)

        flush()
        #   2. 全文没有标题：视为无结构，交回调用方走语义/递归
        if heading_count == 0:
            return []
        return segments


# ===========三、模块调试入口==========
if __name__ == "__main__":
    sample = (
        "# 总览\n正文一段。\n\n```python\n# 这不是标题\nprint(1)\n```\n"
        "# 章节\n内容。\n## 小节\n更多内容。\n"
    )
    for piece in MarkdownStructureSplitter().split_text(sample):
        print(repr(piece[:40]))
