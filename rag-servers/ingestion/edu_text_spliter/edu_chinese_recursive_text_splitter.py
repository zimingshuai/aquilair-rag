"""按中英文标点递归切分长文本。

主要 Input：待切分文本、分隔符列表和 LangChain 分块参数。
主要 Output：清理多余换行后的文本分块列表。
"""

import re
from typing import Any, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter


# ===========一、正则切分==========
def _split_text_with_regex_from_end(
    text: str, separator: str, keep_separator: bool
) -> List[str]:
    """按正则分隔符切分文本，并可将分隔符保留在前一段末尾。

    Args:
        text: 待切分文本。
        separator: 正则分隔符；为空时按字符拆分。
        keep_separator: 是否保留匹配到的分隔符。
    Returns:
        已过滤空字符串的切分结果。
    """
    if separator:
        if keep_separator:
            raw_parts = re.split(f"({separator})", text)
            splits = [
                "".join(part_pair)
                for part_pair in zip(raw_parts[0::2], raw_parts[1::2])
            ]
            if len(raw_parts) % 2 == 1:
                splits += raw_parts[-1:]
        else:
            splits = re.split(separator, text)
    else:
        splits = list(text)
    return [s for s in splits if s != ""]


# ===========二、中文递归切分器==========
class ChineseRecursiveTextSplitter(RecursiveCharacterTextSplitter):
    """按段落、换行和中英文标点递归切分文本。

    Input:
        separators: 从粗到细的可选分隔符列表。
        keep_separator: 是否保留分隔符。
        is_separator_regex: 分隔符是否为正则表达式。
        kwargs: LangChain 递归字符切分器参数。
    Return:
        通过 ``split_text`` 返回满足分块长度约束的文本列表。
    """

    def __init__(
        self,
        separators: Optional[List[str]] = None,
        keep_separator: bool = True,
        is_separator_regex: bool = True,
        **kwargs: Any,
    ) -> None:
        """初始化中文递归切分器。

        Args:
            separators: 从粗到细的可选分隔符列表。
            keep_separator: 是否将分隔符保留在切分结果中。
            is_separator_regex: 分隔符是否按正则表达式解释。
            kwargs: LangChain 递归字符切分器参数。
        Returns:
            None。
        """
        super().__init__(keep_separator=keep_separator, **kwargs)
        # _separators：依次按段落、行、句号、分号和逗号切分；
        # 末级追加空字符串兜底：OCR 文本可能完全无标点无换行，
        # 此时按单字符拆分再合并，保证任何输入都能切成 chunk_size 内的块。
        self._separators = (
            separators
            if separators is not None
            else [
                "\n\n",
                "\n",
                "。|！|？",
                r"\.\s|\!\s|\?\s",
                r"；|;\s",
                r"，|,\s",
                "",
            ]
        )
        # _is_separator_regex：是否将分隔符按正则表达式处理。
        self._is_separator_regex = is_separator_regex

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """按当前分隔符层级递归切分文本。

        Args:
            text: 当前待切分文本。
            separators: 当前可用的分隔符列表。
        Returns:
            合并短片段并递归拆分长片段后的文本列表。
        """
        final_chunks = []
        #   1. 选择当前文本中首个可用分隔符
        separator = separators[-1]
        new_separators = []
        for separator_index, candidate in enumerate(separators):
            search_pattern = (
                candidate if self._is_separator_regex else re.escape(candidate)
            )
            if candidate == "":
                separator = candidate
                break
            if re.search(search_pattern, text):
                separator = candidate
                new_separators = separators[separator_index + 1 :]
                break

        split_pattern = separator if self._is_separator_regex else re.escape(separator)
        splits = _split_text_with_regex_from_end(
            text,
            split_pattern,
            self._keep_separator,
        )

        #   2. 合并短片段，使用下一层分隔符递归拆分长片段
        short_splits = []
        merge_separator = "" if self._keep_separator else separator
        for split in splits:
            if self._length_function(split) < self._chunk_size:
                short_splits.append(split)
            else:
                if short_splits:
                    merged_text = self._merge_splits(
                        short_splits,
                        merge_separator,
                    )
                    final_chunks.extend(merged_text)
                    short_splits = []
                if not new_separators:
                    final_chunks.append(split)
                else:
                    nested_chunks = self._split_text(split, new_separators)
                    final_chunks.extend(nested_chunks)
        if short_splits:
            merged_text = self._merge_splits(short_splits, merge_separator)
            final_chunks.extend(merged_text)

        return [
            re.sub(r"\n{2,}", "\n", chunk.strip())
            for chunk in final_chunks
            if chunk.strip()
        ]


# ===========三、模块调试入口==========
if __name__ == "__main__":
    text_splitter = ChineseRecursiveTextSplitter(
        keep_separator=True,
        is_separator_regex=True,
        chunk_size=150,
        chunk_overlap=10,
    )
    # sample_texts：用于人工观察中文长文本切分效果的示例列表。
    sample_texts = [
        """中国对外贸易形势报告（75页）。前 10 个月，一般贸易进出口 19.5 万亿元，增长 25.1%， 比整体进出口增速高出 2.9 个百分点，占进出口总额的 61.7%，较去年同期提升 1.6 个百分点。其中，一般贸易出口 10.6 万亿元，增长 25.3%，占出口总额的 60.9%，提升 1.5 个百分点；进口8.9万亿元，增长24.9%，占进口总额的62.7%， 提升 1.8 个百分点。加工贸易进出口 6.8 万亿元，增长 11.8%， 占进出口总额的 21.5%，减少 2.0 个百分点。其中，出口增 长 10.4%，占出口总额的 24.3%，减少 2.6 个百分点；进口增 长 14.2%，占进口总额的 18.0%，减少 1.2 个百分点。此外， 以保税物流方式进出口 3.96 万亿元，增长 27.9%。其中，出 口 1.47 万亿元，增长 38.9%；进口 2.49 万亿元，增长 22.2%。前三季度，中国服务贸易继续保持快速增长态势。服务 进出口总额 37834.3 亿元，增长 11.6%；其中服务出口 17820.9 亿元，增长 27.3%；进口 20013.4 亿元，增长 0.5%，进口增 速实现了疫情以来的首次转正。服务出口增幅大于进口 26.8 个百分点，带动服务贸易逆差下降 62.9%至 2192.5 亿元。服 务贸易结构持续优化，知识密集型服务进出口 16917.7 亿元， 增长 13.3%，占服务进出口总额的比重达到 44.7%，提升 0.7 个百分点。 二、中国对外贸易发展环境分析和展望 全球疫情起伏反复，经济复苏分化加剧，大宗商品价格 上涨、能源紧缺、运力紧张及发达经济体政策调整外溢等风 险交织叠加。同时也要看到，我国经济长期向好的趋势没有 改变，外贸企业韧性和活力不断增强，新业态新模式加快发 展，创新转型步伐提速。产业链供应链面临挑战。美欧等加快出台制造业回迁计 划，加速产业链供应链本土布局，跨国公司调整产业链供应 链，全球双链面临新一轮重构，区域化、近岸化、本土化、 短链化趋势凸显。疫苗供应不足，制造业“缺芯”、物流受限、 运价高企，全球产业链供应链面临压力。 全球通胀持续高位运行。能源价格上涨加大主要经济体 的通胀压力，增加全球经济复苏的不确定性。世界银行今年 10 月发布《大宗商品市场展望》指出，能源价格在 2021 年 大涨逾 80%，并且仍将在 2022 年小幅上涨。IMF 指出，全 球通胀上行风险加剧，通胀前景存在巨大不确定性。""",
    ]
    for text_index, text in enumerate(sample_texts):
        print(text_index)
        chunks = text_splitter.split_text(text)
        for chunk in chunks:
            print(chunk)
            print("*" * 80)
