"""使用 ModelScope 中文文档分割模型执行语义切分。

主要 Input：待切分文本和 PDF 文本清洗开关。
主要 Output：按模型预测的段落边界生成的文本列表。
"""

import os
import re
import threading
from typing import List

from langchain_text_splitters import CharacterTextSplitter


# ===========一、模型 pipeline 单例==========
# MODEL_DIR：语义切分模型目录（位于 rag-servers 根下；本文件在
# sources/documents/edu_text_spliter/ 下，向上三级到达 rag-servers 根）。
MODEL_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "nlp_bert_document-segmentation_chinese-base",
    )
)
# _PIPELINE_LOCK：保护懒加载的线程锁（同步服务轮询可能与 API 并发触发切分）。
_PIPELINE_LOCK = threading.Lock()
# _PIPELINE_CACHE：进程内只加载一次的 document-segmentation pipeline。
_PIPELINE_CACHE = {}


def get_segmentation_pipeline():
    """懒加载并缓存达摩院文档分割 pipeline。

    Returns:
        ModelScope ``document-segmentation`` pipeline；模型加载失败时返回
        ``None``，由调用方决定回退策略。
    """
    if "pipeline" in _PIPELINE_CACHE:
        return _PIPELINE_CACHE["pipeline"]
    with _PIPELINE_LOCK:
        if "pipeline" in _PIPELINE_CACHE:
            return _PIPELINE_CACHE["pipeline"]
        # model_path：随项目分发的本地模型目录（rag-servers 根下）。
        model_path = MODEL_DIR
        if not os.path.isdir(model_path):
            raise FileNotFoundError(
                f"语义切分模型目录不存在: {model_path}，"
                f"请从参考项目拷贝或通过 ModelScope 下载"
            )
        # 局部导入：避免无语义切分需求的进程也被迫安装 modelscope/torch。
        from modelscope.pipelines import pipeline

        _PIPELINE_CACHE["pipeline"] = pipeline(
            task="document-segmentation",
            model=model_path,
            device="cpu",
        )
        return _PIPELINE_CACHE["pipeline"]


# ===========二、语义切分器==========
class AliTextSplitter(CharacterTextSplitter):
    """通过达摩院中文文档分割模型执行语义切分。

    Input:
        pdf: 是否先清理 PDF OCR 文本中的多余空白。
        kwargs: 传递给 LangChain ``CharacterTextSplitter`` 的参数。
    Return:
        通过 ``split_text`` 返回语义段落列表。
    """

    def __init__(self, pdf: bool = False, **kwargs) -> None:
        """初始化语义切分器。

        Args:
            pdf: 是否启用 PDF OCR 文本清洗。
            kwargs: LangChain 字符切分器参数。

        Returns:
            None。
        """
        super().__init__(**kwargs)
        # pdf：是否对 OCR 文本执行空白清理。
        self.pdf = pdf

    def split_text(self, text: str) -> List[str]:
        """按模型预测的段落边界切分文本。

        Args:
            text: 待切分的完整文本。
        Returns:
            过滤空段落后的语义文本列表。
        Raises:
            Exception: 模型推理失败时透传 ModelScope 异常。
        """
        #   1. 清理 PDF OCR 产生的多余空白
        if self.pdf:
            text = re.sub(r"\n{3,}", r"\n", text)
            text = re.sub(r"\s", " ", text)
            text = re.sub(r"\n\n", "", text)

        #   2. 使用进程内单例模型执行 CPU 推理
        segmentation_pipeline = get_segmentation_pipeline()
        model_result = segmentation_pipeline(documents=text)

        # model_result.text：模型使用换行加制表符分隔段落。
        return [segment for segment in model_result["text"].split("\n\t") if segment]


# ===========三、模块调试入口==========
if __name__ == "__main__":
    model_splitter = AliTextSplitter()
    segments = model_splitter.split_text(
        text="供应链管理需要协调采购、库存、物流与交付。"
        "采购环节需评估供应商的交付能力与质量稳定性。"
        "库存策略则要在持有成本与缺货风险之间取得平衡。"
    )
    for segment in segments:
        print(segment)
        print("*" * 80)
