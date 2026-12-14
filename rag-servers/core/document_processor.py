"""将本地文档【解析】并【切分】为可写入向量库的父子分块。

主要 Input：文件路径、知识库标识、文档标识和来源元数据。
主要 Output：与 Milvus 集合字段对应的分块字典列表，及 LlamaIndex 节点。

入库编排遵循设计文档 §2.1/§2.2：LangChain 加载器负责解析与 OCR，
LlamaIndex 节点模型负责父子切分编排——Document 承载全文，
父/子 TextNode 通过 PARENT/CHILD 关系互联并携带统一元数据；
向量仍只由 pymilvus 写入 Milvus，LlamaIndex 不接触混合检索 collection
（单一事实源原则），后续结构化索引（§12）可直接消费节点。
"""

import os
import time
import unicodedata

from langchain_core.document_loaders import BaseLoader
from llama_index.core.schema import (
    Document,
    NodeRelationship,
    RelatedNodeInfo,
    TextNode,
)

from base.config import Config
from base.create_logger import logger
from core.pdf_flag import is_pdf_extension
from edu_document_loaders.edu_docloader import OCRDOCLoader
from edu_document_loaders.edu_htmlloader import HTMLLoader
from edu_document_loaders.edu_imgloader import OCRIMGLoader
from edu_document_loaders.edu_mdloader import MarkdownFileLoader
from edu_document_loaders.edu_pdfloader import OCRPDFLoader
from edu_document_loaders.edu_pptloader import OCRPPTLoader
from edu_document_loaders.edu_txtloader import TextFileLoader
from edu_document_loaders.edu_xlsxloader import XLSXLoader
from edu_text_spliter.edu_chinese_recursive_text_splitter import (
    ChineseRecursiveTextSplitter,
)
from edu_text_spliter.edu_markdown_structure_splitter import (
    MarkdownStructureSplitter,
)

# STRUCTURAL_EXTENSIONS：按标题层级做结构切分的扩展名。
STRUCTURAL_EXTENSIONS = (".md", ".markdown")


# ===========一、处理器配置==========
class DocumentProcessor:
    """将源文件转换为带溯源信息的父子分块。

    Input:
        配置中的父块大小、子块大小及对应重叠长度。
    Return:
        提供文档加载、父子节点编排和分块 Schema 组装能力。
    """

    def __init__(self) -> None:
        """读取分块配置并初始化处理器。

        Returns:
            None。
        """
        config = Config()
        # 分块参数：父块和子块的长度与对应重叠长度。
        self.parent_chunk_size = config.PARENT_CHUNK_SIZE
        self.child_chunk_size = config.CHILD_CHUNK_SIZE
        self.parent_overlap = config.PARENT_OVERLAP
        self.child_overlap = config.CHILD_OVERLAP
        # 父块切分策略："semantic"（语义切分+递归兜底）或 "recursive"（纯递归）。
        self.parent_split_strategy = config.PARENT_SPLIT_STRATEGY
        self.logger = logger

    # ===========二、内部私有（加载 / 归一化 / 切分 / 节点构建）==========
    def _get_loader(self, file_path: str) -> BaseLoader:
        """根据文件扩展名选择 OCR 加载器。

        Args:
            file_path: 待解析的本地文件路径。
        Returns:
            与文件类型对应的 LangChain 加载器。
        Raises:
            ValueError: 文件类型不在支持范围内时抛出。
        """
        # extension：标准化为小写的文件扩展名。
        extension = os.path.splitext(file_path)[1].lower()
        if extension == ".pdf":
            return OCRPDFLoader(file_path)
        if extension in (".doc", ".ppt"):
            # 旧版二进制 Office 格式无法被 python-docx / python-pptx 解析，
            # 显式拒绝并给出可执行的修复建议，避免模糊的下游解析异常。
            raise ValueError(
                f"暂不支持旧版二进制格式 {extension}，"
                f"请另存为 .docx/.pptx 后重新上传"
            )
        if extension == ".docx":
            return OCRDOCLoader(file_path)
        if extension == ".pptx":
            return OCRPPTLoader(file_path)
        if extension in (".jpg", ".jpeg", ".png"):
            return OCRIMGLoader(file_path)
        if extension in (".md", ".markdown"):
            return MarkdownFileLoader(file_path)
        if extension == ".txt":
            return TextFileLoader(file_path)
        if extension == ".xlsx":
            return XLSXLoader(file_path)
        if extension in (".html", ".htm"):
            return HTMLLoader(file_path)
        raise ValueError(f"不支持的文件类型: {extension}")

    @staticmethod
    def _normalize_text(text: str) -> str:
        """对提取文本做全角→半角等兼容字符归一化。

        设计文档 §12.1：PDF 提取的数字常为全角（``１/２/３``、``５．１``），
        不归一化会导致条款号/术语号无法精确匹配。
        NFKC 归一化只转换全角字母数字与兼容标点，汉字不受影响。

        Args:
            text: 加载器产出的原始文本。
        Returns:
            归一化后的文本。
        """
        return unicodedata.normalize("NFKC", text)

    def _split_parent_recursive(self, text: str) -> list[str]:
        """按父块参数用递归切分器切分文本。

        Args:
            text: 文档完整文本。
        Returns:
            父块文本列表。
        """
        splitter = ChineseRecursiveTextSplitter(
            keep_separator=True,
            is_separator_regex=True,
            chunk_size=self.parent_chunk_size,
            chunk_overlap=self.parent_overlap,
        )
        return splitter.split_text(text)

    def _split_parent(self, file_path: str, text: str) -> list[str]:
        """按配置策略切分父块。

        语义策略（默认）下的路由顺序：
        1. 结构化 Markdown：先按标题层级切段（边界最可靠），超长段递归
           兜底；全文无标题时回退语义模型路径；
        2. 其余类型走达摩院语义模型切段 + 贪心合并 + 超长段递归兜底；
        3. 模型不可用/推理失败/空结果一律回退纯递归，链路不中断。

        Args:
            file_path: 待解析的本地文件路径（用于判断文件类型）。
            text: 文档完整文本。
        Returns:
            父块文本列表。
        """
        if self.parent_split_strategy != "semantic":
            return self._split_parent_recursive(text)

        #   0. 结构化 Markdown：按标题层级切分的边界质量优于语义模型
        extension = os.path.splitext(file_path)[1].lower()
        if extension in STRUCTURAL_EXTENSIONS:
            structure_segments = MarkdownStructureSplitter().split_text(text)
            if structure_segments:
                parent_blocks = self._segments_to_parent_blocks(structure_segments)
                self.logger.info(
                    "====Markdown 结构切分完成==: %s 个标题段，展开为 %s 个父块",
                    len(structure_segments),
                    len(parent_blocks),
                )
                return parent_blocks
            self.logger.info("====Markdown 无标题结构，回退语义切分==")

        try:
            # 延迟导入：纯递归场景无需安装 modelscope/torch。
            from edu_text_spliter.edu_model_text_spliter import AliTextSplitter
        except Exception as exc:
            self.logger.warning("====语义切分器不可用，回退递归切分==: %s", exc)
            return self._split_parent_recursive(text)

        # PDF OCR 文本先做空白清理，避免换行噪声干扰模型边界预测。
        semantic_splitter = AliTextSplitter(
            pdf=is_pdf_extension(file_path),
            chunk_size=self.parent_chunk_size,
            chunk_overlap=0,
        )
        try:
            semantic_segments = semantic_splitter.split_text(text)
        except Exception as exc:
            self.logger.warning("====语义切分推理失败，回退递归切分==: %s", exc)
            return self._split_parent_recursive(text)

        if not semantic_segments:
            self.logger.warning("====语义切分返回空结果，回退递归切分==")
            return self._split_parent_recursive(text)

        parent_blocks = self._segments_to_parent_blocks(semantic_segments)
        self.logger.info(
            "====语义切分完成==: %s 个语义段，展开为 %s 个父块",
            len(semantic_segments),
            len(parent_blocks),
        )
        return parent_blocks

    def _segments_to_parent_blocks(self, segments: list[str]) -> list[str]:
        """把有序文本段合并、兜底为符合尺寸约束的父块列表。

        相邻段贪心合并：段边界保持不变，父块尺寸靠近
        ``parent_chunk_size``，避免段粒度过细导致上下文不足；
        合并后仍超长的段（大表格/长代码块等单体大段）再用递归
        切分器二次切分。

        Args:
            segments: 按原文顺序排列的文本段（语义段或结构段）。
        Returns:
            父块文本列表。
        """
        merged_segments: list[str] = []
        for segment in segments:
            if (
                merged_segments
                and len(merged_segments[-1]) + len(segment) <= self.parent_chunk_size
            ):
                merged_segments[-1] += "\n" + segment
            else:
                merged_segments.append(segment)

        parent_blocks: list[str] = []
        for segment in merged_segments:
            if len(segment) <= self.parent_chunk_size:
                parent_blocks.append(segment)
            else:
                parent_blocks.extend(self._split_parent_recursive(segment))
        return parent_blocks

    def _split_child(self, text: str) -> list[str]:
        """在单个父块内生成子块。

        Args:
            text: 单个父块文本。
        Returns:
            子块文本列表。
        """
        splitter = ChineseRecursiveTextSplitter(
            keep_separator=True,
            is_separator_regex=True,
            chunk_size=self.child_chunk_size,
            chunk_overlap=self.child_overlap,
        )
        return splitter.split_text(text)

    @staticmethod
    def _build_parent_node(
        parent_id: str,
        parent_content: str,
        base_metadata: dict,
    ) -> TextNode:
        """构建单个父块节点。

        Args:
            parent_id: 父块唯一标识。
            parent_content: 父块全文。
            base_metadata: 知识库/文档级溯源元数据。
        Returns:
            携带业务元数据的父块 ``TextNode``。
        """
        return TextNode(
            id_=parent_id,
            text=parent_content,
            metadata=dict(base_metadata),
        )

    @staticmethod
    def _build_child_node(
        child_id: str,
        parent_id: str,
        parent_content: str,
        child_text: str,
        base_metadata: dict,
    ) -> TextNode:
        """构建单个子块节点并与父块建立 PARENT 关系。

        Args:
            child_id: 子块唯一标识。
            parent_id: 所属父块标识。
            parent_content: 所属父块全文（随子块携带，供检索后返回上下文）。
            child_text: 子块文本（用于 Embedding）。
            base_metadata: 知识库/文档级溯源元数据。
        Returns:
            带 PARENT 关系和 ``parent_content`` 元数据的子块 ``TextNode``。
        """
        child_node = TextNode(
            id_=child_id,
            text=child_text,
            metadata={**base_metadata, "parent_content": parent_content},
        )
        child_node.relationships[NodeRelationship.PARENT] = RelatedNodeInfo(
            node_id=parent_id
        )
        return child_node

    @staticmethod
    def _child_to_chunk(child_node: TextNode) -> dict:
        """把子块节点序列化为 Milvus 行字典。

        Args:
            child_node: 带 PARENT 关系和溯源元数据的子块节点。
        Returns:
            与既有 Milvus 集合字段对应的分块字典：
            ``id`` 为子块标识，``parent_id`` 为父块标识，
            ``parent_content`` 为父块全文，``text`` 为子块文本，
            其余为知识库/文档溯源字段，``timestamp`` 为生成时间戳。
        """
        metadata = child_node.metadata
        parent_ref = child_node.relationships.get(NodeRelationship.PARENT)
        return {
            "id": child_node.node_id,
            "parent_id": getattr(parent_ref, "node_id", ""),
            "parent_content": metadata.get("parent_content", ""),
            "text": child_node.get_content(),
            "knowledge_id": metadata.get("knowledge_id", ""),
            "doc_id": metadata.get("doc_id", ""),
            "object_key": metadata.get("object_key", ""),
            "source": metadata.get("source", ""),
            "title": metadata.get("title", ""),
            "timestamp": metadata.get("timestamp"),
        }

    # ===========三、对外能力==========
    def load_text(self, file_path: str) -> str:
        """加载文档并拼接全部文本。

        Args:
            file_path: 待解析的本地文件路径。
        Returns:
            按加载器产出顺序拼接的纯文本。
        Raises:
            ValueError: 文件类型不受支持时抛出。
        """
        loader = self._get_loader(file_path)
        documents = list(loader.lazy_load())
        return "\n".join(document.page_content for document in documents)

    def load_document(self, file_path: str, metadata: dict) -> Document:
        """加载文件并包装为携带统一元数据的 LlamaIndex Document。

        Args:
            file_path: 待解析的本地文件路径。
            metadata: 附加到文档的溯源元数据字典。
        Returns:
            LlamaIndex ``Document`` 节点。
        Raises:
            ValueError: 文件类型不受支持时抛出。
        """
        return Document(text=self.load_text(file_path), metadata=dict(metadata))

    def process_nodes(
        self,
        file_path: str,
        knowledge_id: str,
        doc_id: str,
        object_key: str,
        title: str,
        source: str = "",
    ) -> tuple[list[TextNode], list[TextNode]]:
        """加载文档并产出父子 TextNode。

        Args:
            file_path: 待解析的本地文件路径。
            knowledge_id: 分块所属知识库标识。
            doc_id: 稳定文档标识。
            object_key: MinIO 对象键。
            title: 文档标题。
            source: 业务来源标识。
        Returns:
            ``(parents, children)`` 二元组：父块与子块节点列表；
            子块通过 PARENT 关系指向父块，父块通过 CHILD 关系回指子块，
            双方共享同一套溯源元数据。提取文本先经全角→半角归一化
            （设计文档 §12.1）。文档无文本内容时返回两个空列表。
        Raises:
            ValueError: 文件类型不受支持时抛出。
        """
        self.logger.info(
            "====开始加载文档==: %s（父块策略: %s）",
            file_path,
            self.parent_split_strategy,
        )

        #   1. 加载全文并做全角→半角归一化（无有效文本时提前返回）
        document = self.load_document(
            file_path,
            {
                "knowledge_id": knowledge_id,
                "doc_id": doc_id,
                "object_key": object_key,
                "title": title,
                "source": source or knowledge_id,
            },
        )
        full_text = self._normalize_text(document.get_content())
        if not full_text.strip():
            self.logger.warning("====文档无文本内容==: %s", file_path)
            return [], []

        #   2. 按配置策略切分父块，并在每个父块内生成子块文本
        parent_blocks = self._split_parent(file_path, full_text)
        parents: list[TextNode] = []
        children: list[TextNode] = []

        #   3. 组装父子 TextNode 并建立双向关系
        # generated_at：本批节点统一使用的 Unix 秒级时间戳。
        generated_at = int(time.time())
        # base_metadata：全部节点共享的知识库/文档级溯源元数据。
        base_metadata = {
            **document.metadata,
            "timestamp": generated_at,
        }

        for parent_index, parent_content in enumerate(parent_blocks):
            # parent_id：按父块顺序编号生成的稳定标识。
            parent_id = f"doc_{doc_id}_parent_{parent_index}"
            parent_node = self._build_parent_node(
                parent_id, parent_content, base_metadata
            )

            child_texts = self._split_child(parent_content) or [parent_content]
            for child_index, child_text in enumerate(child_texts):
                child_id = f"{parent_id}_child_{child_index}"
                children.append(
                    self._build_child_node(
                        child_id,
                        parent_id,
                        parent_content,
                        child_text,
                        base_metadata,
                    )
                )

            # 父块回指全部子块，形成双向可遍历的父子关系。
            # 注意：llama-index 用单数 CHILD 承载反向关系列表。
            parent_node.relationships[NodeRelationship.CHILD] = [
                RelatedNodeInfo(node_id=f"{parent_id}_child_{child_index}")
                for child_index in range(len(child_texts))
            ]
            parents.append(parent_node)

        self.logger.info(
            "====文档切片完成==: %s 个子块，%s 个父块",
            len(children),
            len(parent_blocks),
        )
        return parents, children

    def process(
        self,
        file_path: str,
        knowledge_id: str,
        doc_id: str,
        object_key: str,
        title: str,
        source: str = "",
    ) -> list[dict]:
        """加载文档并生成向量入库所需的分块结构。

        兼容契约方法：内部走 ``process_nodes`` 的 LlamaIndex 节点编排，
        输出仍为既有同步链路（sync_service / vector_schema）消费的
        分块字典列表。

        Args:
            file_path: 待解析的本地文件路径。
            knowledge_id: 分块所属知识库标识。
            doc_id: 稳定文档标识。
            object_key: MinIO 对象键。
            title: 文档标题。
            source: 业务来源标识。
        Returns:
            分块字典列表；文档无文本内容时为空列表。
        Raises:
            ValueError: 文件类型不受支持时抛出。
        """
        _, children = self.process_nodes(
            file_path,
            knowledge_id,
            doc_id,
            object_key,
            title,
            source=source,
        )
        return [self._child_to_chunk(child_node) for child_node in children]


# ===========四、模块导出==========
# 包级单例
document_processor = DocumentProcessor()
