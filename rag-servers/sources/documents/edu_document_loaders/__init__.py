"""提供 PDF、Word、PPT 和图片的 OCR 文档加载器。

主要 Input：本地文档或图片路径。
主要 Output：包含提取文本和来源元数据的 LangChain ``Document`` 对象。
"""

from sources.documents.edu_document_loaders.edu_docloader import OCRDOCLoader
from sources.documents.edu_document_loaders.edu_imgloader import OCRIMGLoader
from sources.documents.edu_document_loaders.edu_pdfloader import OCRPDFLoader
from sources.documents.edu_document_loaders.edu_pptloader import OCRPPTLoader

__all__ = ["OCRDOCLoader", "OCRIMGLoader", "OCRPDFLoader", "OCRPPTLoader"]
