"""提取 PDF 原生文本，并识别页面中满足尺寸阈值的图片文本。

主要 Input：本地 PDF 文件路径。
主要 Output：包含原生文本、OCR 文本和来源路径的 LangChain ``Document``。
"""

from typing import Iterator

import cv2
import fitz
import numpy as np
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from PIL import Image
from tqdm import tqdm

from base.create_logger import logger
from sources.documents.edu_document_loaders.edu_vlm_ocr import recognize_image

# ===========一、OCR 筛选配置==========
# PDF OCR 控制：只对宽高超过页面一定比例（图片宽/页面宽，图片高/页面高）的图片进行 OCR。
# PDF_OCR_THRESHOLD：图片相对页面的最小宽度和高度比例。
PDF_OCR_THRESHOLD = (0.1, 0.1)

# ===========二、DRM 毒化文本层检测==========
# 书生阅读器等 DRM 字体会把 PDF 文本层的 ToUnicode 映射改为无关码点，
# 导致 get_text() 产出乱码文本。已观察到两种变体：
#   变体一：拉丁字母映射为康熙部首区冷僻码点（"GB/T"提取成"犌犅／犜"）；
#   变体二：整篇散布到格拉哥里文、卡纳达文等生僻语种区，正常汉字极少。
# 渲染后的像素层不受影响，因此判毒后改走"渲染位图 -> OCR 像素"路径。
POISON_RADICAL_CODEPOINT_RANGE = (0x7283, 0x72B6)
# POISON_MIN_HITS：变体一部首字符出现次数阈值（正常文档通常为 0）。
POISON_MIN_HITS = 10
# POISON_MIN_LENGTH：有效占比检测要求的最小文本量（样本过短不判定）。
POISON_MIN_LENGTH = 500
# POISON_MAX_VALID_RATIO：常用汉字+ASCII+常用标点占比低于该值判定为变体二。
POISON_MAX_VALID_RATIO = 0.5
# RENDER_ZOOM：毒化页面渲染倍率（72dpi x 3 ≈ 216dpi，满足 OCR 识别精度）。
RENDER_ZOOM = 3.0

# COMMON_CJK_PUNCTS：中文常用标点与全角符号（用于有效占比统计）。
COMMON_CJK_PUNCTS = "，。、；：？！…—·～（）【】《》「」“”‘’〔〕［］"


def count_poisoned_chars(text: str) -> int:
    """统计文本中毒化部首区字符的出现次数。

    Args:
        text: 待检测的页面文本。
    Returns:
        落在可疑码点区间内的字符总数。
    """
    low, high = POISON_RADICAL_CODEPOINT_RANGE
    return sum(1 for char in text if low <= ord(char) <= high)


def valid_char_ratio(text: str) -> float:
    """计算常用汉字、ASCII 与常用标点占全部字符的比例。

    Args:
        text: 待检测的页面文本；空串视为完全有效。
    Returns:
        有效字符占比（0~1）。
    """
    if not text:
        return 1.0
    valid = 0
    for char in text:
        code = ord(char)
        if 0x4E00 <= code <= 0x9FFF:
            valid += 1
        elif char.isascii():
            valid += 1
        elif char in COMMON_CJK_PUNCTS or 0x3000 <= code <= 0x303F:
            valid += 1
    return valid / len(text)


def is_text_layer_poisoned(page_texts: list[str]) -> tuple[bool, str]:
    """依据双规则判定 PDF 文本层是否被 DRM 毒化。

    Args:
        page_texts: 按页提取的文本层内容列表。
    Returns:
        ``(是否毒化, 命中原因描述)`` 二元组。
    """
    joined = "".join(page_texts)
    radical_hits = count_poisoned_chars(joined)
    if radical_hits >= POISON_MIN_HITS:
        return True, f"部首区可疑字符 {radical_hits} 个"

    if len(joined) >= POISON_MIN_LENGTH:
        ratio = valid_char_ratio(joined)
        if ratio < POISON_MAX_VALID_RATIO:
            return True, f"有效字符占比 {ratio:.0%} 过低"

    return False, ""


# ===========三、PDF 加载器==========
class OCRPDFLoader(BaseLoader):
    """从 PDF 提取原生文本并对大图执行 OCR。

    Input:
        file_path: 待解析的本地 PDF 文件路径。
    Return:
        通过 ``lazy_load`` 产出一个包含全部文本的 ``Document``。
    """

    def __init__(self, file_path: str) -> None:
        """初始化 PDF 加载器。

        Args:
            file_path: 待解析的本地 PDF 文件路径。
        Returns:
            None。
        """
        # file_path：当前加载器处理的 PDF 路径。
        self.file_path = file_path
        # logger：模块级日志器引用。
        self.logger = logger

    @staticmethod
    def _ocr_page_pixels(page: "fitz.Page") -> str:
        """把单页渲染为位图并调用豆包视觉整页转写。

        Args:
            page: PyMuPDF 页面对象。
        Returns:
            页面文本（豆包输出整页结构化转写）；图中无文字时为空串。
        Raises:
            RuntimeError: 豆包视觉 OCR 调用失败时抛出，由同步链路
                标记文档 failed 并在下轮重试。
        """
        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(RENDER_ZOOM, RENDER_ZOOM), alpha=False
        )
        channels = pixmap.n
        image_array = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
            pixmap.height, pixmap.width, channels
        )
        if channels == 4:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGBA2BGR)
        elif channels == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        else:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2BGR)

        return recognize_image(image_array)

    def lazy_load(self) -> Iterator[Document]:
        """按 LangChain 加载器协议生成文档。

        Yields:
            ``page_content`` 为提取文本、``metadata.source`` 为文件路径的
            ``Document`` 对象。
        """
        extracted_text = self.pdf2text()
        yield Document(
            page_content=extracted_text,
            metadata={"source": self.file_path},
        )

    def pdf2text(self) -> str:
        """逐页提取 PDF 原生文本与豆包视觉 OCR 文本。

        先按文本层提取各页内容并做 DRM 毒化检测：命中毒化特征时
        放弃不可信的文本层，改为整页渲染位图后走豆包视觉识别像素
        （视觉层不受 ToUnicode 投毒影响）。非毒化文档中，同一图片
        （xref 相同，如页眉/页脚重复出现的 Logo）只 OCR 一次，
        文本记在首次出现的页面。

        Returns:
            按页面顺序拼接的文本。
        Raises:
            RuntimeError: 豆包视觉 OCR 调用失败时抛出。
            Exception: PDF 读取或图片转换失败时透传对应异常。
        """
        pdf_document = fitz.open(self.file_path)
        progress_bar = tqdm(total=pdf_document.page_count)
        # seen_xrefs：本文档内已 OCR 过的图片 xref，避免逐页重复识别。
        seen_xrefs: set[int] = set()
        # page_texts：先按文本层提取的各页内容，用于毒化检测。
        page_texts = [
            pdf_document[page_index].get_text("text")
            for page_index in range(pdf_document.page_count)
        ]
        poisoned, poison_reason = is_text_layer_poisoned(page_texts)

        extracted_text = ""
        if poisoned:
            #   0. 毒化文本层不可信：整页渲染 -> 豆包视觉重建文本
            self.logger.warning(
                "====检测到 DRM 毒化文本层==: %s，改用整页渲染豆包视觉 OCR（%s 页）",
                poison_reason,
                len(page_texts),
            )
            for page_index, page in enumerate(pdf_document):
                progress_bar.set_description(f"毒化PDF整页VLM: {page_index}")
                progress_bar.refresh()
                extracted_text += self._ocr_page_pixels(page) + "\n"
                progress_bar.update(1)
            progress_bar.close()
            pdf_document.close()
            return extracted_text

        for page_index, page in enumerate(pdf_document):
            progress_bar.set_description(f"PDF 页面索引: {page_index}")
            progress_bar.refresh()
            extracted_text += page_texts[page_index] + "\n"

            #   1. 对宽高均达到阈值且未处理过的页面图片执行 OCR
            image_infos = page.get_image_info(xrefs=True)
            for image_info in image_infos:
                xref = image_info.get("xref")
                if not xref or xref in seen_xrefs:
                    continue

                bounding_box = image_info["bbox"]
                width_ratio = (bounding_box[2] - bounding_box[0]) / page.rect.width
                height_ratio = (bounding_box[3] - bounding_box[1]) / page.rect.height
                if (
                    width_ratio < PDF_OCR_THRESHOLD[0]
                    or height_ratio < PDF_OCR_THRESHOLD[1]
                ):
                    continue
                seen_xrefs.add(xref)

                pixmap = fitz.Pixmap(pdf_document, xref)
                image_array = np.frombuffer(
                    pixmap.samples,
                    dtype=np.uint8,
                ).reshape(pixmap.height, pixmap.width, -1)
                if int(page.rotation) != 0:
                    pil_image = Image.fromarray(image_array)
                    source_image = cv2.cvtColor(
                        np.array(pil_image),
                        cv2.COLOR_RGB2BGR,
                    )
                    rotated_image = self.rotate_img(
                        img=source_image,
                        angle=360 - page.rotation,
                    )
                    image_array = cv2.cvtColor(
                        rotated_image,
                        cv2.COLOR_RGB2BGR,
                    )

                image_text = recognize_image(image_array)
                if image_text:
                    extracted_text += image_text + "\n"
            progress_bar.update(1)

        progress_bar.close()
        pdf_document.close()
        return extracted_text

    def rotate_img(self, img: np.ndarray, angle: float) -> np.ndarray:
        """旋转图片并扩展边界以防止内容裁剪。

        Args:
            img: OpenCV BGR 格式的图片数组。
            angle: 逆时针旋转角度。
        Returns:
            完整保留原图内容的旋转后图片数组。
        """
        height, width = img.shape[:2]
        rotate_center = (width / 2, height / 2)
        rotation_matrix = cv2.getRotationMatrix2D(rotate_center, angle, 1.0)

        new_width = int(
            height * np.abs(rotation_matrix[0, 1])
            + width * np.abs(rotation_matrix[0, 0])
        )
        new_height = int(
            height * np.abs(rotation_matrix[0, 0])
            + width * np.abs(rotation_matrix[0, 1])
        )
        rotation_matrix[0, 2] += (new_width - width) / 2
        rotation_matrix[1, 2] += (new_height - height) / 2
        return cv2.warpAffine(
            img,
            rotation_matrix,
            (new_width, new_height),
        )


# ===========四、模块调试入口==========
if __name__ == "__main__":
    pdf_loader = OCRPDFLoader(file_path="../samples/ocr_03.pdf")
    documents = pdf_loader.load()
    print(type(documents))
    print(documents)
