"""调用火山方舟豆包视觉模型执行 OCR 转写（项目唯一 OCR 引擎）。

主要 Input：图像（ndarray / PIL.Image / 本地路径 / 字节流）。
主要 Output：转写纯文本；失败抛出 ``RuntimeError``。

使用约束：
- 温度固定 0 且关闭深度思考（Seed 系列默认开启思考会把单页延迟
  从 ~10s 恶化到分钟级），提示词强制"逐字转写、禁止补全"抑制幻觉；
- 2026-08-26 起项目全面启用豆包视觉，RapidOCR 本地引擎已移除；
  识别失败不回退，由同步链路把文档标记 failed 并在下轮自动重试。
"""

import base64
import io
import os
import time

import requests
from PIL import Image

from base.config import Config
from base.create_logger import logger


# ===========一、转写约束提示词==========
# TRANSCRIBE_PROMPT：逐字转写约束（温度 0 下抑制模型自由发挥）。
TRANSCRIBE_PROMPT = (
    "你是专业的文档转写助手。请将图片中的全部文字逐字转写为纯文本。要求：\n"
    "1. 按图片原有阅读顺序输出，保持段落、条款编号与层级结构，不要合并或改写；\n"
    "2. 表格转写为 Markdown 表格；\n"
    "3. 只输出图片中实际存在的文字，禁止补全、翻译、注释或添加任何说明；\n"
    "4. 无法辨认的字符用 □ 占位；图片中没有文字时只输出空字符串。"
)

# MAX_IMAGE_SIDE：送入模型前的最长边像素上限，控制传输体积与 token 成本。
MAX_IMAGE_SIDE = 2048
# JPEG_QUALITY：JPEG 编码质量，平衡识别清晰度与传输体积。
JPEG_QUALITY = 90

# _config：模块级惰性初始化的配置实例。
_config: Config | None = None


def _get_config() -> Config:
    """惰性创建并缓存配置实例。

    Returns:
        项目全局配置实例。
    """
    global _config
    if _config is None:
        _config = Config()
    return _config


# ===========二、图像归一化==========
def _load_pil_rgb(image) -> Image.Image:
    """把多种图像输入统一加载为 RGB 模式的 PIL 图像。

    Args:
        image: ndarray（任意通道数）、PIL.Image、本地路径或图像字节流。
    Returns:
        RGB 模式 PIL 图像。
    Raises:
        ValueError: 输入类型不受支持时抛出。
    """
    if isinstance(image, Image.Image):
        pil_image = image
    elif isinstance(image, bytes):
        pil_image = Image.open(io.BytesIO(image))
    elif isinstance(image, (str, os.PathLike)):
        pil_image = Image.open(image)
    else:
        # ndarray：延迟导入 numpy/cv2 依赖，按通道数解释颜色空间。
        import numpy as np

        array = np.asarray(image)
        if array.ndim == 2:
            pil_image = Image.fromarray(array, mode="L")
        elif array.shape[2] == 4:
            pil_image = Image.fromarray(array, mode="RGBA")
        else:
            pil_image = Image.fromarray(array, mode="RGB")
    return pil_image.convert("RGB")


def _encode_data_uri(pil_image: Image.Image) -> str:
    """把 PIL 图像缩放并编码为 JPEG data URI。

    Args:
        pil_image: 待编码的 RGB 图像。
    Returns:
        ``data:image/jpeg;base64,...`` 形式的数据 URI。
    """
    if max(pil_image.size) > MAX_IMAGE_SIDE:
        pil_image = pil_image.copy()
        pil_image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + encoded


# ===========三、OCR 转写入口==========
def recognize_image(image) -> str:
    """调用豆包视觉模型转写单张图像中的全部文字。

    Args:
        image: ndarray（H,W / H,W,3 / H,W,4）、PIL.Image、
            本地图片路径或图像字节流。
    Returns:
        转写文本（可能为空串，表示图中无文字）。
    Raises:
        RuntimeError: API Key/接入点未配置、请求异常、超时、
            非 200 响应或响应结构异常时抛出；调用方无需回退，
            同步链路会将该文档标记 failed 并在下一轮自动重试。
    """
    conf = _get_config()
    if not conf.ARK_API_KEY or not conf.ARK_ENDPOINT:
        raise RuntimeError(
            "豆包视觉 OCR 未配置：请在 .env 设置 RAG_ARK_API_KEY，"
            "并在 config.ini [ocr] 配置 ark_endpoint"
        )

    data_uri = _encode_data_uri(_load_pil_rgb(image))
    payload = {
        "model": conf.ARK_ENDPOINT,
        "temperature": 0,
        # thinking：OCR 转写无需推理链，必须显式关闭（见模块说明）。
        "thinking": {"type": "disabled"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": TRANSCRIBE_PROMPT},
                ],
            }
        ],
    }
    headers = {"Authorization": f"Bearer {conf.ARK_API_KEY}"}
    url = conf.ARK_BASE_URL.rstrip("/") + "/chat/completions"

    started = time.time()
    try:
        response = requests.post(
            url,
            json=payload,
            headers=headers,
            timeout=conf.ARK_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"豆包视觉 OCR 请求异常: {exc}") from exc
    elapsed = time.time() - started

    if response.status_code != 200:
        raise RuntimeError(
            f"豆包视觉 OCR 响应异常: HTTP {response.status_code}，"
            f"{response.text[:300]}"
        )
    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError) as exc:
        raise RuntimeError(f"豆包视觉 OCR 响应解析失败: {exc}") from exc

    text = (content or "").strip()
    logger.info("====VLM OCR 完成==: %.1fs，输出 %s 字符", elapsed, len(text))
    return text
