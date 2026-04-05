"""
PaddleOCR: direct use, no inference engine selection.
Returns {"text": "..."} from image path.

Supports PaddleOCR 2.x (nested list) and 3.x (result objects / ``rec_texts`` dict).

Loads image with OpenCV ``imdecode`` from raw file bytes and passes a BGR ndarray into ``ocr()``,
avoiding Paddle 3.x path handling that can call ``imdecode`` on an empty buffer for some uploads.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

_ocr_engine: Any = None


def _load_image_bgr(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        data = f.read()
    if not data:
        raise ValueError(
            "Image file is empty on disk after upload — multipart body likely had no file bytes "
            "(check httpYac «< {{path}}» resolves correctly)."
        )
    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(
            "cv2.imdecode failed: not a valid image (wrong Content-Type, corrupted bytes, or client sent text instead of binary)."
        )
    return img


def _get_ocr_engine(lang: str = "ch"):
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine
    from paddleocr import PaddleOCR

    # PaddleOCR 3.x removed ``show_log``; logging is configured via logging/paddleocr docs.
    _ocr_engine = PaddleOCR(use_angle_cls=True, lang=lang)
    return _ocr_engine


def _dict_with_rec_texts(res: Any) -> Optional[dict]:
    if isinstance(res, dict) and "rec_texts" in res:
        return res
    if hasattr(res, "json"):
        try:
            j = res.json
            if isinstance(j, dict) and "rec_texts" in j:
                return j
        except Exception:
            pass
    if hasattr(res, "to_dict"):
        try:
            d = res.to_dict()
            if isinstance(d, dict) and "rec_texts" in d:
                return d
        except Exception:
            pass
    return None


def _text_from_result(result: Any) -> str:
    if result is None:
        return ""
    if not isinstance(result, (list, tuple)):
        result = [result]

    parts: List[str] = []

    for res in result:
        if res is None:
            continue
        data = _dict_with_rec_texts(res)
        if data is not None:
            for t in data.get("rec_texts") or []:
                s = (str(t) if t is not None else "").strip()
                if s:
                    parts.append(s)
            continue

        # PaddleOCR 2.x: [ [ box, (text, score) ], ... ]
        if isinstance(res, (list, tuple)):
            for item in res:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    text_conf = item[1]
                    if isinstance(text_conf, (list, tuple)) and len(text_conf) >= 1:
                        s = str(text_conf[0]).strip()
                        if s:
                            parts.append(s)

    return "\n".join(parts).strip()


def _run_ocr_sync(image_path: str, lang: str = "ch") -> str:
    ocr = _get_ocr_engine(lang)
    img_bgr = _load_image_bgr(image_path)
    # Pass ndarray so Paddle does not re-read path (avoids empty-buffer imdecode on some 3.x + multipart temps).
    result = ocr.ocr(img_bgr)
    return _text_from_result(result)


async def run_ocr(image_path: str, lang: str = "ch") -> Dict[str, Any]:
    import asyncio

    text = await asyncio.to_thread(_run_ocr_sync, image_path, lang)
    return {"text": text}
