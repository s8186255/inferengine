"""
PaddleOCR: direct use, no inference engine selection.
Returns ``{"text": "..."}`` from image path; with ``table=True``, also runs layout + table
recognition and adds ``tables`` and ``structure`` (JSON-serializable).

**Table / structure** (optional ``table=True``):

- **PaddleOCR 2.x**: ``PPStructure`` (whl API), ``structure_version`` from env
  ``OCR_STRUCTURE_VERSION`` (default ``PP-StructureV2``).
- **PaddleOCR 3.x**: ``PPStructureV3``; seal/formula/chart sub-pipelines disabled for lighter CPU use.

Supports PaddleOCR 2.x (nested list) and 3.x (result objects / ``rec_texts`` dict).

Loads image with OpenCV ``imdecode`` from raw file bytes and passes a BGR ndarray into ``ocr()``,
avoiding Paddle 3.x path handling that can call ``imdecode`` on an empty buffer for some uploads.

**PDF** (bytes starting with ``%PDF``): rasterize with PyMuPDF, run OCR **per page**, concatenate
with ``--- Page N ---`` headings. Cap total pages via env ``OCR_PDF_MAX_PAGES`` (default ``100``).
Structure/table mode runs the structure pipeline **per page** the same way.
"""
from __future__ import annotations

import inspect
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_ocr_engine: Any = None
_ppstructure_v2: Any = None
_ppstructure_v2_lang: Optional[str] = None
_ppstructure_v3: Any = None

_DEFAULT_PDF_MAX_PAGES = 100


def _pdf_max_pages() -> int:
    raw = (os.environ.get("OCR_PDF_MAX_PAGES") or "").strip()
    if not raw:
        return _DEFAULT_PDF_MAX_PAGES
    try:
        n = int(raw, 10)
    except ValueError:
        return _DEFAULT_PDF_MAX_PAGES
    return n if n > 0 else _DEFAULT_PDF_MAX_PAGES


def _pixmap_to_bgr(pix: Any) -> np.ndarray:
    h, w, n = pix.height, pix.width, pix.n
    if h <= 0 or w <= 0 or not pix.samples:
        raise ValueError("PDF page rendered empty pixmap")
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, n)
    if n == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if n == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if n == 1:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Unexpected PDF pixmap channel count: {n}")


def _run_ocr_on_pdf_bytes(pdf_bytes: bytes, lang: str) -> str:
    """Rasterize each PDF page (up to OCR_PDF_MAX_PAGES) and OCR; join with page markers."""
    try:
        import fitz  # PyMuPDF
    except ImportError as e:
        raise ValueError(
            "PDF input requires PyMuPDF: pip install pymupdf. "
            "Or convert the PDF to PNG/JPEG and upload that image instead."
        ) from e
    ocr = _get_ocr_engine(lang)
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        total = doc.page_count
        if total < 1:
            raise ValueError("PDF has no pages")
        cap = _pdf_max_pages()
        last_index = min(total, cap)
        mat = fitz.Matrix(2.0, 2.0)
        chunks: List[str] = []
        for i in range(last_index):
            page = doc.load_page(i)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img_bgr = _pixmap_to_bgr(pix)
            result = ocr.ocr(img_bgr)
            t = _text_from_result(result)
            chunks.append(f"--- Page {i + 1} ---\n{t}" if t else f"--- Page {i + 1} ---\n")
        out = "\n\n".join(chunks).strip()
        if total > cap:
            note = f"\n\n...[PDF truncated: {total} pages total, OCR_PDF_MAX_PAGES={cap}]"
            out = (out + note).strip()
        return out
    finally:
        doc.close()


def _get_ocr_engine(lang: str = "ch"):
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine
    from paddleocr import PaddleOCR

    # PaddleOCR 3.x removed ``show_log``; logging is configured via logging/paddleocr docs.
    _ocr_engine = PaddleOCR(use_angle_cls=True, lang=lang)
    return _ocr_engine


def _paddleocr_major_version() -> int:
    try:
        import paddleocr as po  # type: ignore

        v = str(getattr(po, "__version__", "0") or "0")
        return int(v.split(".")[0])
    except Exception:
        return 0


def _structure_version_env() -> str:
    return (os.environ.get("OCR_STRUCTURE_VERSION") or "PP-StructureV2").strip() or "PP-StructureV2"


def _json_sanitize(x: Any) -> Any:
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, bytes):
        return "<bytes>"
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): _json_sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_sanitize(v) for v in x]
    if hasattr(x, "tolist") and callable(getattr(x, "tolist")):
        try:
            return x.tolist()
        except Exception:
            pass
    return str(x)


def _get_ppstructure_v2(lang: str):
    global _ppstructure_v2, _ppstructure_v2_lang
    if _ppstructure_v2 is not None and _ppstructure_v2_lang == lang:
        return _ppstructure_v2
    from paddleocr import PPStructure  # type: ignore

    ver = _structure_version_env()
    kw: Dict[str, Any] = {"show_log": False, "lang": lang, "structure_version": ver}
    try:
        _ppstructure_v2 = PPStructure(**kw)
    except TypeError:
        kw.pop("structure_version", None)
        _ppstructure_v2 = PPStructure(**kw)
    _ppstructure_v2_lang = lang
    return _ppstructure_v2


def _get_ppstructure_v3():
    global _ppstructure_v3
    if _ppstructure_v3 is not None:
        return _ppstructure_v3
    from paddleocr import PPStructureV3  # type: ignore

    kwargs: Dict[str, Any] = {
        "use_seal_recognition": False,
        "use_formula_recognition": False,
        "use_chart_recognition": False,
    }
    try:
        _ppstructure_v3 = PPStructureV3(use_region_detection=False, **kwargs)
    except TypeError:
        try:
            _ppstructure_v3 = PPStructureV3(**kwargs)
        except TypeError:
            _ppstructure_v3 = PPStructureV3()
    return _ppstructure_v3


def _predict_v3_kwargs(pipe: Any) -> Dict[str, Any]:
    desired: Dict[str, Any] = {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "use_seal_recognition": False,
        "use_formula_recognition": False,
        "use_table_recognition": True,
        "use_chart_recognition": False,
    }
    try:
        sig = inspect.signature(pipe.predict)
        allowed = set(sig.parameters)
    except (TypeError, ValueError):
        return desired
    return {k: v for k, v in desired.items() if k in allowed}


def _extract_rec_texts_deep(d: Any, acc: List[str]) -> None:
    if isinstance(d, dict):
        rt = d.get("rec_texts")
        if isinstance(rt, list):
            for t in rt:
                s = str(t).strip() if t is not None else ""
                if s:
                    acc.append(s)
        for v in d.values():
            _extract_rec_texts_deep(v, acc)
    elif isinstance(d, list):
        for v in d:
            _extract_rec_texts_deep(v, acc)


def _extract_pred_html_blocks(d: Any, acc: List[Dict[str, Any]], page_index: Optional[int]) -> None:
    if isinstance(d, dict):
        pred = d.get("pred_html")
        if pred:
            row: Dict[str, Any] = {"page": page_index, "html": str(pred)}
            bbox = d.get("cell_box_list") or d.get("rec_boxes")
            if bbox is not None:
                row["cells_bbox"] = _json_sanitize(bbox)
            acc.append(row)
        for v in d.values():
            _extract_pred_html_blocks(v, acc, page_index)
    elif isinstance(d, list):
        for v in d:
            _extract_pred_html_blocks(v, acc, page_index)


def _page_index_from_structure_json(j: Any) -> Optional[int]:
    if not isinstance(j, dict):
        return None
    res = j.get("res")
    if isinstance(res, dict):
        pi = res.get("page_index")
        if isinstance(pi, int):
            return pi
    pi2 = j.get("page_index")
    if isinstance(pi2, int):
        return pi2
    return None


def _text_from_ppstructure_v2(lines: List[Any]) -> str:
    parts: List[str] = []
    for line in lines:
        if not isinstance(line, dict):
            continue
        res = line.get("res")
        if isinstance(res, dict):
            html = res.get("html")
            if html:
                parts.append(str(html))
            continue
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            rec_part = res[1]
            if isinstance(rec_part, (list, tuple)):
                for item in rec_part:
                    if isinstance(item, (list, tuple)) and len(item) >= 1:
                        s = str(item[0]).strip()
                        if s:
                            parts.append(s)
    return "\n".join(parts).strip()


def _tables_from_ppstructure_v2(lines: List[Any]) -> List[Dict[str, Any]]:
    tables: List[Dict[str, Any]] = []
    for line in lines:
        if not isinstance(line, dict):
            continue
        t = str(line.get("type") or "").lower()
        if t != "table":
            continue
        res = line.get("res")
        if not isinstance(res, dict):
            continue
        row: Dict[str, Any] = {
            "page": None,
            "html": res.get("html"),
        }
        if line.get("bbox") is not None:
            row["bbox"] = _json_sanitize(line.get("bbox"))
        if res.get("boxes") is not None:
            row["boxes"] = _json_sanitize(res.get("boxes"))
        if res.get("rec_res") is not None:
            row["rec_res"] = _json_sanitize(res.get("rec_res"))
        tables.append(row)
    return tables


def _run_ppstructure_v2_on_bgr(img_bgr: np.ndarray, lang: str) -> Tuple[str, List[Dict[str, Any]], Any]:
    engine = _get_ppstructure_v2(lang)
    raw = engine(img_bgr)
    if not isinstance(raw, list):
        raw = list(raw) if raw is not None else []
    text = _text_from_ppstructure_v2(raw)
    tables = _tables_from_ppstructure_v2(raw)
    sanitized = _json_sanitize([{k: v for k, v in line.items() if k != "img"} for line in raw if isinstance(line, dict)])
    return text, tables, sanitized


def _run_ppstructure_v3_on_bgr(img_bgr: np.ndarray) -> Tuple[str, List[Dict[str, Any]], Any]:
    pipe = _get_ppstructure_v3()
    kw = _predict_v3_kwargs(pipe)
    try:
        output = pipe.predict(img_bgr, **kw)
    except TypeError:
        output = pipe.predict(img_bgr)
    if output is None:
        return "", [], []
    if not isinstance(output, list):
        output = [output]
    texts_acc: List[str] = []
    all_tables: List[Dict[str, Any]] = []
    json_pages: List[Any] = []
    for res in output:
        j_raw: Any = {}
        try:
            if hasattr(res, "json"):
                jr = getattr(res, "json")
                j_raw = jr() if callable(jr) else jr
            elif isinstance(res, dict):
                j_raw = res
        except Exception:
            j_raw = {}
        page_index = _page_index_from_structure_json(j_raw)
        jj = _json_sanitize(j_raw)
        json_pages.append(jj)
        _extract_rec_texts_deep(jj, texts_acc)
        _extract_pred_html_blocks(jj, all_tables, page_index)
    text = "\n".join(texts_acc).strip()
    return text, all_tables, json_pages


def _run_structure_on_bgr(img_bgr: np.ndarray, lang: str) -> Tuple[str, List[Dict[str, Any]], Any, str]:
    major = _paddleocr_major_version()
    if major >= 3:
        try:
            t, tabs, struct = _run_ppstructure_v3_on_bgr(img_bgr)
            return t, tabs, struct, "PPStructureV3"
        except ImportError:
            pass
    t, tabs, struct = _run_ppstructure_v2_on_bgr(img_bgr, lang)
    return t, tabs, struct, "PPStructure"


def _run_table_on_pdf_bytes(pdf_bytes: bytes, lang: str) -> Dict[str, Any]:
    try:
        import fitz  # PyMuPDF
    except ImportError as e:
        raise ValueError(
            "PDF input requires PyMuPDF: pip install pymupdf. "
            "Or convert the PDF to PNG/JPEG and upload that image instead."
        ) from e
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        total = doc.page_count
        if total < 1:
            raise ValueError("PDF has no pages")
        cap = _pdf_max_pages()
        last_index = min(total, cap)
        mat = fitz.Matrix(2.0, 2.0)
        text_chunks: List[str] = []
        all_tables: List[Dict[str, Any]] = []
        struct_pages: List[Any] = []
        engine_name: Optional[str] = None
        for i in range(last_index):
            page = doc.load_page(i)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img_bgr = _pixmap_to_bgr(pix)
            t, tabs, struct, eng = _run_structure_on_bgr(img_bgr, lang)
            engine_name = eng
            for tb in tabs:
                if isinstance(tb, dict) and tb.get("page") is None:
                    tb["page"] = i + 1
            all_tables.extend(tabs)
            struct_pages.append({"page": i + 1, "result": struct})
            text_chunks.append(f"--- Page {i + 1} ---\n{t}" if t else f"--- Page {i + 1} ---\n")
        out_text = "\n\n".join(text_chunks).strip()
        if total > cap:
            note = f"\n\n...[PDF truncated: {total} pages total, OCR_PDF_MAX_PAGES={cap}]"
            out_text = (out_text + note).strip()
        return {
            "text": out_text,
            "tables": all_tables,
            "structure": {"engine": engine_name, "pages": struct_pages},
        }
    finally:
        doc.close()


def _decode_image_bgr(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(
            "cv2.imdecode failed: not a valid image (wrong Content-Type, corrupted bytes, or client sent text instead of binary)."
        )
    return img_bgr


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


def _run_ocr_sync(image_path: str, lang: str = "ch", table: bool = False) -> Dict[str, Any]:
    with open(image_path, "rb") as f:
        data = f.read()
    if not data:
        raise ValueError(
            "Image file is empty on disk after upload — multipart body likely had no file bytes "
            "(check httpYac «< {{path}}» resolves correctly)."
        )
    if data[:4] == b"%PDF":
        if table:
            return _run_table_on_pdf_bytes(data, lang)
        return {"text": _run_ocr_on_pdf_bytes(data, lang)}
    if table:
        img_bgr = _decode_image_bgr(data)
        text, tables, struct, engine = _run_structure_on_bgr(img_bgr, lang)
        for tb in tables:
            if isinstance(tb, dict) and tb.get("page") is None:
                tb["page"] = 1
        return {
            "text": text,
            "tables": tables,
            "structure": {"engine": engine, "result": struct},
        }
    ocr = _get_ocr_engine(lang)
    img_bgr = _decode_image_bgr(data)
    result = ocr.ocr(img_bgr)
    return {"text": _text_from_result(result)}


async def run_ocr(image_path: str, lang: str = "ch", table: bool = False) -> Dict[str, Any]:
    import asyncio

    return await asyncio.to_thread(_run_ocr_sync, image_path, lang, table)
