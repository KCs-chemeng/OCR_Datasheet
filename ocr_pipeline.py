"""
OCR pipeline (tuned) for scanned datasheets
- PDF/IMG -> preprocessing -> Tesseract -> regex/ROI/SMART extraction -> JSON/CSV
Author: K.C.Son (Yonsei Univ.)
License: Apache-2.0
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
import pytesseract
import yaml
from pdf2image import convert_from_path

# ---- Tesseract path (Windows; adjust if needed) ----
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# =========================
# Dataclasses
# =========================
@dataclass
class OcrConfig:
    lang: str = "eng+kor"   # languages in tesseract
    oem: int = 1            # 1=LSTM
    psm: int = 6            # 4/6/11/12
    min_conf: int = 0       # min confidence

@dataclass
class NormalizeConfig:
    pressure_unit: str = "barg"   # barg/bara/bar/kPa/MPa/psi
    temperature_unit: str = "C"   # C/F/K
    size_unit: str = "mm"         # mm/in
    amb_pressure_bar: float = 1.01325
    treat_bar_as_barg: bool = True

# =========================
# Default regex (YAML로 override)
# =========================
DEFAULT_FIELD_REGEX: Dict[str, str] = {
    "LINE_NO":       r'(?:^|\b)(?:Line\s*No\.?|Line\s*Number)\s*[:\-]?\s*(?P<val>[A-Za-z0-9\-\_\/\.]+)',
    "FLUID":         r'(?:Fluid|Service)\s*[:\-]?\s*(?P<val>[A-Za-z0-9\-\_\/\.\s]+)',
    "DESIGN_PRESS":  r'(?:Design\s*Press(?:ure)?|P[\s\-_]?DES)\s*[:\-]?\s*(?P<val>[\d\.\-]+)\s*(?P<u>bara|barg|bar|kpa|mpa|psi)?',
    "DESIGN_TEMP":   r'(?:Design\s*Temp(?:erature)?|T[\s\-_]?DES)\s*[:\-]?\s*(?P<val>[\-\d\.]+)\s*°?\s*(?P<u>C|F|K)?',
    "SIZE":          r'(?:Size|Pipe\s*Size)\s*[:\-]?\s*(?P<val>[\d\.]+)\s*(?P<u>in|mm)?',
}

# =========================
# PDF → image
# =========================
def pdf_to_images(pdf_path: str, dpi: int = 300, poppler_path: Optional[str] = None) -> List[np.ndarray]:
    kwargs = {"dpi": dpi}
    if poppler_path:
        kwargs["poppler_path"] = poppler_path
    pages = convert_from_path(pdf_path, **kwargs)
    return [cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR) for p in pages]

# =========================
# Preprocess
# =========================
def preprocess(img: np.ndarray, mode: str = "bin") -> np.ndarray:
    if mode == "raw":
        return img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if mode == "gray":
        return gray

    if mode == "rescue":
        h, w = gray.shape[:2]
        gray = cv2.resize(gray, (int(w*1.8), int(h*1.8)), interpolation=cv2.INTER_CUBIC)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        blur = cv2.GaussianBlur(gray, (0,0), 1.0)
        sharp = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)
        _, bw = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return bw

    # default: adaptive binarization
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=25, sigmaSpace=25)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 31, 9)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1,1))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=1)
    return bw

# =========================
# OCR core
# =========================
def tesseract_ocr(img: np.ndarray, cfg: OcrConfig) -> pd.DataFrame:
    custom = f'--oem {cfg.oem} --psm {cfg.psm} -c preserve_interword_spaces=1'
    df = pytesseract.image_to_data(
        img, lang=cfg.lang, config=custom, output_type=pytesseract.Output.DATAFRAME
    )
    if "conf" in df.columns:
        df["conf"] = pd.to_numeric(df["conf"], errors="coerce").fillna(-1).astype(int)
        df = df[df["conf"] >= cfg.min_conf]
    if "text" in df.columns:
        df = df[df["text"].astype(str).str.strip() != ""]
    df = df.reset_index(drop=True)
    return df

def lines_from_ocr(df: pd.DataFrame) -> List[str]:
    if df.empty:
        return []
    cols = [c for c in ["page","block_num","par_num","line_num"] if c in df.columns]
    if not cols:
        return [" ".join(df["text"].astype(str).tolist())]
    lines = (df.groupby(cols)["text"]
               .apply(lambda s: " ".join([t for t in s.astype(str) if t.strip() != ""]))
               .tolist())
    return [ln for ln in lines if ln.strip()]

# =========================
# ROI helpers (fixed ROI 한줄 OCR)
# =========================
def rel_box(box: Tuple[float, float, float, float], W: int, H: int) -> Tuple[int,int,int,int]:
    x1r, y1r, x2r, y2r = box
    return int(x1r*W), int(y1r*H), int(x2r*W), int(y2r*H)

def ocr_line_roi(img: np.ndarray, box_px: Tuple[int,int,int,int],
                 lang: str = "eng", psm: int = 7) -> str:
    x1, y1, x2, y2 = box_px
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    crop = img[y1:y2, x1:x2]
    cfg = f'--oem 1 --psm {psm} -c preserve_interword_spaces=1'
    txt = pytesseract.image_to_string(crop, lang=lang, config=cfg)
    return " ".join(txt.split())

ROIS_DEFAULT: Dict[str, Tuple[float,float,float,float]] = {
    # 예시 기본 ROI (필요 시 YAML ROI로 override)
    "FLUID_SHELL": (0.20, 0.26, 0.45, 0.30),
    "FLUID_TUBE" : (0.62, 0.26, 0.88, 0.30),
    "ITEM_NO"    : (0.12, 0.14, 0.40, 0.17),
    "HEAT_DUTY"  : (0.56, 0.51, 0.74, 0.54),
}

# =========================
# Unit helpers
# =========================
def _to_float(s: Any) -> Optional[float]:
    try:
        return float(str(s).strip())
    except Exception:
        return None

def normalize_pressure(val: str, unit: Optional[str], cfg: NormalizeConfig) -> Tuple[str, str]:
    if val is None:
        return "", ""
    src_u = (unit or "").lower()
    tgt = cfg.pressure_unit.lower()
    v = _to_float(val)
    if v is None:
        return val, unit or ""

    def to_bar_abs(vv: float, uu: str) -> Optional[float]:
        if uu == "bara": return vv
        if uu == "barg": return vv + cfg.amb_pressure_bar
        if uu == "bar":  return (vv + cfg.amb_pressure_bar) if cfg.treat_bar_as_barg else vv
        if uu == "kpa":  return vv / 100.0 + (cfg.amb_pressure_bar if cfg.treat_bar_as_barg else 0)
        if uu == "mpa":  return vv * 10.0   + (cfg.amb_pressure_bar if cfg.treat_bar_as_barg else 0)
        if uu == "psi":  return vv / 14.5037738 + (cfg.amb_pressure_bar if cfg.treat_bar_as_barg else 0)
        return None

    bar_abs = to_bar_abs(v, src_u) if src_u else (v + cfg.amb_pressure_bar if cfg.treat_bar_as_barg else v)
    if bar_abs is None:
        return val, unit or ""

    def from_bar_abs(bar_a: float, target: str) -> Tuple[float, str]:
        if target == "bara": return bar_a, "bara"
        if target == "barg": return bar_a - cfg.amb_pressure_bar, "barg"
        if target == "bar":  return bar_a - (cfg.amb_pressure_bar if cfg.treat_bar_as_barg else 0), "bar"
        if target == "kpa":  return (bar_a * 100.0), "kPa"
        if target == "mpa":  return (bar_a / 10.0), "MPa"
        if target == "psi":  return (bar_a * 14.5037738), "psi"
        return bar_a, "bar"

    out_v, out_u = from_bar_abs(bar_abs, tgt)
    return f"{out_v:.3f}", out_u

def normalize_temperature(val: str, unit: Optional[str], cfg: NormalizeConfig) -> Tuple[str, str]:
    v = _to_float(val)
    if v is None:
        return val, unit or ""
    src = (unit or "C").upper()
    tgt = cfg.temperature_unit.upper()
    if src == "C":
        k = v + 273.15
    elif src == "F":
        k = (v + 459.67) * 5.0/9.0
    elif src == "K":
        k = v
    else:
        return val, unit or ""
    if tgt == "C":  return f"{k-273.15:.2f}", "C"
    if tgt == "F":  return f"{k*9.0/5.0 - 459.67:.2f}", "F"
    if tgt == "K":  return f"{k:.2f}", "K"
    return val, unit or ""

def normalize_size(val: str, unit: Optional[str], cfg: NormalizeConfig) -> Tuple[str, str]:
    v = _to_float(val)
    if v is None:
        return val, unit or ""
    src = (unit or cfg.size_unit).lower()
    tgt = cfg.size_unit.lower()
    if src == tgt:
        return f"{v:.3f}", ("mm" if tgt == "mm" else "in")
    if src == "in" and tgt == "mm":
        return f"{v * 25.4:.3f}", "mm"
    if src == "mm" and tgt == "in":
        return f"{v / 25.4:.3f}", "in"
    return val, unit or ""

# =========================
# Regex 매핑
# =========================
def compile_regex_map(regex_map: Dict[str, str]) -> Dict[str, re.Pattern]:
    return {k: re.compile(v, flags=re.IGNORECASE) for k, v in regex_map.items()}

def map_fields_from_text(text: str,
                         regex_map: Dict[str, re.Pattern],
                         norm_cfg: NormalizeConfig) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, pat in regex_map.items():
        m = pat.search(text)
        if not m:
            continue
        gd = m.groupdict()
        val = gd.get("val") if "val" in gd else m.group(0)
        unit = gd.get("u") if "u" in gd else None
        if key.upper().endswith("PRESS"):
            val, unit = normalize_pressure(str(val), unit, norm_cfg)
        elif key.upper().endswith("TEMP"):
            val, unit = normalize_temperature(str(val), unit, norm_cfg)
        elif key.upper() == "SIZE":
            val, unit = normalize_size(str(val), unit, norm_cfg)
        out[key] = f"{val} {unit}".strip() if unit else str(val)
    return out

# =========================
# SMART 행/컬럼 탐지
# =========================
def _line_y_span(df: pd.DataFrame, label_regex: str, pad: int = 3) -> Optional[Tuple[int,int]]:
    pat = re.compile(label_regex, re.I)
    if df.empty or "text" not in df.columns:
        return None
    cols = [c for c in ["page","block_num","par_num","line_num"] if c in df.columns]
    for _, g in df.groupby(cols):
        s = " ".join([t for t in g["text"].astype(str) if t.strip()])
        if pat.search(s):
            top = int(g["top"].min())
            bottom = int((g["top"] + g["height"]).max())
            return (max(0, top - pad), bottom + pad)
    return None

def _col_spans_auto(df: pd.DataFrame) -> Optional[Dict[str, Tuple[int,int]]]:
    def find_tokens(pat: str) -> pd.DataFrame:
        return df[df["text"].astype(str).str.contains(pat, case=False, regex=True)]

    inlet = find_tokens(r'^\s*INLET\s*$')
    outlet = find_tokens(r'^\s*OUTLET\s*$')
    if inlet.empty or outlet.empty:
        return None

    x_in = int(np.median(inlet["left"] + inlet["width"]/2))
    x_out = int(np.median(outlet["left"] + outlet["width"]/2))

    shell = find_tokens(r'^\s*SHELL\s*SIDE\s*$')
    tube  = find_tokens(r'^\s*TUBE\s*SIDE\s*$')
    if shell.empty or tube.empty:
        w = int((df["left"] + df["width"]).max())
        shell_cx, tube_cx = int(w*0.40), int(w*0.78)
    else:
        shell_cx = int(np.median(shell["left"] + shell["width"]/2))
        tube_cx  = int(np.median(tube["left"]  + tube["width"]/2))

    def span(cx: int, half_w: int) -> Tuple[int,int]:
        return (max(0, cx - half_w), cx + half_w)

    half = max(5, int(abs(x_out - x_in) * 0.45))
    spans = {
        "SHELL_IN":  span(min(x_in, x_out), half),
        "SHELL_OUT": span(max(x_in, x_out), half),
        "TUBE_IN":   span(min(x_in, x_out) + (tube_cx - shell_cx), half),
        "TUBE_OUT":  span(max(x_in, x_out) + (tube_cx - shell_cx), half),
    }
    return spans

def _col_spans_fixed(img_w: int, yaml_cfg: Dict[str, Any]) -> Optional[Dict[str, Tuple[int,int]]]:
    cf = yaml_cfg.get("COL_FIXED", {})
    try:
        def conv(pair: List[float]) -> Tuple[int,int]:
            x1r, x2r = pair
            return (int(float(x1r) * img_w), int(float(x2r) * img_w))
        return {
            "SHELL_IN":  conv(cf["SHELL_IN"]),
            "SHELL_OUT": conv(cf["SHELL_OUT"]),
            "TUBE_IN":   conv(cf["TUBE_IN"]),
            "TUBE_OUT":  conv(cf["TUBE_OUT"]),
        }
    except Exception:
        return None

def extract_table_values(pre_img: np.ndarray, df: pd.DataFrame, yaml_cfg: Dict[str, Any],
                         lang_first: str = "eng") -> Dict[str,str]:
    H, W = pre_img.shape[:2]
    out: Dict[str,str] = {}

    # cols
    spans: Optional[Dict[str, Tuple[int,int]]] = None
    col_mode = (yaml_cfg.get("COL_MODE") or "auto").lower() if isinstance(yaml_cfg.get("COL_MODE"), str) else "auto"
    if col_mode == "auto":
        spans = _col_spans_auto(df)
    if spans is None:
        spans = _col_spans_fixed(W, yaml_cfg)
    if spans is None:
        spans = {
            "SHELL_IN":  (int(W*0.35), int(W*0.45)),
            "SHELL_OUT": (int(W*0.47), int(W*0.56)),
            "TUBE_IN":   (int(W*0.67), int(W*0.76)),
            "TUBE_OUT":  (int(W*0.79), int(W*0.88)),
        }

    # rows
    smart = yaml_cfg.get("SMART_ROWS", {})
    if not isinstance(smart, dict):
        smart = {}

    for row_key, regex in smart.items():
        y_span = _line_y_span(df, str(regex), pad=4)
        if not y_span:
            continue
        y1, y2 = y_span
        for col_key, (x1, x2) in spans.items():
            crop = pre_img[y1:y2, x1:x2]
            cfg = f'--oem 1 --psm 7 -c preserve_interword_spaces=1'
            txt = pytesseract.image_to_string(crop, lang=lang_first, config=cfg)
            nums = re.findall(r'[-+]?\d+(?:[.,]\d+)?', txt.replace(',', ''))
            if nums:
                out[f"{row_key}_{col_key}"] = " ".join(nums)
    return out

# =========================
# Safe YAML loader (방어 포함)
# =========================
def load_yaml_config(regex_yaml: Optional[str]) -> Tuple[Dict[str, str], Dict[str, Tuple[float,float,float,float]], Dict[str, Any]]:
    """
    YAML 파일을 안전하게 읽어서
      - regex_map (FIELD_REGEX 병합)
      - rois (ROI 병합)
      - yaml_cfg (SMART_ROWS, COL_MODE 등 원본 전체 dict)
    을 반환한다. None/잘못된 타입 방어 포함.
    """
    regex_map: Dict[str, str] = DEFAULT_FIELD_REGEX.copy()
    rois: Dict[str, Tuple[float,float,float,float]] = ROIS_DEFAULT.copy()
    yaml_cfg: Dict[str, Any] = {}

    if regex_yaml and Path(regex_yaml).is_file():
        with open(regex_yaml, "r", encoding="utf-8") as f:
            y = yaml.safe_load(f)

        if not isinstance(y, dict):
            y = {}
        yaml_cfg = y

        fr = y.get("FIELD_REGEX")
        if isinstance(fr, dict):
            regex_map.update(fr)

        roi_yaml = y.get("ROI")
        if isinstance(roi_yaml, dict):
            for k, v in roi_yaml.items():
                if isinstance(v, (list, tuple)) and len(v) == 4:
                    rois[k] = tuple(float(x) for x in v)  # type: ignore

    return regex_map, rois, yaml_cfg

# =========================
# Main
# =========================
def ocr_datasheet(
    input_path: str,
    out_dir: str = "out",
    ocr_cfg: OcrConfig = OcrConfig(),
    norm_cfg: NormalizeConfig = NormalizeConfig(),
    regex_yaml: Optional[str] = None,
    dpi: int = 300,
    poppler_path: Optional[str] = None,
    preproc: str = "bin",
) -> Dict[str, Any]:

    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)

    # --- load YAML (safe helper) ---
    regex_map, rois, yaml_cfg = load_yaml_config(regex_yaml)
    cregex = compile_regex_map(regex_map)

    # load images
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(input_path)
    if p.suffix.lower() == ".pdf":
        images = pdf_to_images(str(p), dpi=dpi, poppler_path=poppler_path)
    else:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Failed to read image: {input_path}")
        images = [img]

    all_pages: List[Dict[str, Any]] = []
    for idx, img in enumerate(images, start=1):
        pre_img = preprocess(img, mode=preproc)
        cv2.imwrite(str(outp / f"debug_page_{idx:02d}_{preproc}.png"), pre_img)

        df = tesseract_ocr(pre_img, ocr_cfg)
        df.to_csv(str(outp / f"page_{idx:02d}_ocr.tsv"), sep="\t", index=False)

        lines = lines_from_ocr(df)
        page_text = "\n".join(lines)
        with open(outp / f"page_{idx:02d}_text.txt", "w", encoding="utf-8") as ftxt:
            ftxt.write(page_text)

        fields_regex = map_fields_from_text(page_text, cregex, norm_cfg)

        # fixed ROI (optional)
        H, W = pre_img.shape[:2]
        fields_roi: Dict[str, str] = {}
        for key, box_rel in rois.items():
            x1, y1, x2, y2 = rel_box(box_rel, W, H)
            val = ocr_line_roi(pre_img, (x1, y1, x2, y2), lang=ocr_cfg.lang.split('+')[0], psm=7)
            if val:
                fields_roi[key] = val

        # SMART 행/컬럼
        smart_vals = extract_table_values(pre_img, df, yaml_cfg or {}, lang_first=ocr_cfg.lang.split('+')[0])

        page_obj = {
            "page": idx,
            "fields_regex": fields_regex,
            "fields_roi": fields_roi,
            "fields_smart": smart_vals,
            "text_preview": page_text[:2000]
        }
        all_pages.append(page_obj)

    # merge priority: regex -> smart -> roi
    merged: Dict[str, Any] = {}
    for pg in all_pages:
        for k, v in pg["fields_regex"].items():
            if k not in merged and v:
                merged[k] = v
        for k, v in pg["fields_smart"].items():
            if k not in merged and v:
                merged[k] = v
        for k, v in pg["fields_roi"].items():
            if k not in merged and v:
                merged[k] = v

    result = {
        "input": str(p.resolve()),
        "config": {
            "ocr": asdict(ocr_cfg),
            "normalize": asdict(norm_cfg),
            "regex_keys": list(regex_map.keys()),
            "roi_keys": list(rois.keys()),
            "preproc": preproc,
            "smart_rows_keys": list((yaml_cfg.get("SMART_ROWS") or {}).keys())
        },
        "pages": all_pages,
        "merged": merged
    }

    with open(outp / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    if merged:
        pd.DataFrame([merged]).to_csv(outp / "merged.csv", index=False)
    return result

# =========================
# CLI
# =========================
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Run OCR on a datasheet (PDF/IMG)")
    ap.add_argument("input", help="path to PDF or image")
    ap.add_argument("--out", default="out", help="output folder")
    ap.add_argument("--lang", default="eng+kor", help="tesseract languages (e.g., eng+kor)")
    ap.add_argument("--oem", type=int, default=1, help="tesseract oem (1=LSTM)")
    ap.add_argument("--psm", type=int, default=6, help="page segmentation mode (4/6/11/12)")
    ap.add_argument("--min_conf", type=int, default=0, help="min confidence to keep a token")
    ap.add_argument("--dpi", type=int, default=300, help="PDF rasterization DPI")
    ap.add_argument("--poppler", default=None, help="poppler path (Windows only)")
    ap.add_argument("--regex_yaml", default=None, help="YAML with FIELD_REGEX / ROI / SMART_ROWS / COL_*")
    ap.add_argument("--pressure_unit", default="barg")
    ap.add_argument("--temperature_unit", default="C")
    ap.add_argument("--size_unit", default="mm")
    ap.add_argument("--amb_bar", type=float, default=1.01325)
    ap.add_argument("--treat_bar_as_barg", action="store_true")
    ap.add_argument("--preproc", choices=["bin","gray","raw","rescue"], default="bin")
    args = ap.parse_args()

    ocr_cfg = OcrConfig(lang=args.lang, oem=args.oem, psm=args.psm, min_conf=args.min_conf)
    norm_cfg = NormalizeConfig(
        pressure_unit=args.pressure_unit,
        temperature_unit=args.temperature_unit,
        size_unit=args.size_unit,
        amb_pressure_bar=args.amb_bar,
        treat_bar_as_barg=bool(args.treat_bar_as_barg),
    )
    res = ocr_datasheet(
        args.input, out_dir=args.out, ocr_cfg=ocr_cfg, norm_cfg=norm_cfg,
        regex_yaml=args.regex_yaml, dpi=args.dpi, poppler_path=args.poppler,
        preproc=args.preproc,
    )
    print(json.dumps(res["merged"], ensure_ascii=False, indent=2))