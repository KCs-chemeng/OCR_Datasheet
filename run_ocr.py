# -*- coding: utf-8 -*-
import json
from pathlib import Path
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

from ocr_pipeline import ocr_datasheet, OcrConfig, NormalizeConfig

if __name__ == "__main__":
    BASE = Path(__file__).parent.resolve()  # 어디서 실행해도 경로 안전
    res = ocr_datasheet(
        input_path=str(BASE / "samples" / "sample_datasheet.png"),
        out_dir=str(BASE / "out_run"),
        ocr_cfg=OcrConfig(lang="eng", oem=1, psm=6, min_conf=0),   # kor 미설치면 우선 eng만
        norm_cfg=NormalizeConfig(pressure_unit="barg", temperature_unit="C", size_unit="mm"),
        regex_yaml=str(BASE / "config" / "field_regex.yaml"),
        dpi=300,
        poppler_path=None
    )
    print(json.dumps(res["merged"], ensure_ascii=False, indent=2))
    print("Saved outputs to out_run/ (result.json, merged.csv, page_XX_ocr.tsv)")