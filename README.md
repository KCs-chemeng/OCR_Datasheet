# OCR Kit (Datasheet → OCR → JSON/CSV)

## Structure
```
ocr_kit/
├─ ocr_pipeline.py
├─ run_ocr.py
├─ requirements.txt
├─ config/
│  └─ field_regex.yaml
└─ samples/
   └─ sample_datasheet.png (put your file here)
```

## Install
```bash
pip install -r requirements.txt
```

- Install **Tesseract** on your OS (and Poppler for PDF on Windows).

## Run
```bash
python run_ocr.py
# or
python ocr_pipeline.py samples/sample_datasheet.png --out out_run --psm 6 --lang eng+kor --regex_yaml config/field_regex.yaml
```

Outputs go to `out_run/` (JSON, CSV, TSV).
