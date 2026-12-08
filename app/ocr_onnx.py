"""Run the PP-OCRv5 detector and recognizer with local ONNX files."""

import json
from pathlib import Path
import sys
from unicodedata import bidirectional

MODELS = {
    "det/ch_PP-OCRv5_det_server.onnx": "0f8846b1d4bba223a2a2f9d9b44022fbc22cc019051a602b41a7fda9667e4cad",
    "rec/arabic_PP-OCRv5_rec_mobile.onnx": "c1192e632d0baa9146ae5b756a0e635e3dc63c1733737ebfd1629e87144e9295",
}
MODEL_DIRECTORY = Path(__file__).resolve().parent / "models" / "ppocr-onnx"


def model_files(directory):
    return [directory / Path(name).name for name in MODELS]


def text_lines(result):
    if result.txts is None or result.boxes is None:
        return []
    regions = []
    for box, text in zip(result.boxes, result.txts):
        left, top = box.min(axis=0)
        _, bottom = box.max(axis=0)
        regions.append(((top + bottom) / 2, left, bottom - top, text))

    rows = []
    for region in sorted(regions, key=lambda item: (item[0], item[1])):
        y, _, height, _ = region
        if rows:
            row_y, _, row_height, _ = rows[-1][0]
            if abs(y - row_y) <= 0.5 * min(height, row_height):
                rows[-1].append(region)
                continue
        rows.append([region])

    lines = []
    for row in rows:
        directions = [bidirectional(character) for _, _, _, text in row for character in text]
        rtl = directions.count("R") + directions.count("AL") > directions.count("L")
        lines.append(" ".join(region[3] for region in sorted(row, key=lambda item: item[1], reverse=rtl)))
    return lines


def read_document(document, destination, models):
    from PIL import Image, ImageOps
    from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

    detector, recognizer = model_files(models)
    engine = RapidOCR(params={
        "Global.use_cls": False,
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV5,
        "Det.model_type": ModelType.SERVER,
        "Det.model_path": str(detector),
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.MOBILE,
        "Rec.lang_type": LangRec.ARABIC,
        "Rec.model_path": str(recognizer),
    })

    def recognize(image, page_index):
        result = engine(image, use_cls=False)
        lines = text_lines(result)
        (destination / f"{page_index}_res.json").write_text(
            json.dumps({"page_index": page_index, "rec_texts": lines}, ensure_ascii=False),
            encoding="utf-8",
        )

    if document.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        with pdfium.PdfDocument(document) as pdf:
            for index in range(len(pdf)):
                page = pdf[index]
                try:
                    bitmap = page.render(scale=200 / 72)
                    try:
                        with bitmap.to_pil().convert("RGB") as image:
                            recognize(image, index)
                    finally:
                        bitmap.close()
                finally:
                    page.close()
    else:
        with Image.open(document) as source:
            for index in range(getattr(source, "n_frames", 1)):
                source.seek(index)
                with ImageOps.exif_transpose(source).convert("RGB") as image:
                    recognize(image, index)


if __name__ == "__main__":
    read_document(*(Path(arg) for arg in sys.argv[1:]))
