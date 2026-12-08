"""Download and verify the OCR models before offline use."""

import hashlib
from pathlib import Path
from shutil import copyfileobj
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from ocr_onnx import MODELS, MODEL_DIRECTORY, model_files

MODEL_BASE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/"


def sha256(path):
    with path.open("rb") as model:
        return hashlib.file_digest(model, "sha256").hexdigest()


def prepare_onnx():
    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for (remote, digest), local in zip(MODELS.items(), model_files(MODEL_DIRECTORY)):
        if local.is_file() and sha256(local) == digest:
            print(f"Already prepared: {local.name}", flush=True)
            continue
        print(f"Downloading {local.name}", flush=True)
        with NamedTemporaryFile(dir=MODEL_DIRECTORY, suffix=".part", delete=False) as download:
            partial = Path(download.name)
        try:
            with urlopen(MODEL_BASE + remote, timeout=45) as response, partial.open("wb") as output:
                copyfileobj(response, output)
            if sha256(partial) != digest:
                raise RuntimeError(f"Checksum mismatch for {local.name}")
            partial.replace(local)
        finally:
            partial.unlink(missing_ok=True)


def prepare_paddle():
    from paddleocr import PaddleOCR
    from classifier import DETECTOR, ORIENTATION, RECOGNIZER

    PaddleOCR(
        device="cpu",
        text_detection_model_name=DETECTOR,
        text_recognition_model_name=RECOGNIZER,
        doc_orientation_classify_model_name=ORIENTATION,
        use_doc_orientation_classify=True,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


if __name__ == "__main__":
    if sys.version_info >= (3, 14):
        prepare_onnx()
    else:
        prepare_paddle()
    print("PP-OCRv5 models are ready.")
