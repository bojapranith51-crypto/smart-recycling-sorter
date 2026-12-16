"""Everything about the model: opening a photo, preparing it and predicting.

There is no Flask code here, so the model can be tested without the website.
"""
import io
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
PHOTO_FORMATS = ["JPEG", "PNG", "WEBP"]
MIN_SIDE = 48
MAX_PIXELS = 50_000_000


class PhotoError(ValueError):
    """The upload cannot be used. The text is shown to the user."""


def open_photo(data):
    """Turn uploaded bytes into an RGB photo, or raise PhotoError."""
    if not data:
        raise PhotoError("That file is empty. Choose a different photo.")
    try:
        with Image.open(io.BytesIO(data), formats=PHOTO_FORMATS) as image:
            width, height = image.size
            if min(width, height) < MIN_SIDE:
                raise PhotoError(
                    f"That photo is only {width} x {height} pixels. "
                    f"Each side needs at least {MIN_SIDE}."
                )
            if width * height > MAX_PIXELS:
                raise PhotoError("That photo has too many pixels. The limit is 50 megapixels.")
            image.load()
            image = ImageOps.exif_transpose(image)  # phone photos can be stored sideways
            if image.mode in ("RGBA", "LA") or "transparency" in image.info:
                image = image.convert("RGBA")
                white = Image.new("RGBA", image.size, "white")
                image = Image.alpha_composite(white, image)
            return image.convert("RGB")
    except PhotoError:
        raise
    except Exception as error:  # Pillow raises many different errors for bad files
        raise PhotoError(
            "That file could not be read as a photo. Use a JPG, PNG or WebP file."
        ) from error


class WasteClassifier:
    def __init__(self, folder=ARTIFACTS):
        folder = Path(folder)
        if not (folder / "waste_resnet18.onnx").is_file():
            raise SystemExit("There is no model in artifacts/ yet. Run the notebook in notebook/ first.")
        self.labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
        self.settings = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("ORT_THREADS", 0))  # 0 = use all cores
        self.session = ort.InferenceSession(
            str(folder / "waste_resnet18.onnx"), options, providers=["CPUExecutionProvider"]
        )
        if self.session.get_outputs()[0].shape[-1] != len(self.labels):
            raise RuntimeError("labels.json does not match the model. Export both files again.")

    def prepare(self, image):
        """Same steps as evaluation_transform in the notebook."""
        size = self.settings["image_size"]
        small = image.resize((size, size), Image.Resampling.BILINEAR)
        pixels = np.asarray(small, dtype=np.float32) / 255.0
        mean = np.array(self.settings["mean"], dtype=np.float32)
        std = np.array(self.settings["std"], dtype=np.float32)
        return ((pixels - mean) / std).transpose(2, 0, 1)[np.newaxis]

    def probabilities(self, batch):
        """Run the network and change its nine scores into probabilities (softmax)."""
        scores = self.session.run(None, {"image": batch})[0][0].astype(np.float64)
        powers = np.exp(scores - scores.max())
        return powers / powers.sum()

    def classify(self, image):
        values = self.probabilities(self.prepare(image))
        ranking = [
            {"label": self.labels[i], "probability": float(values[i])}
            for i in np.argsort(values)[::-1]
        ]
        return {
            "label": ranking[0]["label"],
            "confidence": ranking[0]["probability"],
            "is_sure": ranking[0]["probability"] >= self.settings["confidence_limit"],
            "ranking": ranking,
        }
