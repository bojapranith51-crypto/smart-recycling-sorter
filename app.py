"""Smart Recycling Sorter: the website. All model code is in classifier.py."""
import base64
import io

from flask import Flask, jsonify, render_template, request

from classifier import PhotoError, WasteClassifier, open_photo

MAX_UPLOAD_MB = 12

# The colour tag and a short general tip for each material. Tips are advice, not model output.
MATERIALS = {
    "Cardboard": ("cardboard", "Flatten it and keep it dry. Greasy cardboard usually cannot be recycled."),
    "Food Organics": ("food", "Use a food waste bin or compost if you have one."),
    "Glass": ("glass", "Rinse bottles and jars. Drinking glasses and window glass are usually not accepted."),
    "Metal": ("metal", "Rinse cans and tins. Clean foil can often be recycled too."),
    "Miscellaneous Trash": ("misc", "This group is mixed waste, so it normally goes in general waste."),
    "Paper": ("paper", "Keep it clean and dry. Tissues and wet paper are usually not accepted."),
    "Plastic": ("plastic", "Check the symbol on the item. Bottles are widely accepted, films often are not."),
    "Textile Trash": ("textile", "Good clothes can be donated. Many areas have separate textile banks."),
    "Vegetation": ("vegetation", "Use a garden waste bin or compost."),
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
classifier = WasteClassifier()  # loaded once, when the app starts


@app.context_processor
def shared_values():
    return {"materials": MATERIALS, "settings": classifier.settings, "max_mb": MAX_UPLOAD_MB}


def read_upload():
    upload = request.files.get("photo")
    if upload is None or not upload.filename:
        raise PhotoError("No photo was chosen. Choose one first.")
    return open_photo(upload.read())


def photo_as_text(image):
    """A small copy of the photo inside the page itself, so nothing is saved on the server."""
    copy = image.copy()
    copy.thumbnail((900, 900))
    buffer = io.BytesIO()
    copy.save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/sort")
def sort_photo():
    image = read_upload()
    return render_template("result.html", result=classifier.classify(image), photo=photo_as_text(image))


@app.post("/api/sort")
def sort_photo_json():
    return jsonify(classifier.classify(read_upload()))


@app.get("/healthz")
def health():
    return {"status": "ok"}


def show_error(message, status):
    if request.path.startswith("/api/"):
        return jsonify({"error": message}), status
    return render_template("index.html", error=message), status


@app.errorhandler(PhotoError)
def bad_photo(error):
    return show_error(str(error), 400)


@app.errorhandler(413)
def too_large(_):
    return show_error(f"That file is too large. The limit is {MAX_UPLOAD_MB} MB.", 413)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
