"""Makes the testing evidence for Milestone 3.

Run from the project folder:  python tests/evidence.py
It sends files to /api/sort, which uses the same code as the web page, prints the
results and saves them in tests/evidence.json.
"""
import io
import json
import platform
import statistics
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import MAX_UPLOAD_MB, app, classifier  # noqa: E402
from classifier import open_photo  # noqa: E402

PARITY = ROOT / "samples" / "parity"
UNSEEN = ROOT / "samples" / "unseen"
client = app.test_client()
failed = []


def send(data, name):
    files = {} if data is None else {"photo": (io.BytesIO(data), name)}
    reply = client.post("/api/sort", data=files, content_type="multipart/form-data")
    return reply.status_code, reply.get_json()


def check(ok, what):
    if not ok:
        failed.append(what)
    return "ok" if ok else "FAILED"


def cpu_name():
    if platform.system() == "Windows":
        import winreg
        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def parity():
    print("\n1. PARITY: the same photo in the notebook and in the app")
    rows = []
    for item in json.loads((PARITY / "notebook_probabilities.json").read_text(encoding="utf-8")):
        status, reply = send((PARITY / item["file"]).read_bytes(), item["file"])
        in_app = {row["label"]: row["probability"] for row in reply["ranking"]}
        gap = max(abs(in_app[name] - value) for name, value in item["probabilities"].items())
        top = max(item["probabilities"], key=item["probabilities"].get)
        ok = status == 200 and gap < 0.0005 and reply["label"] == top
        print(f"   {item['file']:<28} {top:<20} notebook {item['probabilities'][top]:.4f}  "
              f"app {in_app[top]:.4f}  largest gap {gap:.7f}  {check(ok, 'parity ' + item['file'])}")
        rows.append({"file": item["file"], "true_label": item["true_label"], "label": top,
                     "notebook": item["probabilities"][top], "app": in_app[top], "largest_gap": gap})

    # PNG and lossless WebP keep every pixel, so the answer must not change
    for kind in ("PNG", "WEBP"):
        copy = io.BytesIO()
        with Image.open(PARITY / rows[0]["file"]) as image:
            image.convert("RGB").save(copy, kind, lossless=True)
        status, reply = send(copy.getvalue(), "copy." + kind.lower())
        same = status == 200 and abs(reply["confidence"] - rows[0]["app"]) < 0.0005
        print(f"   The first photo saved as {kind} gives the same answer  {check(same, kind + ' upload')}")
    return rows


def unseen():
    print("\n2. UNSEEN: photos that are not from RealWaste")
    files = sorted(p for p in UNSEEN.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    rows = []
    for path in files:
        status, reply = send(path.read_bytes(), path.name)
        if check(status == 200, "unseen " + path.name) != "ok":
            print(f"   {path.name:<28} {reply['error']}")
            continue
        second = reply["ranking"][1]
        print(f"   {path.name:<28} {reply['label']:<20} {reply['confidence']:.1%}   "
              f"second: {second['label']} {second['probability']:.1%}"
              f"{'' if reply['is_sure'] else '   (shown as Not sure)'}")
        rows.append({"file": path.name, **reply})
    if len(files) < 3:
        check(False, "unseen: needs at least 3 photos in samples/unseen")
        print(f"   Found {len(files)}. Put at least 3 of your own photos in samples/unseen.")
    return rows


def invalid():
    print("\n3. INVALID: each one must give a message and not a crash")
    tiny = io.BytesIO()
    Image.new("RGB", (20, 20), "grey").save(tiny, "PNG")
    photo = next(PARITY.glob("*.jpg")).read_bytes()
    cases = [
        ("No file chosen", None, "", 400),
        ("A text file", b"this is not a photo", "notes.txt", 400),
        ("A text file renamed to .jpg", b"this is not a photo", "fake.jpg", 400),
        ("An empty .jpg file", b"", "empty.jpg", 400),
        ("Half of a real photo", photo[: len(photo) // 2], "broken.jpg", 400),
        ("A photo of 20 x 20 pixels", tiny.getvalue(), "tiny.png", 400),
        (f"A file over {MAX_UPLOAD_MB} MB", b"0" * ((MAX_UPLOAD_MB + 1) * 1024 * 1024), "huge.jpg", 413),
    ]
    rows = []
    for name, data, filename, expected in cases:
        status, reply = send(data, filename)
        message = (reply or {}).get("error", "")
        ok = status == expected and bool(message) and client.get("/healthz").status_code == 200
        print(f"   {name:<30} {status}  {message}  {check(ok, 'invalid ' + name)}")
        rows.append({"input": name, "status": status, "message": message})
    return rows


def speed(runs=30):
    print("\n4. SPEED: one prediction on the CPU")
    path = next(PARITY.glob("*.jpg"))
    data = path.read_bytes()
    batch = classifier.prepare(open_photo(data))

    def measure(action):
        action()  # the first run is slower, so it is not counted
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            action()
            times.append((time.perf_counter() - start) * 1000)
        return {"median_ms": statistics.median(times), "slowest_ms": max(times)}

    result = {
        "cpu": cpu_name(), "system": f"{platform.system()} {platform.release()}", "runs": runs,
        "model_only": measure(lambda: classifier.probabilities(batch)),
        "whole_request": measure(lambda: send(data, path.name)),
    }
    print(f"   {result['cpu']}, {result['system']}, {runs} runs")
    for key in ("model_only", "whole_request"):
        print(f"   {key:<14} median {result[key]['median_ms']:.1f} ms, slowest {result[key]['slowest_ms']:.1f} ms")
    return result


if __name__ == "__main__":
    results = {"parity": parity(), "unseen": unseen(), "invalid": invalid(), "speed": speed()}
    (ROOT / "tests" / "evidence.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved in tests/evidence.json")
    print("ALL CHECKS PASSED" if not failed else "NOT FINISHED:\n - " + "\n - ".join(failed))
    sys.exit(bool(failed))
