"""Download the course dataset (Amazon Review Polarity) and verify its checksum."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from amazon_ml.data import SOURCE_FILE, SOURCE_SHA256, SOURCE_URL, file_sha256

folder = root / "data/source"
folder.mkdir(parents=True, exist_ok=True)
path = folder / SOURCE_FILE
if not path.exists():
    partial = path.with_suffix(".partial")
    # 688 MB; -C - resumes an interrupted download.
    subprocess.run(["curl", "--http1.1", "-fL", "--retry", "5", "--connect-timeout", "15", "--max-time", "1800",
                    "-C", "-", SOURCE_URL, "-o", str(partial)], check=True)
    if file_sha256(partial) != SOURCE_SHA256:
        raise RuntimeError("Source checksum differs; partial download preserved")
    partial.replace(path)
assert file_sha256(path) == SOURCE_SHA256
print("Verified Amazon Review Polarity source", SOURCE_SHA256)
