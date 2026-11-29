import hashlib
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
folder = root / "data/source"
folder.mkdir(parents=True, exist_ok=True)
path = folder / "All_Beauty.json.gz"
expected = "a430509b38ff244fb75a84213e82ae64dc735158587687c80e86465d286bf22d"
if not path.exists():
    partial = path.with_suffix(".partial")
    subprocess.run(["curl", "--http1.1", "-fL", "--retry", "3", "--connect-timeout", "15", "--max-time", "600",
                    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/All_Beauty.json.gz",
                    "-o", str(partial)], check=True)
    if hashlib.sha256(partial.read_bytes()).hexdigest() != expected:
        raise RuntimeError("Source checksum differs; partial download preserved")
    partial.replace(path)
assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
print("Verified Amazon Beauty source", expected)
