import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amazon_ml.common import ROOT, setup, state_read, state_update, write_json
from amazon_ml.data import load_source


def main():
    project = setup()
    from clearml import Dataset
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "data/source/All_Beauty.json.gz"))
    parser.add_argument("--limit", type=int, default=30000)
    args = parser.parse_args()
    if state_read().get("raw_v2_id"):
        print("Existing dataset IDs (use a new state file for a new run):", state_read()["raw_v2_id"])
        return
    source = Path(args.source)
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha != "a430509b38ff244fb75a84213e82ae64dc735158587687c80e86465d286bf22d":
        raise ValueError("Source hash differs from verified full Amazon Beauty source; refusing incorrect provenance")
    rows, total = load_source(source, args.limit)
    provenance = {"source_url": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/All_Beauty.json.gz",
                  "source_sha256": source_sha,
                  "source_rows": total, "seed": 42, "sampling": "seeded reservoir, then seeded shuffle",
                  "selected_rows": len(rows), "rating_mapping": "1,2 negative0; 4,5 positive1; neutral3 excluded during preparation"}
    parent = []
    ids = {}
    for version, count in (("1.0", len(rows)//2), ("2.0", len(rows))):
        folder = ROOT / "data/raw" / version
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "reviews.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows[:count]))
        write_json(folder / "provenance.json", dict(provenance, version=version, rows=count,
                   change="initial half" if version == "1.0" else "append remaining sampled reviews; same reviews.jsonl path replaces parent file"))
        dataset = Dataset.create(dataset_project=project, dataset_name="Amazon Beauty raw",
                                 dataset_version=version, parent_datasets=parent, output_uri=os.environ["CLEARML_FILES_HOST"])
        dataset.add_files(str(folder), local_base_folder=str(folder))
        dataset.get_logger().report_table("Data preview", version,
                                         table_plot=__import__("pandas").DataFrame(rows[:10]))
        dataset.upload()
        dataset.finalize()
        parent = [dataset.id]
        ids["raw_v1_id" if version == "1.0" else "raw_v2_id"] = dataset.id
        print(version, dataset.id, count)
    state_update(**ids, source=provenance)


if __name__ == "__main__":
    main()
