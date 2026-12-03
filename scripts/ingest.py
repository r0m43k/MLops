"""Upload the raw data to ClearML as two dataset versions, as in the course notebook.

Like ya.camp.2025-clearml/mlops-example/1.upload_dataset.ipynb: train.csv is cut into
consecutive batches, and each batch becomes a child version that inherits the
previous files (1.0 = batch_0; 2.0 = batch_0 + batch_1).
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amazon_ml.common import ROOT, setup, state_read, state_update, write_json
from amazon_ml.data import SOURCE_FILE, SOURCE_SHA256, SOURCE_URL, file_sha256, load_source


def main():
    project = setup()
    import pandas as pd
    from clearml import Dataset
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "data/source" / SOURCE_FILE))
    parser.add_argument("--batch-size", type=int, default=15000,
                        help="Rows per dataset version (the reference uses 25 000; 15 000 fits 2 GB RAM)")
    args = parser.parse_args()
    if state_read().get("raw_v2_id"):
        print("Existing dataset IDs (use a new state file for a new run):", state_read()["raw_v2_id"])
        return
    source = Path(args.source)
    source_sha = file_sha256(source)
    if source_sha != SOURCE_SHA256:
        raise ValueError("Source hash differs from the verified Amazon Review Polarity archive; refusing incorrect provenance")
    rows = load_source(source, 2 * args.batch_size)
    provenance = {"source_url": SOURCE_URL, "source_sha256": source_sha,
                  "source_file": "amazon_review_polarity_csv/train.csv",
                  "same_as": "kaggle.com/datasets/kritanjalijain/amazon-reviews (train.csv)",
                  "columns": "Polarity, Title, Review (CSV without header)",
                  "selection": f"first {len(rows)} rows of train.csv in two consecutive batches",
                  "selected_rows": len(rows), "label_mapping": "Polarity 1 -> negative 0; 2 -> positive 1"}
    folder = ROOT / "data/raw"
    folder.mkdir(parents=True, exist_ok=True)
    parent = []
    ids = {}
    for index, version in enumerate(("1.0", "2.0")):
        batch = pd.DataFrame(rows[index * args.batch_size:(index + 1) * args.batch_size])
        name = f"batch_{index}.csv"
        batch.to_csv(folder / name, index=False)
        write_json(folder / "provenance.json", dict(provenance, version=version, rows=len(rows[:(index + 1) * args.batch_size]),
                   change="first batch of train.csv" if index == 0 else
                          "adds the next batch; batch_0.csv is inherited from the parent version"))
        dataset = Dataset.create(dataset_project=project, dataset_name="Amazon reviews raw",
                                 dataset_version=version, parent_datasets=parent,
                                 description="Amazon Review Polarity train.csv (the Kaggle amazon-reviews data)",
                                 output_uri=os.environ["CLEARML_FILES_HOST"])
        dataset.add_files(str(folder / name), local_base_folder=str(folder))
        dataset.add_files(str(folder / "provenance.json"), local_base_folder=str(folder))
        logger = dataset.get_logger()
        logger.report_table("Data preview", version, table_plot=batch.head(10))
        distribution = batch.Polarity.value_counts().sort_index()
        logger.report_histogram(title="Polarity distribution", series=name, values=distribution.values,
                                xlabels=[f"{value} ({'negative' if value == 1 else 'positive'})"
                                         for value in distribution.index])
        dataset.upload()
        dataset.finalize()
        parent = [dataset.id]
        ids["raw_v1_id" if version == "1.0" else "raw_v2_id"] = dataset.id
        print(version, dataset.id, len(batch), "rows added")
    state_update(**ids, source=provenance)


if __name__ == "__main__":
    main()
