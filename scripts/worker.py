"""Pipeline steps (prepare, train, compare). Run by the ClearML Agent."""
import json
import os
import sys
import subprocess
import platform
import resource
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amazon_ml.common import ROOT, setup, write_json


def get_result(task_id):
    from clearml import Task
    return Task.get_task(task_id=task_id).artifacts["result"].get()


def prepare_stage(task, args, project):
    from clearml import Dataset
    from amazon_ml.data import prepare, save_splits
    source = Dataset.get(dataset_id=args["raw_dataset_id"])
    folder = Path(source.get_local_copy())
    # A child version holds its parent's batches too: every batch_*.csv is the data.
    import pandas as pd
    batches = sorted(folder.glob("batch_*.csv"))
    if not batches:
        raise RuntimeError(f"No batch_*.csv in dataset {source.id}")
    rows = pd.concat([pd.read_csv(path, keep_default_na=False) for path in batches]).to_dict("records")
    splits, audit = prepare(rows)
    audit["raw_files"] = [path.name for path in batches]
    output = ROOT / "data/prepared" / task.id
    save_splits(splits, output)
    write_json(output / "manifest.json", dict(audit, raw_dataset_id=source.id, preparation_task_id=task.id))
    prepared = Dataset.create(dataset_project=project, dataset_name="Amazon reviews prepared",
                              dataset_version="2.0." + task.id[:8], parent_datasets=[source.id], output_uri=os.environ["CLEARML_FILES_HOST"])
    prepared.add_files(str(output), local_base_folder=str(output))
    prepared.upload()
    prepared.finalize()
    task.get_logger().report_table("Data audit", "split class counts", table_plot=__import__("pandas").DataFrame(audit["classes"]).fillna(0))
    return {"prepared_dataset_id": prepared.id, "raw_dataset_id": source.id, "audit": audit}


def train_stage(task, args):
    import pandas as pd
    from clearml import Dataset, OutputModel
    from amazon_ml.training import train, default_parameters
    prepared_id = get_result(args["prepare_task_id"])["prepared_dataset_id"]
    folder = Dataset.get(dataset_id=prepared_id).get_local_copy()
    output = ROOT / "artifacts" / args["version"]
    parameters = default_parameters(args["version"])
    task.connect(parameters, name="Model")
    metadata, results = train(folder, args["version"], output, params=parameters)
    metadata.update(training_task_id=task.id, prepared_dataset_id=prepared_id,
                    raw_dataset_id=get_result(args["prepare_task_id"])["raw_dataset_id"])
    write_json(output / "metadata.json", metadata)
    logger = task.get_logger()
    for split, values in results.items():
        for name in ("accuracy", "macro_f1", "balanced_accuracy", "majority_macro_f1"):
            logger.report_scalar(split, name, value=values[name], iteration=0)
        logger.report_confusion_matrix("Confusion matrix", split, matrix=values["confusion_matrix"],
                                       xlabels=["negative", "positive"], ylabels=["negative", "positive"])
        logger.report_table("Classification report", split, table_plot=pd.DataFrame(values["classification_report"]).T)
        logger.report_table("Predictions", split, table_plot=pd.read_csv(output / (split + "_predictions.csv")).head(30))
    model = OutputModel(task=task, name="sentiment-" + args["version"], framework="ONNX",
                        config_dict=metadata, tags=[args["version"], "cpu", "amazon-polarity"])
    model.set_upload_destination(os.environ["CLEARML_FILES_HOST"])
    model.update_weights_package(weights_path=str(output), auto_delete_file=False)
    task.flush(wait_for_uploads=True)
    return {"version": args["version"], "model_id": model.id, "training_task_id": task.id,
            "prepared_dataset_id": prepared_id, "metrics": results, "metadata": metadata}


def evaluate_stage(task, args):
    import pandas as pd
    blue = get_result(args["blue_task_id"])
    green = get_result(args["green_task_id"])
    assert blue["prepared_dataset_id"] == green["prepared_dataset_id"]
    assert blue["metadata"]["test_sha256"] == green["metadata"]["test_sha256"]
    # Choose on validation; test remains a final shared benchmark.
    chosen = max((blue, green), key=lambda m: m["metrics"]["validation"]["macro_f1"])
    comparison = [{"version": v["version"], "model_id": v["model_id"],
                   "validation_macro_f1": v["metrics"]["validation"]["macro_f1"],
                   "test_macro_f1": v["metrics"]["test"]["macro_f1"],
                   "test_accuracy": v["metrics"]["test"]["accuracy"]} for v in (blue, green)]
    task.get_logger().report_table("Model comparison", "same held-out test", table_plot=pd.DataFrame(comparison))
    return {"models": {"blue": blue, "green": green}, "chosen_version": chosen["version"],
            "prepared_dataset_id": blue["prepared_dataset_id"], "comparison": comparison,
            "selection_rule": "highest validation macro F1; test metrics reported but not used to select"}


def main():
    project = setup()
    from clearml import Task
    task = Task.init(project_name=project, task_name="pipeline worker", output_uri=True,
                     auto_connect_frameworks=False, auto_connect_arg_parser=False)
    args = {"stage": "prepare", "raw_dataset_id": "", "prepare_task_id": "", "version": "blue",
            "blue_task_id": "", "green_task_id": ""}
    task.connect(args, name="General")
    task.set_random_seed(42)
    environment = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
                   "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                   "pip_freeze": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()}
    task.upload_artifact("environment", artifact_object=environment)
    function = {"prepare": lambda: prepare_stage(task, args, project),
                "train": lambda: train_stage(task, args), "evaluate": lambda: evaluate_stage(task, args)}[args["stage"]]
    started = time.monotonic()
    result = function()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    task.upload_artifact("resource_usage", artifact_object={
        "elapsed_seconds": time.monotonic() - started,
        "max_process_rss_bytes": int(usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)),
        "user_cpu_seconds": usage.ru_utime, "system_cpu_seconds": usage.ru_stime,
        "scope": "single worker process peak; excludes Docker services and other processes"})
    task.upload_artifact("result", artifact_object=result)
    task.flush(wait_for_uploads=True)
    task.close()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
