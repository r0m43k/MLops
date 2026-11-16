import argparse
import json
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amazon_ml.common import ROOT, setup, state_read, state_update


def main():
    project = setup()
    from clearml import PipelineController, Task
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dataset-id")
    args = parser.parse_args()
    raw_id = args.raw_dataset_id or state_read()["raw_v2_id"]
    pipe = PipelineController(name="Amazon CPU pipeline", project=project, version="1.0",
                              add_pipeline_tags=True)
    pipe.add_parameter("raw_dataset_id", raw_id, description="Immutable explicit input version")
    pipe.set_default_execution_queue("cpu")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    template = Task.create(project_name=project, task_name="CPU stage template", task_type=Task.TaskTypes.data_processing,
                           repo="file://" + str(ROOT), commit=commit, script="scripts/worker.py",
                           working_directory=".", packages=(ROOT / "requirements.txt").read_text().splitlines())
    template.set_parameters({"General/stage": "prepare", "General/raw_dataset_id": raw_id,
                             "General/prepare_task_id": "", "General/version": "blue",
                             "General/blue_task_id": "", "General/green_task_id": ""})
    template.mark_stopped()
    pipe.add_step(name="prepare", base_task_id=template.id,
                  parameter_override={"General/stage": "prepare", "General/raw_dataset_id": "${pipeline.raw_dataset_id}"})
    for version in ("blue", "green"):
        pipe.add_step(name=version, base_task_id=template.id, parents=["prepare"],
                      parameter_override={"General/stage": "train", "General/version": version,
                                          "General/prepare_task_id": "${prepare.id}"})
    pipe.add_step(name="compare", base_task_id=template.id, parents=["blue", "green"],
                  parameter_override={"General/stage": "evaluate", "General/blue_task_id": "${blue.id}",
                                      "General/green_task_id": "${green.id}"})
    state_update(pipeline_task_id=pipe.id)
    # Controller stays local; every graph stage is enqueued and executed by Agent.
    pipe.start_locally(run_pipeline_steps_locally=False)
    pipe.wait()
    nodes = pipe.get_pipeline_dag()
    state_update(pipeline_nodes={name: {"task_id": node.job.task_id() if node.job else None,
                                       "executed": node.executed} for name, node in nodes.items()})
    if not pipe.is_successful():
        raise RuntimeError("Pipeline failed; see Agent log and ClearML graph")
    comparison = Task.get_task(task_id=nodes["compare"].job.task_id()).artifacts["result"].get()
    prepared_result = Task.get_task(task_id=nodes["prepare"].job.task_id()).artifacts["result"].get()
    state_update(**comparison, data_audit=prepared_result["audit"])
    # Fetch exact registry artifacts to this working tree, independent of Agent checkout.
    from clearml import InputModel, Dataset
    import shutil
    for version, model in comparison["models"].items():
        downloaded = InputModel(model_id=model["model_id"]).get_weights_package(return_path=True)
        shutil.copytree(downloaded, ROOT / "artifacts" / version, dirs_exist_ok=True)
    downloaded = Path(Dataset.get(dataset_id=comparison["prepared_dataset_id"]).get_local_copy())
    shutil.copytree(downloaded, ROOT / "data/demo", dirs_exist_ok=True)
    print(json.dumps(comparison["comparison"], indent=2))


if __name__ == "__main__":
    main()
