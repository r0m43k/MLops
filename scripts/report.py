"""Create/update a private draft in real ClearML Reports from completed results.

This uses the running server's reports API (2.23); no report is published/shared.
The Markdown snapshot and verified API identity are also saved as evidence.
"""
import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amazon_ml.common import ROOT, setup, state_read, state_update, write_json


def api(session, service, action, payload, version="2.23"):
    response = session.send_request(service, action, version=version, json=payload)
    try:
        body = response.json()
    except ValueError as error:
        raise RuntimeError(f"{service}.{action} returned invalid JSON (HTTP {response.status_code})") from error
    meta = body.get("meta", {})
    if response.status_code >= 400 or meta.get("result_code", 200) != 200:
        raise RuntimeError(f"{service}.{action} failed (HTTP {response.status_code}): "
                           f"{meta.get('result_msg', 'unknown API error')}")
    return body.get("data", {})


def render(state, web, task_data):
    models = state.get("models", {})
    if set(models) != {"blue", "green"} or not state.get("chosen_version"):
        raise RuntimeError("Completed blue/green pipeline results are missing; run make pipeline first")
    chosen = state["chosen_version"]
    expected = max(("blue", "green"), key=lambda name: models[name]["metrics"]["validation"]["macro_f1"])
    if chosen != expected:
        raise RuntimeError("chosen_version does not match the recorded validation macro-F1 rule")
    hashes = {models[name]["metadata"]["test_sha256"] for name in ("blue", "green")}
    dataset_ids = {models[name]["prepared_dataset_id"] for name in ("blue", "green")}
    if len(hashes) != 1 or len(dataset_ids) != 1:
        raise RuntimeError("Models do not share the same prepared Dataset ID and test SHA-256")
    lines = [
        "# Amazon Reviews: сравнение двух моделей",
        "",
        f"Снимок фактического запуска: {datetime.now(timezone.utc).isoformat()} UTC.",
        "",
        "Две модели TF-IDF + LogisticRegression обучены задачами ClearML Agent. "
        "Выбор сделан по **validation macro-F1**; общий test используется для итогового сравнения.",
        "",
        "| Версия | Validation macro-F1 | Test macro-F1 | Test accuracy | Test balanced accuracy | Majority macro-F1 | Model ID |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name in ("blue", "green"):
        item = models[name]
        validation, test = item["metrics"]["validation"], item["metrics"]["test"]
        values = (validation["macro_f1"], test["macro_f1"], test["accuracy"], test["balanced_accuracy"], test["majority_macro_f1"])
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
            raise RuntimeError("Invalid recorded metrics")
        label = name + (" (выбрана)" if name == chosen else "")
        lines.append("| " + label + " | " + " | ".join(f"{value:.6f}" for value in values)
                     + f" | [{item['model_id']}]({web}/models/{item['model_id']}) |")
    lines.extend([
        "", f"**Выбрана версия `{chosen}`**, поскольку её validation macro-F1 максимален "
        "среди этих двух заранее заданных конфигураций. Test не использован в коде выбора. "
        "Близость метрик сама по себе не доказывает статистически значимое превосходство.",
        "", "## Происхождение и воспроизводимость", "",
        f"Prepared Dataset ID: `{next(iter(dataset_ids))}`.",
        f"Test SHA-256: `{next(iter(hashes))}`.",
        f"Raw v1: `{state.get('raw_v1_id', 'missing')}` → raw v2: `{state.get('raw_v2_id', 'missing')}`.",
        "",
    ])
    for name in ("blue", "green"):
        item = models[name]
        task_id = item["training_task_id"]
        task = task_data[task_id]
        project = task["project"]
        commit = (task.get("script") or {}).get("version_num")
        lines.extend([
            f"### {name}", "",
            f"[Training Task `{task_id}`]({web}/projects/{project}/experiments/{task_id}/output/metrics/scalar). "
            f"Статус `{task.get('status')}`, commit `{commit or 'not recorded; see task script'}`.",
            "", "Параметры, фактически использованные обучением:", "", "```json",
            json.dumps(item["metadata"]["parameters"], ensure_ascii=False, indent=2), "```", "",
            "Per-class precision/recall/F1, confusion matrix и примеры предсказаний "
            "доступны в Plots/Scalars задачи. Сохранённый пакет модели содержит fitted vectorizer, "
            "ONNX-классификатор и metadata; загрузка по Model ID не переобучает векторизатор.", "",
        ])
        report = item["metrics"]["test"]["classification_report"]
        lines += ["| Класс (test) | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
        for label in ("0", "1"):
            metric = report[label]
            lines.append(f"| {label} | {metric['precision']:.6f} | {metric['recall']:.6f} | "
                         f"{metric['f1-score']:.6f} | {int(metric['support'])} |")
        lines += ["", "Confusion matrix, строки — истинный класс, столбцы — прогноз; порядок `[0,1]`:",
                  "", "```json", json.dumps(item["metrics"]["test"]["confusion_matrix"]), "```", ""]
    audit = state.get("data_audit", {})
    lines.extend([
        "## Данные и ограничения", "",
        "Данные — Amazon Review Polarity (тот же train.csv, что в учебном примере с Kaggle), "
        "первые строки train.csv двумя батчами. Метки готовые: Polarity 1 → negative 0, 2 → positive 1 "
        "(авторы набора взяли 1–2 звезды как negative, 4–5 как positive, 3 исключили). "
        "Seed 42, стратифицированный split 60/20/20 после удаления дубликатов и конфликтующих меток. "
        "TF-IDF fit выполнен только на train.", "",
        "Manifest подготовки:", "", "```json", json.dumps(audit, ensure_ascii=False, indent=2), "```", "",
        "Классы почти сбалансированы, поэтому accuracy близка к macro-F1; оба показаны вместе с majority baseline. "
        "Отзывы английские, до 2013 года; звёзды дают шумную proxy-разметку. "
        "Непересечение канонизированных текстов Review не исключает отзывы на один товар в разных частях split "
        "(идентификаторов товара в наборе нет).", "",
        "Этот отчёт подтверждает зарегистрированные эксперименты и их сравнение. "
        "Работа Serving/Triton, UI, выпусков и алертов доказывается отдельными фактическими запросами, "
        "счётчиками и логами; успешное обучение их не подтверждает.", "",
    ])
    return "\n".join(lines)


def main():
    setup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="Amazon Reviews: validation selection and shared test")
    args = parser.parse_args()
    state = state_read()
    models = state.get("models", {})
    if set(models) != {"blue", "green"}:
        raise RuntimeError("Pipeline not complete: evidence/state.json has no blue/green results")
    from clearml.backend_api.session import Session
    session = Session()
    tasks = {}
    for item in models.values():
        task_id = item["training_task_id"]
        task = api(session, "tasks", "get_by_id", {"task": task_id}, version="2.9")["task"]
        if task.get("status") not in ("completed", "published"):
            raise RuntimeError(f"Training task {task_id} is not complete: {task.get('status')}")
        tasks[task_id] = task
    # Reviewers open the report from their own browser: on a server, link to its public address.
    public_host = os.environ.get("PUBLIC_HOST", "").strip()
    web = (f"http://{public_host}:8080" if public_host
           else os.environ.get("CLEARML_WEB_HOST", "http://localhost:8080")).rstrip("/")
    markdown = render(state, web, tasks)
    payload = {"name": args.name, "report": markdown,
               "comment": "Private draft generated from completed Agent experiments; not published/shared.",
               "tags": ["amazon-reviews", "cpu", "model-comparison"]}
    report_id = state.get("report_task_id")
    if report_id:
        current = api(session, "reports", "get_all_ex", {"id": [report_id], "page": 0, "page_size": 1})["tasks"]
        if len(current) != 1 or current[0].get("status") != "created":
            raise RuntimeError("Existing report is unavailable or is not a draft; refusing to edit it")
        operation = "update"
        api(session, "reports", operation, dict(payload, task=report_id))
    else:
        operation = "create"
        project = tasks[models[state["chosen_version"]]["training_task_id"]]["project"]
        created = api(session, "reports", operation, dict(payload, project=project))
        report_id = created["id"]
        # Persist identity before verification so a retry updates this draft.
        state_update(report_task_id=report_id)
        # Server 2.0's create handler accepts report in its schema but only
        # creates metadata; persist Markdown explicitly via update as well.
        api(session, "reports", "update", dict(payload, task=report_id))
    found = api(session, "reports", "get_all_ex", {"id": [report_id], "page": 0, "page_size": 1})["tasks"]
    if len(found) != 1 or found[0].get("report") != markdown:
        raise RuntimeError("Report API read-back did not match the submitted Markdown")
    if found[0].get("status") != "created":
        raise RuntimeError("Report is not a draft; inspect status before editing/publishing")
    (ROOT / "evidence/report.md").write_text(markdown.rstrip() + "\n", encoding="utf-8")
    verified = {"report_task_id": report_id, "name": found[0]["name"], "status": found[0]["status"],
                "operation": operation, "verified_at": datetime.now(timezone.utc).isoformat(),
                "models": {name: item["model_id"] for name, item in models.items()},
                "chosen_version": state["chosen_version"], "web_reports": web + "/reports"}
    write_json(ROOT / "evidence/report-api.json", verified)
    state_update(report_task_id=report_id, report_verified=verified)
    print(json.dumps(verified, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
