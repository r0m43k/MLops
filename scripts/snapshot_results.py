"""Publish only a local, evidence-backed handoff summary (no network writes)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
folder = root / "evidence"


def read(name):
    return json.loads((folder / name).read_text())


state = read("state.json")
verification = read("verification.json")
restart = read("restart.json")
monitoring = read("monitoring-final.json")
rollout = read("rollout.json")
reproduction = read("reproduction.json")
assert verification["result"] == "passed" and restart["verified"] and rollout["verified"]
assert monitoring["all_demo_transitions_received"] and monitoring["load"]["errors"] == 0
assert reproduction["metrics_identical"]
for version in ("blue", "green"):
    assert verification["checks"]["model_" + version]["model_id"] == state["models"][version]["model_id"]
summary = {"checked_at": verification["checked_at"], "criteria": {str(i): "проверено на стенде" for i in range(4, 10)},
           "criterion_10": "материалы реализованы; пробная защита ожидает ответов студента",
           "ids": {key: state[key] for key in ("raw_v1_id", "raw_v2_id", "prepared_dataset_id", "pipeline_task_id", "serving_task_id", "report_task_id")},
           "models": {version: {"id": item["model_id"], "training_task_id": item["training_task_id"]}
                      for version, item in state["models"].items()},
           "comparison": state["comparison"], "chosen_version": state["chosen_version"],
           "training_commit": reproduction["commit"], "restart": restart,
           "monitoring_checked_at": monitoring["checked_at"], "live_quality": monitoring["quality"],
           "load": monitoring["load"], "blocked_components": [],
           "limitations": ["mock defense not conducted", "Linux host transfer not tested",
                           "English Amazon reviews up to 2013 (Amazon Review Polarity); star-derived labels; exact dedup is not a product group split"]}
(folder / "run-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
lines = ["# Фактические результаты стенда", "", f"Сквозная проверка: `{verification['checked_at']}`.", "",
         "| Критерий | Статус | Доказательство |", "|---|---|---|",
         "| 4: ClearML, tracking, две версии | Проверено на стенде | raw 15 000 → 30 000, parent v1 → v2 |",
         "| 5: Agent + preparation pipeline | Проверено на стенде | mac-cpu-worker, очередь cpu; все шаги completed |",
         "| 6: обучение и сравнение | Проверено на стенде | две модели, общий test, Reports; reproduce по ID совпал |",
         "| 7: Serving + UI | Проверено на стенде | настоящая форма Streamlit и API; Model ID в ответе |",
         "| 8: Triton + стратегии | Проверено на стенде | local/API parity, native counters, canary и rollback |",
         "| 9: мониторинг, качество, alert | Проверено на стенде | свежие label evaluation, нагрузка, webhook firing/resolved |",
         "| 10: знание на уровне преподавателя | Материалы реализованы; защита ещё не проверена | требуется ответ студента на вопросы |", "",
         "Заблокированных технических компонентов сейчас нет. Это не гарантия оценки: устная защита остаётся отдельной частью.", "",
         "## Реальные ID", "", "| Объект | ID |", "|---|---|"]
for label, value in summary["ids"].items():
    lines.append(f"| {label} | `{value}` |")
for version, item in summary["models"].items():
    lines += [f"| {version} model | `{item['id']}` |", f"| {version} training task | `{item['training_task_id']}` |"]
lines += ["", f"Commit обучения: `{summary['training_commit']}`. Task также хранит автоматический script diff; для воспроизведения нужны оба.",
          "", "## Эксперименты", "", "| Модель | Validation macro-F1 | Test macro-F1 | Test accuracy |", "|---|---:|---:|---:|"]
for item in state["comparison"]:
    lines.append(f"| {item['version']} | {item['validation_macro_f1']:.6f} | {item['test_macro_f1']:.6f} | {item['test_accuracy']:.6f} |")
q = monitoring["quality"]
load = monitoring["load"]
lines += ["", "## Живой сервис", "",
          f"Мониторинг измерен `{monitoring['checked_at']}`: {q['submitted']} новых размеченных отзывов, "
          f"accuracy **{q['accuracy']:.3f}**, macro-F1 **{q['macro_f1']:.6f}**. Истинные метки получены из рейтингов frozen test; "
          "источник, hash, seed и время запросов сохранены в monitoring-final.json. PromQL macro-F1 совпал с расчётом из HTTP-ответов.", "",
          f"Нагрузка: {load['requests']} запросов, concurrency {load['concurrency']}, ошибок **{load['errors']}**, "
          f"client p95 **{load['p95_seconds']:.4f} с**, throughput **{load['requests_per_second']:.2f} запросов/с** во время этой серии. "
          "Это отдельное измерение от p95 bucket histogram и усреднённого RPS за 2 минуты в Prometheus.", "",
          "Отдельный demo threshold доставил firing и resolved с одним fingerprint/startsAt; метки и ответы модели не менялись.", "",
          "Canary / blue-green / rollback:", "", "| Шаг | Наблюдалось |", "|---|---|"]
for step in rollout["steps"]:
    lines.append(f"| {step['step']} | `{json.dumps(step['observed'])}` |")
lines += ["", f"Полный `make stop → make start → make verify` занял **{restart['elapsed_seconds']:.1f} с**; "
          "Dataset/Task/Model IDs, модели и выпуск сохранены. Все порты снова отвечают. "
          "Проверка: [restart.json](../evidence/restart.json).", "",
          "## Доказательства и подготовка", "",
          "[Сквозная проверка](../evidence/verification.json), [parity и Triton counters](../evidence/parity.json), "
          "[выпуски](../evidence/rollout.json), [мониторинг](../evidence/monitoring-final.json), "
          "[повтор обучения](../evidence/reproduction.json), [Reports read-back](../evidence/report-api.json).", "",
          "Материалы: [9-минутный сценарий](defense.md), [вопросы с короткими ответами](questions.md). "
          "Перед созвоном выполнить make start, make verify и свежие make load / make quality / make alert-demo, "
          "затем пройти пробную защиту по одному вопросу.", "",
          "Ограничения: Linux-перенос не запускался; метки Polarity выведены из звёзд и шумные; оценка относится к английским отзывам Amazon до 2013 года. "
          "Нормализованные дубли удалены, общие товары/авторы и близкие формулировки между частями не исключены.", ""]
(root / "docs/results.md").write_text("\n".join(lines))
print("Wrote local docs/results.md and evidence/run-summary.json from verified artifacts")
