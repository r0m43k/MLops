# Тональность отзывов Amazon на ClearML

Проект по курсу MLOps for DevOps, основа — [ya.camp.2025-clearml](https://github.com/levkovalenko/ya.camp.2025-clearml).

## Данные

Amazon Review Polarity (`train.csv` из примера курса), первые 30 000 строк. В ClearML две версии датасета: 1.0 — 15 000 строк, 2.0 — плюс ещё 15 000. Split 60/20/20.

## Пайплайн

Агент, очередь `cpu`: prepare → blue / green → compare.

| Модель | Признаки | Test macro-F1 |
|---|---|---|
| blue | TF-IDF, униграммы | 0.850 |
| green | TF-IDF, 1–2-граммы | 0.867 |

Классификатор — LogisticRegression, лучшая модель выбирается по validation.

## Serving и мониторинг

ClearML Serving + Triton (ONNX), blue-green и canary, FastAPI-шлюз, Streamlit. Prometheus, Grafana, Alertmanager.

## Запуск

Сервер на Ubuntu 24.04, 1 vCPU / 2 ГБ:

```sh
curl -fsSL https://raw.githubusercontent.com/r0m43k/MLops/main/deploy/vultr/setup.sh | bash
```

Адреса и пароли сохраняются в `/root/mlops-access.txt`.

Локально в Docker:

```sh
make bootstrap fetch server-up agent ingest pipeline
make serving-init serving-register serving-up app-up
make release VERSION=green
```
