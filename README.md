# Тональность отзывов Amazon на ClearML

Проект по курсу MLOps for DevOps. Модель определяет, положительный отзыв или отрицательный (отзывы на английском). Вокруг модели собран весь цикл на ClearML: версии датасета, пайплайн на агенте, сравнение моделей, serving через Triton, blue-green и canary, мониторинг.

За основу взят пример курса [ya.camp.2025-clearml](https://github.com/levkovalenko/ya.camp.2025-clearml).

## Данные

Amazon Review Polarity — тот же `train.csv`, что в примере курса ([Kaggle](https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews)). Архив скачивается с зеркала fast.ai, там не нужен ключ Kaggle. Колонки: `Polarity` (1 — negative, 2 — positive), `Title`, `Review`.

Используются первые 30 000 строк, в ClearML это две версии датасета:

- 1.0 — `batch_0.csv`, 15 000 строк;
- 2.0 — наследует 1.0 и добавляет `batch_1.csv`, ещё 15 000 строк.

Перед обучением удаляются пустые отзывы, дубли и отзывы с противоречивыми метками. Затем данные делятся на train/validation/test в пропорции 60/20/20 (seed 42).

## Пайплайн и модели

`scripts/pipeline.py` создаёт пайплайн ClearML. Каждый шаг агент выполняет из очереди `cpu`:

1. `prepare` — чистка и split, результат сохраняется как датасет `Amazon reviews prepared`;
2. `blue` и `green` — TF-IDF + логистическая регрессия;
3. `compare` — выбирает модель по macro-F1 на validation.

| Модель | Параметры | Validation macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| blue | униграммы, 10k признаков, C=1 | 0.851 | 0.850 | 0.851 |
| green | 1–2-граммы, 20k признаков, C=4 | 0.874 | 0.867 | 0.868 |
| всегда «positive» | — | — | 0.340 | 0.514 |

Выигрывает green, в основном за счёт биграмм: модель видит сочетания вроде «not good». Обе модели публикуются в Model Registry.

## Serving

- ClearML Serving + Triton: TF-IDF работает в препроцессинге Serving, а классификатор выполняется в Triton как ONNX-модель на CPU;
- blue и green зарегистрированы на одном эндпоинте. `make release VERSION=green|blue` переключает их, `make canary GREEN=0.1` отправляет на green часть трафика;
- `services/gateway.py` — FastAPI-шлюз с эндпоинтами `/predict` и `/evaluate`, отдаёт метрики для Prometheus;
- `services/ui.py` — форма на Streamlit.

## Мониторинг

Prometheus собирает RPS, ошибки, задержку p95 и метрики Triton. Онлайн-качество (accuracy и macro-F1) считается по размеченным отзывам, которые отправляются в `/evaluate`. Дашборд лежит в Grafana. Алерты срабатывают на ошибки, задержку и падение macro-F1 и через Alertmanager уходят в webhook (`services/webhook.py`).

## Запуск на сервере

Проект целиком развёрнут на одном сервере Vultr за $10: 1 vCPU, 2 ГБ RAM, Ubuntu 24.04. Установка:

```sh
curl -fsSL https://raw.githubusercontent.com/r0m43k/MLops/main/deploy/vultr/setup.sh | bash
```

Установка занимает примерно 20 минут. Ход установки виден на `http://IP/status`. В конце скрипт печатает адреса и пароли и сохраняет их в `/root/mlops-access.txt`.

Как всё помещается в 2 ГБ:

- zram и swap;
- Triton пересобран только с ONNX-бэкендом: образ занимает 470 МБ вместо 17,5 ГБ;
- на время обучения serving останавливается.

Адреса после установки:

- `http://IP/` — ссылки на интерфейсы;
- `http://IP/ui/` — форма;
- `http://IP/api/docs` — API;
- `http://IP/grafana/` — Grafana;
- `http://IP:8080` — ClearML.

Команды на сервере (из `/home/mlops/MLops`):

```sh
make -f Makefile.vultr10 status
make -f Makefile.vultr10 verify
make -f Makefile.vultr10 release VERSION=blue
make -f Makefile.vultr10 canary GREEN=0.5
make -f Makefile.vultr10 load quality alert-demo
```

## Локальный запуск

Нужен Docker. Команды выполняются по порядку:

```sh
make bootstrap fetch server-up agent ingest pipeline
make serving-init serving-register serving-up app-up
make release VERSION=green
make verify
```

Тесты: `make test`.

## Структура

```
src/amazon_ml/     загрузка данных, split, обучение
scripts/           ingest, pipeline, worker, serving, проверки
services/          gateway, ui, webhook; serving/ — препроцессинг и Triton
infra/             docker compose, Prometheus, Grafana, Alertmanager
deploy/vultr/      установка на сервер
tests/
```
