# Amazon Reviews: ClearML → Serving → Triton на Mac

Локальный CPU-проект для курса [MLOps for DevOps](https://mlops-for-devops-a2bd39.gitlab.io/), основанный на подходах [учебного примера](https://github.com/levkovalenko/ya.camp.2025-clearml). Модель классифицирует **английские** отзывы. Оценка 10 зависит также от самостоятельных ответов на защите; наличие кода не подтверждает этот уровень.

Код: [r0m43k/MLops](https://github.com/r0m43k/MLops). **Сдача: доступ преподавателя к стенду на Vultr + GitHub с кодом**; локальный стенд на Mac — запасной вариант для созвона. [Порядок сдачи и сообщение преподавателю](docs/submission.md).

### Облачный стенд: Vultr за $10

Все компоненты 4–9 работают на одном сервере **Vultr Cloud Compute: 1 vCPU, 2 ГБ RAM, 55 ГБ SSD, $10 в месяц** (Ubuntu 24.04 или новее: проверено на 24.04 и на настоящем Vultr с 26.10). Установка выполняется одной командой и занимает 15–20 минут:

```sh
curl -fsSL https://raw.githubusercontent.com/r0m43k/MLops/main/deploy/vultr/setup.sh | bash
```

Преподаватель открывает по HTTP с логином: ClearML — `http://IP:8080`; Streamlit, API, Grafana, Prometheus и Alertmanager — `http://IP/`. Чтобы стек поместился в 2 ГБ, Triton ужат с 17,5 ГБ до 470 МБ (только CPU ONNX backend). Сервер использует zram и swap, вычисления ограничены одним потоком, обучение идёт при временно остановленном inference. Пошагово: [docs/vultr10.md](docs/vultr10.md), команды — `Makefile.vultr10`. Есть также [профиль для ВМ с 8 ГБ](docs/budget.md).

Для первой установки: `git clone https://github.com/r0m43k/MLops.git`, `cd MLops`, затем команды раздела «Сборка с нуля». Для уже собранного стенда на этом Mac — команды ниже. ID в `docs/results.md` относятся к проверенному локальному запуску; новый запуск создаст собственные ID.

## Архитектура

```mermaid
flowchart LR
  D[Amazon Review Polarity, train.csv] --> V[ClearML Dataset v1 → v2]
  V --> P[Pipeline controller]
  P --> Q[Queue cpu → Agent на Mac]
  Q --> T[Prepare → train blue / green → compare]
  T --> M[ClearML Model Registry + Fileserver]
  M --> S[ClearML Serving: fitted TF-IDF + native canary router]
  U[Streamlit :8501] --> G[FastAPI gateway :8090]
  G --> S
  S --> R[Triton :8000 / :8001: ONNX classifier, CPU]
  G --> O[Prometheus → Grafana]
  R --> O
  O --> A[Alertmanager → local webhook :8091]
```

ClearML Server использует MongoDB, Redis и Elasticsearch. Контроллер пайплайна работает локально; **каждый его шаг выполняет Agent из очереди `cpu`**, включая обучение. Agent извлекает локальный Git-репозиторий по закреплённому commit; публикация на GitHub не требуется. Он использует подготовленный `.venv`; параметры и фактическое окружение сохранены в Task. Triton выполняет только численный ONNX-классификатор; тот же сохранённый TF-IDF, что при обучении, преобразует текст в Serving.

Проверенное железо: Apple Silicon ARM64, RAM 16 GiB, Docker VM около 8 GiB. Server/Serving/Triton работают через `linux/amd64`, остальные сервисы — ARM64. GPU и платные ресурсы не нужны. Версии, digest, проверка реального ONNX inference и исправление upstream helper описаны в [совместимости Triton](docs/triton-compatibility.md).

## Уже подготовленный стенд

Из каталога `/Users/rm/mlops-amazon`:

```sh
make start
make status
make verify
make load
make quality QUALITY_SEED=43
```

`start` сохраняет данные, модели и выбранную версию; обучения не запускает. `verify` сравнивает локальные и опубликованные предсказания обеих моделей, проверяет счётчики Triton, отправляет форму Streamlit в настоящий API и проверяет ClearML/мониторинг. Вывод и фактические ID находятся в `evidence/`.

| Что открыть | Адрес / место |
|---|---|
| ClearML | http://localhost:8080 — пользователь и пароль `CLEARML_UI_USER` / `CLEARML_UI_PASSWORD` в локальном `.env` |
| Версии данных | Datasets → **MLOps Amazon → Amazon reviews raw**, версии 1.0 и 2.0; prepared — **Amazon reviews prepared** |
| Pipeline | Pipelines → **Amazon CPU pipeline**, завершённый run из `make status` |
| Worker / queue | Workers & Queues → **mac-cpu-worker**, **cpu** |
| Модели и эксперименты | Model ID → Training Task; таблица сравнения и ссылки в Reports → **Amazon Reviews: validation selection and shared test** |
| Serving | Service Task ID из `make status`, Configuration → model endpoints; `scripts/deploy_serving.py status` |
| Интерфейс | http://localhost:8501 |
| API документация | http://localhost:8090/docs |
| Grafana | http://localhost:3000/d/sentiment — **Amazon Sentiment** |
| Prometheus / Alertmanager | http://localhost:9090 / http://localhost:9093 |
| Доставленные уведомления | http://localhost:8091/notifications и `evidence/notifications.jsonl` |

`scripts/deploy_serving.py` запускается через `.venv/bin/python`. Credentials остаются в `.env`; `bootstrap` создаёт из них игнорируемую конфигурацию `infra/secrets/`. Порты опубликованы только на loopback. Код опубликован в GitHub с сохранением истории экспериментов; сервисы пока работают локально.

## Критерии и доказательства

| Уровень | Реализация / команда или экран | Фактический результат |
|---|---|---|
| 4 | Server, tracking, Datasets → Dependencies | Связанные raw 1.0 / 2.0: `batch_0.csv` → + `batch_1.csv`, **15 000 → 30 000** строк, родитель v1 закреплён в v2; `evidence/state.json` |
| 5 | `make pipeline`, граф и worker в ClearML | Prepare и остальные шаги выполнены **mac-cpu-worker** из **cpu** с явным raw Dataset ID; `verification.json` |
| 6 | Reports, Task Scalars / Plots / Artifacts / Models | Один test, 5 998 отзывов; macro-F1 blue **0.850348**, green **0.867324**. Выбрана green по validation **0.873512** (стенд Vultr); `report.md` |
| 7 | Streamlit и `curl` ниже | Реальная форма → gateway → Serving → ответ с Model ID; `ui-flow.json` |
| 8 | `make canary`, `make release`, `make rollback`, `make verify` | Canary 10%: **9/100 green**, 50%: **44/100 green**; переключение и откат подтверждены; Triton +20 успешных запросов на каждую модель; `rollout.json`, `parity.json` |
| 9 | `make load`, `make quality`, `make alert-demo`; Grafana, webhook | Реализованы RPS, errors, p95, labelled accuracy/macro-F1, алерты. Исторические firing/resolved доставлены; актуальные проверки — `monitoring-final.json` и `verification.json` |
| 10 | [Сценарий на 9 минут](docs/defense.md), [вопросы и ответы](docs/questions.md) | Подготовлено. **Пробная защита с ответами студента ещё не проведена** |

Таблица описывает проверенные технические результаты, а не гарантированную оценку преподавателя. Новый запуск требует свежей проверки. Статусы и ограничения записаны в [результатах стенда](docs/results.md).

## Живая демонстрация

Тот же текст можно ввести в Streamlit и отправить из терминала:

```sh
curl -sS http://localhost:8090/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"The product arrived quickly and works perfectly."}'
make release VERSION=blue
make canary GREEN=0.1
make canary GREEN=0.5
make release VERSION=green
make rollback
make release VERSION=green
make alert-demo
```

Каждая команда выпуска ждёт применения конфигурации и проверяет фактические версии. Canary проверяет долю на серии запросов со статистическим допуском; blue-green использует веса `[1,0]` / `[0,1]` того же штатного router. Это две стратегии, реализованные одним механизмом Serving, без sticky sessions. Полный автоматический повтор: `.venv/bin/python scripts/rollout_demo.py`. Демонстрационный алерт автоматически восстанавливается через 45 секунд; доставка firing/resolved видна в webhook.

## Данные, метрики и воспроизведение

Датасет тот же, что в учебном примере [ya.camp.2025-clearml](https://github.com/levkovalenko/ya.camp.2025-clearml): Kaggle [Amazon reviews](https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews), то есть **Amazon Review Polarity** (3,6 млн отзывов в `train.csv`, колонки `Polarity, Title, Review`). Архив берётся без ключей Kaggle с публичного зеркала fast.ai: `amazon_review_polarity_csv.tgz`, 688 339 454 байта, SHA-256 `d2a3ee7a214497a5d1b8eaed7c8d7ba2737de00ada3b0ec46243983efa100361`. Как в `1.upload_dataset.ipynb`, версии — последовательные батчи `train.csv`: v1.0 — первые 15 000 строк, v2.0 наследует их и добавляет следующие 15 000.

Метки готовые: **Polarity 1 → negative 0**, **2 → positive 1** (авторы набора взяли 1–2 звезды как negative, 4–5 как positive, 3 исключили). Текст — `Review`, без заголовка. До split исключены пустые тексты, точные нормализованные дубли и группы с конфликтующими метками. Стратифицированный split **60/20/20**, seed 42; пересечение SHA-256 идентичностей между всеми тремя частями — **0**. Итог: 29 987 уникальных отзывов; train 17 992, validation 5 997, test 5 998 (2 913 negative / 3 085 positive). Похожие тексты и отзывы на один товар в разных частях возможны: это оценка на отзывах того же набора, не гарантия на новых товарах/языках. [Подробный разбор источников](docs/source-review.md).

Классы почти сбалансированы, но основная метрика всё равно macro-F1; дополнительно есть accuracy, balanced accuracy, precision/recall и confusion matrix. Majority baseline macro-F1 **0.339645**. TF-IDF обучается только на train, отрицания сохраняются. Выбор между blue и green сделан по validation, test общий и не используется для выбора.

```sh
make reproduce                         # по ID выбранной модели → clone training Task → queue cpu
make reproduce MODEL_ID=<model_id>     # ID из локального ClearML Registry
```

Повтор проверяет test hash, параметры и все метрики; новый Task и Model получают собственные ID. Для воспроизведения важны **commit вместе с сохранённым Task script diff**, данные, параметры, зависимости и платформа. Runtime artifact `environment` хранит Python, архитектуру, commit и pip freeze. На другом хосте сначала требуется установка окружения; битовое совпадение между платформами не обещается.

Online quality считается **только на отзывах с известной истинной меткой**, поданных в `/evaluate`: ground truth — метка Polarity из frozen test, имя и hash файла фиксируются. Окно Prometheus — 5 минут, performance — 2 минуты; метрики разделяются по Model ID. Это benchmark трафик, не неизвестное качество произвольных запросов пользователя. Повторный sample ID одной модели не увеличивает счётчик. После перезапуска gateway счётчики начинают новое окно, SQLite сохраняет дедупликацию; `QUALITY_SEED=44` позволяет подать другую воспроизводимую выборку. [Мониторинг и PromQL](infra/monitoring/README.md).

## Сборка с нуля и остановка

Для текущего репозитория, Docker Desktop и доступной сети команды выполняются **последовательно**:

```sh
make bootstrap
make fetch
make server-up
make agent
make ingest
make pipeline
make serving-init
make serving-register
make serving-up
make app-up
make report
make test
make verify
make release VERSION=green
make load
make quality QUALITY_SEED=43
```

`ingest` повторно использует уже записанные raw ID. `pipeline` намеренно создаёт новый запуск и Model ID, после него нужны `serving-register` и `report`. В этом локальном проекте Agent должен иметь доступ к `file://` Git-репозиторию на этом Mac; облачных учётных данных нет.

```sh
make stop       # останавливает Agent, удаляет контейнеры, сохраняет volumes и локальные файлы
make start      # восстанавливает сервисы и Agent; версии данных и модели остаются прежними
make verify
```

Не используйте `down -v`: в Docker volumes находятся ClearML DB/Fileserver и Prometheus. Локальные `.env`, `evidence/state.json`, `data/` и volumes нужно сохранять вместе со стендом; они не входят в Git. Для защиты с этого Mac перенос не требуется. Развёртывание на Linux-сервере — [docs/vultr10.md](docs/vultr10.md).

Перед созвоном: выполните `make start`, `make verify`, свежие load/quality и alert; откройте вкладки выше; пройдите сценарий и пробную защиту. Логин нужен только в локальном ClearML UI; новых ключей и платных ресурсов не требуется.
