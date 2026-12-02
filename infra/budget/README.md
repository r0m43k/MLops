Этот override предназначен для отдельного Linux amd64 сервера с 8 GiB RAM. Полный запуск и проверка описаны в [docs/budget.md](../../docs/budget.md); команды выполняются из свежего checkout через `make -f Makefile.budget`. Конфигурация сохраняет ClearML Server, host Agent, обе модели ONNX в Triton, ClearML Serving, приложение и мониторинг.

Первым Compose-файлом должен быть корневой `compose.yaml`: все bind mount и build context в override заданы относительно корня проекта. Core, Serving, приложение и мониторинг работают в одном проекте `mlops-amazon-budget` и сети `mlops-amazon-budget_budgetlocal`. Имена volumes и локальных build images отделены от Mac-конфигурации. Данные и evidence привязаны к текущему checkout, поэтому для сервера нужен отдельный каталог.

Контейнеры обращаются друг к другу по Docker DNS. Host SDK и Agent используют `localhost:8008/8081`; `serving-clearml.conf` заменяет loopback URL артефактов на `fileserver:8081` внутри Serving/Triton. Порты опубликованы только на loopback хоста и доступны удалённо через SSH tunnel.

| Компонент | Лимит RAM, MiB |
|---|---:|
| Elasticsearch, heap 512 MiB | 1024 |
| MongoDB, WiredTiger cache 256 MiB | 640 |
| Redis | 96 |
| ClearML API, 1 worker / 2 threads | 768 |
| ClearML fileserver / webserver | 256 / 128 |
| Triton, обе модели | 1280 |
| Serving, 1 worker | 640 |
| Gateway / UI / webhook | 192 / 256 / 96 |
| Prometheus / Alertmanager / Grafana | 192 / 64 / 256 |
| **Всего контейнерных лимитов** | **5888 (5.75 GiB)** |

Оставшиеся 2.25 GiB предназначены для Linux, Docker и host Agent. Эти лимиты задают конфигурацию, а не подтверждают фактическую вместимость или производительность: её проверяет `budget-probe` на работающем стенде. Для повторного обучения предусмотрена команда `budget-stop-serving`, после обучения — `budget-resume-serving`; обе зарегистрированные модели возвращаются вместе.

Prometheus хранит метрики не дольше 24 часов, ограничивает сохранённые TSDB blocks размером 512 MB и опрашивает сервисы каждые 10 секунд. WAL и текущие head chunks занимают место сверх лимита blocks. Docker stdout/stderr логи каждого контейнера ограничены двумя файлами по 10 MB. Датасеты, модели и ClearML event storage сохраняются, их место на диске нужно учитывать отдельно.

Файл принимает пустой `CLEARML_SERVING_TASK_ID` до команды `serving-init`. До регистрации обеих моделей запускаются только шесть core services; `serving-up` запускает `triton` и `inference` после регистрации.
