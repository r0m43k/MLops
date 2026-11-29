Дополнительные Compose-файлы подключаются из корня: `docker compose --project-directory . -f compose.yaml -f infra/apps.compose.yaml -f infra/monitoring/compose.yaml up -d gateway ui webhook prometheus alertmanager grafana`.

Ожидаемые сервисы сети Compose: `gateway:8090`, `webhook:8091`. ClearML Serving и Triton запускаются отдельным Compose-проектом: gateway вызывает `host.docker.internal:8082/serve/sentiment`, Prometheus читает `host.docker.internal:8002/metrics`.
Корневой Compose запускает шлюз командой `uvicorn services.gateway:app --host 0.0.0.0 --port 8090`, приёмник — `uvicorn services.webhook:app --host 0.0.0.0 --port 8091`; UI — `streamlit run services/ui.py --server.address=0.0.0.0 --server.port=8501`.
Для шлюза нужны `SERVING_URL=http://serving:8080/serve/sentiment`, `QUALITY_DB=/app/data/quality.sqlite3`, `DEMO_MODE=true` только для локальной демонстрации. Для UI — `GATEWAY_URL=http://gateway:8090`. Для приёмника — `NOTIFICATIONS_LOG=/app/evidence/notifications.jsonl`. Mount каталогов `data` и `evidence` должен быть доступен на запись.

Открыть Grafana: http://127.0.0.1:3000/d/sentiment/amazon-sentiment, Prometheus: http://127.0.0.1:9090, Alertmanager: http://127.0.0.1:9093, доставленные payload: http://127.0.0.1:8091/notifications.

Команды живой демонстрации:

```sh
python3 scripts/demo_service.py predict 'This product is terrible and broke immediately.'
python3 scripts/demo_service.py load --requests 100 --concurrency 4
python3 scripts/demo_service.py quality data/demo/test.csv --limit 100
python3 scripts/demo_service.py alert --seconds 60
python3 scripts/demo_service.py notifications
python3 scripts/demo_service.py monitoring
docker compose --project-directory . -f compose.yaml -f infra/apps.compose.yaml exec -T ui python -m services.check_ui
```

В пределах примерно 25 секунд после включения demo threshold появится firing payload; после автоматического сброса (60 секунд) и следующего scrape — resolved payload. График этой gauge показывает контролируемое превышение. Метрики предсказаний при этом не подменяются. Для немедленного восстановления: `python3 scripts/demo_service.py alert --off`.

Качество измеряется только POST `/evaluate`: `label` обязателен и поступает из `data/demo/test.csv` зафиксированного Amazon Reviews; `label_source` содержит SHA256 файла. Клиент поддерживает CSV и JSONL. Обычный `/predict` не сообщает качество. SQLite хранит время, источник, хеш текста, истинную метку, предсказание и ID модели. Повторный `(model_id, sample_id)` не увеличивает счётчики; конфликт текста/метки возвращает 409. Полный текст не попадает в метрики. Истинность введённых вручную меток система проверить не может: для защиты нужен подготовленный файл с происхождением.

Графики качества и quality alert используют `increase(...[5m])`: уникальные размеченные наблюдения за последние 5 минут, с разделением по ID/версии модели. Это качество этой выборки, а не всех запросов и не оценка дрейфа без меток. Счётчики живут до перезапуска gateway, dedup SQLite сохраняется; для новой демонстрации используйте ещё не оценённые review ID или отдельную новую БД. Скрипт сначала создаёт series и ждёт два scrape; первое значение counter служит базой. На графике может быть «нет данных», пока размеченных наблюдений нет.

Из confusion matrix рассчитывается macro-F1 — среднее F1 двух классов. В тесте 4200 positive и 952 negative: одна accuracy замаскировала бы деградацию до постоянного positive (81.5% accuracy, примерно 0.449 macro-F1). Alert качества срабатывает при macro-F1 < 0.70 и минимум 20 размеченных наблюдений за 5 минут, из них не меньше 5 каждого класса. Порог учебный, его нужно обосновать относительно зафиксированного baseline; он не доказывает пригодность для иной категории товаров или языка. p95 из Prometheus — оценка по bucket histogram, p95 в `evidence/load.json` — по фактическим длительностям HTTP-клиента.

Первичные источники: [Prometheus histograms](https://prometheus.io/docs/practices/histograms/), [Alertmanager configuration](https://prometheus.io/docs/alerting/latest/configuration/), [HTTPX transports для изоляции тестов](https://www.python-httpx.org/advanced/transports/).

На Linux loopback-порты другого Compose-проекта могут быть недоступны по `host.docker.internal:host-gateway`: этот адрес не равен 127.0.0.1. Для переноса подключите gateway и Prometheus к сети `mlops-amazon-serving_default` и используйте `http://inference:8080/serve/sentiment` и `triton:8002`; не открывайте порты наружу ради обхода сети. [Docker о публикации портов на localhost](https://docs.docker.com/engine/network/port-publishing/).
