# Классификатор токсичности русскоязычных комментариев

Сервис помогает модератору направлять потенциально токсичные комментарии на ручную проверку. Вход — один русскоязычный комментарий. Выход — класс, оценка вероятности токсичности и версия. Решение об удалении принимает модератор. Вариант В учебного задания.

Обе модели обучены локально. Бейзлайн использует TF-IDF по символьным n-граммам и логистическую регрессию. Кандидат — `cointegrated/rubert-tiny` с обученной бинарной головой и дообученными слоями энкодера. В ручной проверке обе модели набрали macro-F1 **0,746** при пороге выпуска **0,70**. Для сервиса выбран бейзлайн: на отложенной части корпуса его macro-F1 чуть выше (0,893 против 0,891) и он требует меньше ресурсов. Подробности и ошибки — в паспорте.

## Установка и обучение

Нужны Git, uv, Python 3.12 и Интернет для первой установки и загрузки корпуса и исходного RuBERT. Lock-файл покрывает macOS arm64, Linux x86_64 и Linux arm64. Обучение и сервис работают на CPU. Для среды приложения, Airflow и Docker планируйте несколько ГБ свободного места. Airflow и сервис можно проверять по очереди.

```bash
uv sync --frozen --extra rubert --extra tracking
uv run --no-sync python -m toxicity.train baseline
uv run --no-sync python -m toxicity.train rubert
```

Команды запускаются из корня репозитория. Данные берутся из [Russian ParaDetox](https://huggingface.co/datasets/s-nlp/ru_paradetox/tree/5ca97eb0cb200eeb490791bd38028bfca9744e10), лицензия OpenRAIL++. Исходные веса — [RuBERT-tiny](https://huggingface.co/cointegrated/rubert-tiny/tree/5441c5ea8026d4f6d7505ec004845409f1259fb1), MIT. Версии и контрольные суммы записаны в `toxicity/data.py`. При подготовке берём токсичный оригинал и нейтральную редакцию как отдельные размеченные тексты. Убираем дубли и противоречивые метки после NFKC, casefold и нормализации пробелов и пунктуации. Исключаем из обучения совпадения с dev и ручным набором вместе с редакциями соответствующих оригиналов. Обе модели получают одну стратифицированную выборку из 6 000 текстов с seed 42. Оценка на корпусе — 1 834 текста официального dev после очистки. Ручной набор зафиксирован в Git до обучения. Большие веса и исходные тексты хранятся локально. Для нового обучения в том же каталоге укажите `--output-root` с новым путём. Для выпуска используйте обе готовые папки под `models/`.

## Оценка, выпуск и MLflow

```bash
uv run --no-sync python -m toxicity.pipeline prepare
uv run --no-sync python -m toxicity.pipeline evaluate baseline
uv run --no-sync python -m toxicity.pipeline evaluate rubert
uv run --no-sync python -m toxicity.pipeline validate rubert
uv run --no-sync python -m toxicity.pipeline publish rubert
uv run --no-sync python -m toxicity.pipeline select auto
uv run --no-sync python -m toxicity.pipeline publish baseline
```

Шаги записывают манифест входов, измеряют качество, проверяют порог и регистрируют прошедшую модель. `select auto` выбирает среди прошедших gate по macro-F1 на отложенной части корпуса. `publish` сверяет хеши отчёта и весов, регистрирует артефакт в MLflow и атомарно обновляет `release/current.json`. Повтор `publish` с тем же отчётом использует ту же версию Registry. Повтор `evaluate` создаёт новый экспериментальный run с теми же хешами при неизменных входах.

MLflow хранит эксперимент `Russian toxicity` в SQLite (`mlflow.db`), отчёты в `mlruns/` и ссылку на артефакт модели в Registry `ru-toxicity`. Сервис использует алиас `champion` через файл активной версии. Посмотреть эксперимент и алиас можно через клиент.

```bash
uv run --no-sync python - <<'PY'
from toxicity.pipeline import tracking, EXPERIMENT, REGISTRY
client = tracking()
experiment = client.get_experiment_by_name(EXPERIMENT)
for run in client.search_runs([experiment.experiment_id]):
    print(run.info.run_id, run.info.run_name, run.data.metrics)
print(client.get_model_version_by_alias(REGISTRY, "champion"))
PY
```

Для графического просмотра отдельно запустите полный MLflow командой `uv tool run --from mlflow==3.18.2 mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000`. Сохранённые результаты находятся в `artifacts/evaluations/`. При новом обучении идентификаторы runs изменятся. CPU и версии численных библиотек могут влиять на последние разряды прогнозов.

DAG `toxicity_release` запускает тот же pipeline вручную. В локальном Airflow проверены выпуск, блокировка синтетической регрессии и повтор с теми же весами. Установка отдельного окружения и запуск описаны в [инструкции Airflow](docs/airflow.md). [Отчёт Airflow](artifacts/airflow-smoke.json)

## API и Docker

```bash
cp .env.example .env
mkdir -p logs
uv run --no-sync uvicorn toxicity.api:app --env-file .env --no-access-log > logs/api.jsonl
```

В другом терминале:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/version
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Спасибо за помощь"}'
python3 scripts/smoke.py
python3 scripts/monitor.py logs/api.jsonl
```

`POST /predict` принимает JSON с полем `text`, строкой от 1 до 2 000 символов после обрезки внешних пробелов, без NUL. Возвращает `label` (`neutral` или `toxic`), `toxic_probability`, `version` и `request_id`. При 422 модель не вызывается. При контролируемой ошибке inference возвращается 503. `GET /version` сообщает версию и run ID. Интерактивная схема API доступна по `/docs`.

Для Docker сначала сформируйте каталог `release/` командами pipeline. После остановки локального API:

```bash
docker build --build-arg MODEL=baseline -t ru-toxicity:1 .
docker run --rm --cpus=2 --memory=2g -p 127.0.0.1:8000:8000 \
  -v "$PWD/release:/app/release:ro" ru-toxicity:1
```

Проверка — `python3 scripts/smoke.py`. Для контейнера, способного загрузить RuBERT, используйте `--build-arg MODEL=rubert`. Контейнер читает готовые локальные веса, а зависимости докачиваются на этапе сборки.

## Тесты, мониторинг и откат

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check
uv run --no-sync pytest -q
uv run --no-sync python -m toxicity.pipeline check artifacts/evaluations/baseline.json
uv run --no-sync python -m toxicity.pipeline check artifacts/evaluations/rubert.json
uv run --no-sync python -m toxicity.pipeline check eval/regression.json
```

Последняя команда должна завершиться с кодом 1. GitHub Actions выполняет тесты и проверяет сохранённые прогнозы обеих моделей и синтетическую регрессию. Для CI достаточно `uv sync --frozen` и стандартных зависимостей без RuBERT и MLflow. Тестовые модели подставляются в API. Workflow запускается после push или вручную через вкладку Actions.

JSONL-лог записывает route, время UTC, request ID, версию, статус, длину входа, метку и latency. Сырые запросы, заголовки и IP не сохраняются. Обычная выборка проверки — 100 комментариев в неделю с разметкой модератора вне логов. Сопоставление по request ID позволяет посчитать macro-F1 после разметки. Разбираем снижение ниже 0,70 либо падение на 0,10 относительно предыдущей версии на тех же примерах. 503 выше 1% или p95 выше 250 мс на последних 100 валидных запросах — повод проверить ресурсы и состояние модели. Для учебного запуска достаточно двух CPU и лимита памяти контейнера 2 ГБ. На нейтральных перефразировках обучающего корпуса и на живых комментариях распределения отличаются. Короткий контекст, цитаты, сарказм и замаскированные оскорбления могут классифицироваться неверно.

При подтверждённой регрессии выберите проверенную прошлую версию из `release/history/`, выполните `uv run --no-sync python -m toxicity.pipeline rollback ID_ВЕРСИИ`, перезапустите API и прогоните `python3 scripts/smoke.py --expect-version ID_ВЕРСИИ`. API загружает версию при старте. При переключении на RuBERT нужна среда с его зависимостями. При 422 проверьте JSON и длину сообщения. Если API падает при старте, проверьте `RELEASE_FILE` и наличие `model_dir`. При отказе скачивания перепроверьте сеть и версию источника. Повреждённый файл в кеше перезагружается с проверкой SHA-256.

## Статус проверок на машине проекта

В чистом клоне обе модели заново обучились из зафиксированных источников и воспроизвели метрики. Из этого клона выпущен бейзлайн и пройден smoke-test API. Локальный Airflow прошёл три сценария. Docker-образ `ru-toxicity:1` собран и проверен на Linux arm64: API загрузил бейзлайн, вернул прогнозы и отклонил пробельный запрос с HTTP 422. [Чистый клон](artifacts/clean-clone-smoke.json) · [Airflow](artifacts/airflow-smoke.json) · [Docker](artifacts/docker-check.txt)
