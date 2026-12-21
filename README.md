# Классификатор токсичности русскоязычных комментариев

Сервис возвращает модератору метку комментария и вероятность токсичности. Решение принимает модератор.

Данные → обучение TF-IDF + LogReg и RuBERT-tiny → оценка и выпуск через CLI или Airflow с записью в MLflow → FastAPI. [Результаты](project_passport.md#качество)

## Установка и обучение

Нужны Git, uv, Python 3.12, CPU, несколько ГБ места и Интернет для первой установки и скачивания. `uv.lock` поддерживает macOS arm64 и Linux arm64/x86_64. Для контейнера нужен Docker. Команды выполняются из корня репозитория.

```bash
uv sync --frozen --extra rubert --extra tracking
uv run --no-sync python -m toxicity.train baseline
uv run --no-sync python -m toxicity.train rubert
```

Команды загружают данные и исходный чекпойнт в `data/cache/`, проверяют SHA-256 и сохраняют обученные веса в `models/`. Источники — [Russian ParaDetox, ревизия 5ca97eb](https://huggingface.co/datasets/s-nlp/ru_paradetox/tree/5ca97eb0cb200eeb490791bd38028bfca9744e10) и [RuBERT-tiny, ревизия 5441c5e](https://huggingface.co/cointegrated/rubert-tiny/tree/5441c5ea8026d4f6d7505ec004845409f1259fb1).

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

RuBERT публикуется для проверки отката. `select auto` выбирает среди прошедших gate по macro-F1 на отложенной выборке. Бейзлайн становится активным после `publish baseline`.

Для просмотра эксперимента `Russian toxicity` и Registry `ru-toxicity` запустите MLflow и откройте [локальный интерфейс](http://127.0.0.1:5000).

```bash
uv tool run --python 3.12 --from mlflow==3.18.2 mlflow server \
  --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

## Airflow

Ручной DAG `toxicity_release` выполняет `prepare → evaluate → validate → publish` после обучения обеих моделей.

```bash
uv venv --python 3.12 .venv-airflow
uv pip install --python .venv-airflow/bin/python apache-airflow==2.10.5 \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False

.venv-airflow/bin/airflow db migrate
.venv-airflow/bin/airflow tasks list toxicity_release --tree
.venv-airflow/bin/airflow dags test toxicity_release
.venv-airflow/bin/airflow dags test toxicity_release --conf '{"simulate_regression":true}'
.venv-airflow/bin/airflow dags test toxicity_release
```

Во втором запуске ожидается блокировка на `validate`. Третий повторяет выпуск с теми же весами.

## API, Docker и логи

```bash
cp .env.example .env
mkdir -p logs
uv run --no-sync uvicorn toxicity.api:app --env-file .env --no-access-log > logs/api.jsonl
```

Из другого терминала:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/version
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' -d '{"text":"Спасибо за помощь"}'
tail -f logs/api.jsonl
```

`POST /predict` принимает `text` длиной 1–2 000 символов после обрезки пробелов, без NUL. Ответ содержит `label`, `toxic_probability`, `version` и `request_id`. Невалидный ввод получает 422, ошибка модели — 503. В логах видны версия, статус, метка и время запроса.

Для Docker остановите локальный API. После запуска контейнера выполните `python3 scripts/smoke.py` из другого терминала.

```bash
docker build --build-arg MODEL=baseline -t ru-toxicity:1 .
docker run --rm --cpus=2 --memory=2g -p 127.0.0.1:8000:8000 \
  -v "$PWD/release:/app/release:ro" ru-toxicity:1
```

## Тесты, CI и откат

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check
uv run --no-sync pytest -q
uv run --no-sync python -m toxicity.pipeline check artifacts/evaluations/baseline.json
uv run --no-sync python -m toxicity.pipeline check artifacts/evaluations/rubert.json
uv run --no-sync python -m toxicity.pipeline check eval/regression.json
```

Последняя проверка должна вернуть код 1. В GitHub Actions workflow `quality` запускается после push или вручную через **Actions → quality → Run workflow**. CI использует тестовый адаптер и сохранённые прогнозы. Команды проверены в чистом клоне с исходными файлами из кеша.

Для отката выберите ID из `release/history/`, выполните `uv run --no-sync python -m toxicity.pipeline rollback ID_ВЕРСИИ`, перезапустите API и проверьте `python3 scripts/smoke.py --expect-version ID_ВЕРСИИ`. Для отката на RuBERT в Docker соберите образ с `--build-arg MODEL=rubert`.

## Сбои и ограничения

- При сбое старта API проверьте `RELEASE_FILE` и наличие каталога весов. При 422 проверьте схему и длину текста.
- При ошибке загрузки DAG выполните `.venv-airflow/bin/airflow dags list-import-errors`. При сбое скачивания проверьте сеть и доступность исходной ревизии.
- Цитаты, сарказм и замаскированные оскорбления могут классифицироваться неверно. Нейтральные редакции из корпуса отличаются от живых комментариев.
