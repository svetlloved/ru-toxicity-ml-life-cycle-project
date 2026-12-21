# Классификатор токсичности русскоязычных комментариев

Вариант В. Сервис направляет потенциально токсичные комментарии в очередь ручной модерации. Модератор принимает решение по сообщению. Сравниваем символьный TF-IDF с логистической регрессией и дообученный RuBERT-tiny. Бейзлайн выбран по macro-F1 на отложенной части корпуса. [Результаты и разбор ошибок](project_passport.md#качество)

## Установка и обучение

Нужны Git, uv, Python 3.12 и Интернет для первой установки и скачивания данных. `uv.lock` охватывает macOS arm64, Linux x86_64 и Linux arm64. Обучение и сервис работают на CPU. Оставьте несколько ГБ для окружений и Docker.

Запускайте команды из корня репозитория.

```bash
uv sync --frozen --extra rubert --extra tracking
uv run --no-sync python -m toxicity.train baseline
uv run --no-sync python -m toxicity.train rubert
```

Берём токсичные оригиналы и нейтральные редакции из [Russian ParaDetox](https://huggingface.co/datasets/s-nlp/ru_paradetox/tree/5ca97eb0cb200eeb490791bd38028bfca9744e10) с лицензией OpenRAIL++. Исходные веса [RuBERT-tiny](https://huggingface.co/cointegrated/rubert-tiny/tree/5441c5ea8026d4f6d7505ec004845409f1259fb1) распространяются под MIT. Код проверяет хеши, удаляет нормализованные дубли, конфликтующие метки и совпадения с dev и ручным набором. Обе модели обучаются на одной стратифицированной выборке из 6 000 текстов с seed 42. Проверка на корпусе использует 1 834 текста из официального dev. Команды обучения скачивают исходные файлы указанных ревизий в `data/cache/` и создают `models/baseline/model.joblib` и `models/rubert/model.safetensors`. Git отслеживает только вручную составленный контрольный набор `eval/cases.jsonl`. При повторном обучении укажите новый каталог через `--output-root`. Pipeline читает готовые модели из `models/`.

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

Кандидат публикуется первым для демонстрации отката. `select auto` выбирает среди прошедших gate по macro-F1 на dev. Публикация сверяет хеши отчёта и весов, регистрирует модель в MLflow и обновляет `release/current.json`. Повтор публикации того же отчёта использует ту же версию Registry. Повтор оценки создаёт новый run с теми же хешами при неизменных входах.

MLflow хранит эксперимент `Russian toxicity` в `mlflow.db`, отчёты в `mlruns/` и модель `ru-toxicity` с алиасом `champion` в Registry. Проверка прогона и алиаса:

```bash
uv run --no-sync python - <<'PYTHON'
from toxicity.pipeline import EXPERIMENT, REGISTRY, tracking

client = tracking()
experiment = client.get_experiment_by_name(EXPERIMENT)
for run in client.search_runs([experiment.experiment_id]):
    print(run.info.run_name, run.info.run_id, run.data.metrics)
print(client.get_model_version_by_alias(REGISTRY, "champion"))
PYTHON
```

Отчёты и хеши исходных проверок лежат в `artifacts/evaluations/`. При новом обучении идентификаторы runs изменятся.

## Airflow

Запускайте ручной DAG `toxicity_release`, когда готовы новые веса или разметка. Шаги `prepare → evaluate → validate → publish` фиксируют входы, оценивают обе модели, проверяют порог и обновляют текущую версию. При блокировке `validate` выпуск пропускается.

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

Второй запуск должен завершиться блокировкой на `validate`. Повтор создаёт новый run и переиспользует веса. При необходимости восстановите прежний выпуск командой из раздела об откате. Ошибки загрузки DAG выводит `.venv-airflow/bin/airflow dags list-import-errors`. [Результаты Airflow](artifacts/airflow-smoke.json)

## API и Docker

```bash
cp .env.example .env
mkdir -p logs
uv run --no-sync uvicorn toxicity.api:app --env-file .env --no-access-log > logs/api.jsonl
```

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/version
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' -d '{"text":"Спасибо за помощь"}'
python3 scripts/smoke.py
tail -f logs/api.jsonl
```

`POST /predict` принимает `text` длиной 1–2 000 символов после обрезки пробелов, без NUL. Возвращает `label` (`neutral` или `toxic`), `toxic_probability`, `version` и `request_id`. Невалидный запрос получает 422 до inference, ошибка модели — 503. `GET /version` сообщает версию и run ID. Схема API доступна по `/docs`.

Для Docker сформируйте `release/` командами pipeline и остановите локальный API. Запустите контейнер, затем выполните `python3 scripts/smoke.py` в другом терминале. Для RuBERT используйте `--build-arg MODEL=rubert`.

```bash
docker build --build-arg MODEL=baseline -t ru-toxicity:1 .
docker run --rm --cpus=2 --memory=2g -p 127.0.0.1:8000:8000 \
  -v "$PWD/release:/app/release:ro" ru-toxicity:1
```

## Тесты, логи и откат

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check
uv run --no-sync pytest -q
uv run --no-sync python -m toxicity.pipeline check artifacts/evaluations/baseline.json
uv run --no-sync python -m toxicity.pipeline check artifacts/evaluations/rubert.json
uv run --no-sync python -m toxicity.pipeline check eval/regression.json
```

Последняя проверка должна вернуть код 1. GitHub Actions запускает проверки после push или вручную через Actions. CI использует сохранённые прогнозы и тестовый адаптер без загрузки RuBERT.

При подтверждённой регрессии выберите прошлый выпуск из `release/history/`, выполните `uv run --no-sync python -m toxicity.pipeline rollback ID_ВЕРСИИ`, перезапустите API и проверьте `python3 scripts/smoke.py --expect-version ID_ВЕРСИИ`. При сбое старта проверьте `RELEASE_FILE` и каталог весов. При 422 проверьте JSON и длину текста. При ошибке скачивания проверьте сеть и доступность источников.

Цитаты, сарказм и замаскированные оскорбления могут классифицироваться ошибочно. Распределение коротких нейтральных редакций в обучающем наборе отличается от потока живых комментариев. [Логи, пороги мониторинга и проверка отката](project_passport.md#эксплуатация)
