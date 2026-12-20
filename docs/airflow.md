# Airflow и выпуск модели

DAG `toxicity_release` запускается вручную после обучения или изменения контрольной разметки. У него нет календарного расписания (`schedule=None`). Проверка одних и тех же входов каждый день не даёт новых сведений о качестве.

| Задача | Результат |
|---|---|
| prepare | Манифест с коммитом и хешами готовых моделей и eval. |
| evaluate | Два отчёта и соответствующие runs в MLflow. |
| validate | Проверка порога macro-F1 ≥ 0,70 и отказов на всех четырёх невалидных случаях. |
| publish | Версия в Registry и указатель `release/current.json` для следующего запуска API. |

По умолчанию выбирается модель с лучшим macro-F1 на отложенной части корпуса среди прошедших gate. Параметр `model` позволяет проверить выпуск конкретной модели. При провале `validate` Airflow блокирует `publish`, действующая версия сохраняется. `evaluate` допускает один повтор при временном сбое. Одновременно выполняется один запуск DAG. Для каждого запуска сохраняется свой отчёт, одинаковые веса занимают один каталог выпуска.

## Локальная проверка

Выполните из корня репозитория после обучения обеих моделей. Airflow работает в отдельном окружении с официальным списком ограничений версий, а задачи вызывают Python из окружения приложения.

```bash
uv venv --python 3.12 .venv-airflow
uv pip install --python .venv-airflow/bin/python apache-airflow==2.10.5 \
  --constraint orchestration/constraints.txt
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False

.venv-airflow/bin/airflow db migrate
.venv-airflow/bin/airflow tasks list toxicity_release --tree
.venv-airflow/bin/airflow dags test toxicity_release
.venv-airflow/bin/airflow dags test toxicity_release --conf '{"simulate_regression":true}'
.venv-airflow/bin/airflow dags test toxicity_release
```

Во втором запуске ожидается ошибка `validate`. Параметр включает сохранённый сценарий с постоянным прогнозом «нейтральный» для содержательных входов. Выпуск должен блокироваться при macro-F1 0,333. Обе реальные модели при этом проходят обычную оценку, их отчёты сохраняются отдельно от сценария.

При ошибке загрузки DAG используйте `.venv-airflow/bin/airflow dags list-import-errors`. Полные локальные логи сохраняются под `.airflow/logs/`.

Проверку трёх сценариев с утверждениями о состояниях задач можно запустить одной командой из корня:

```bash
PYTHONPATH="$PWD" .venv-airflow/bin/python orchestration/smoke.py
```

Скрипт запускает три прогона через `DAG.test()` в локальном Airflow. После проверок он восстанавливает версию API, которая была активна перед запуском. В отчёте сохраняются состояния задач, ссылки на прогоны MLflow и хеши весов. [Отчёт Airflow](../artifacts/airflow-smoke.json) · [Проверка CLI pipeline](../artifacts/pipeline-smoke.json)
