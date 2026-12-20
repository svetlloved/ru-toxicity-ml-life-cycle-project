import hashlib
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from airflow import DAG  # ty: ignore[import-not-found]
from airflow.models.param import Param  # ty: ignore[import-not-found]
from airflow.operators.python import PythonOperator, get_current_context  # ty: ignore[import-not-found]

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(os.getenv("TOXICITY_PYTHON", ROOT / ".venv/bin/python"))


def pipeline(context: dict, *args: str) -> str:
    token = hashlib.sha256(context["run_id"].encode()).hexdigest()[:20]
    workspace = ROOT / ".pipeline/airflow" / token
    run = subprocess.run(
        [str(PYTHON), "-m", "toxicity.pipeline", *args],
        cwd=ROOT,
        env={
            **os.environ,
            "TOXICITY_STATE": str(workspace),
            "TOXICITY_REPORTS": str(workspace / "reports"),
            "MLFLOW_DISABLE_AGENT_HINT": "1",
        },
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    print(run.stdout, end="")
    return run.stdout.strip()


def prepare() -> None:
    pipeline(get_current_context(), "prepare")


def evaluate() -> None:
    context = get_current_context()
    for model in ("baseline", "rubert"):
        pipeline(context, "evaluate", model)


def validate() -> str:
    context = get_current_context()
    if context["params"]["simulate_regression"]:
        pipeline(context, "check", "eval/regression.json")
        raise RuntimeError("Искусственная регрессия неожиданно прошла gate")
    return pipeline(context, "select", context["params"]["model"])


def publish() -> None:
    context = get_current_context()
    model = context["ti"].xcom_pull(task_ids="validate")
    pipeline(context, "publish", model)


with DAG(
    dag_id="toxicity_release",
    description="Проверка и выпуск обученных классификаторов",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={
        "model": Param("auto", enum=["auto", "baseline", "rubert"]),
        "simulate_regression": Param(False, type="boolean"),
    },
) as dag:
    prepare_task = PythonOperator(task_id="prepare", python_callable=prepare)
    evaluate_task = PythonOperator(
        task_id="evaluate",
        python_callable=evaluate,
        retries=1,
        retry_delay=timedelta(seconds=10),
    )
    validate_task = PythonOperator(task_id="validate", python_callable=validate)
    publish_task = PythonOperator(task_id="publish", python_callable=publish)
    prepare_task >> evaluate_task >> validate_task >> publish_task
