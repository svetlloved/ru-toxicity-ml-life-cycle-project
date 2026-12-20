import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

from dags.toxicity_release import PYTHON, dag
from toxicity import pipeline

CURRENT = Path("release/current.json")


def run(conf: dict) -> dict:
    before = pipeline.read(CURRENT) if CURRENT.exists() else None
    outcome = dag.test(run_conf=conf)
    result = {
        "config": conf,
        "run_id": outcome.run_id,
        "state": outcome.state,
        "tasks": {task.task_id: task.state for task in outcome.get_task_instances()},
        "before": before,
        "after": pipeline.read(CURRENT),
    }
    token = hashlib.sha256(outcome.run_id.encode()).hexdigest()[:20]
    reports = Path(".pipeline/airflow") / token / "reports"
    result["evaluations"] = {
        p.stem: {
            key: pipeline.read(p)[key]
            for key in ("run_id", "model_sha256", "eval_sha256", "metrics")
        }
        for p in sorted(reports.glob("*.json"))
    }
    return result


def main() -> None:
    initial = pipeline.read(CURRENT) if CURRENT.exists() else None
    try:
        success = run({})
        blocked = run({"simulate_regression": True})
        repeat = run({})
        assert success["state"] == repeat["state"] == "success"
        assert dag.schedule_interval is None
        assert blocked["state"] == "failed"
        assert blocked["tasks"]["validate"] == "failed"
        assert blocked["tasks"]["publish"] == "upstream_failed"
        assert blocked["before"] == blocked["after"] == success["after"]
        assert repeat["after"]["model_sha256"] == success["after"]["model_sha256"]
        assert repeat["after"]["model_dir"] == success["after"]["model_dir"]
        result = {
            "airflow_version": version("apache-airflow"),
            "dag_id": dag.dag_id,
            "schedule": dag.schedule_interval,
            "downstream": {task.task_id: sorted(task.downstream_task_ids) for task in dag.tasks},
            "runs": [success, blocked, repeat],
        }
    finally:
        if initial is not None:
            subprocess.run(
                [str(PYTHON), "-m", "toxicity.pipeline", "rollback", initial["version"]],
                check=True,
            )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    pipeline.write(Path("artifacts/airflow-smoke.json"), result)


if __name__ == "__main__":
    main()
