import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

CASES = Path("eval/cases.jsonl")
REPORTS = Path(os.getenv("TOXICITY_REPORTS", "artifacts/evaluations"))
STATE = Path(os.getenv("TOXICITY_STATE", ".pipeline"))
RELEASE = Path("release")
MODELS = ("baseline", "rubert")
EXPERIMENT = "Russian toxicity"
REGISTRY = "ru-toxicity"
MIN_F1 = 0.70


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    os.chmod(out.name, 0o644)
    os.replace(out.name, path)


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(folder: Path) -> str:
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"Нет файлов в {folder}")
    manifest = [[str(path.relative_to(folder)), sha(path)] for path in files]
    return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()


def cases():
    rows = [json.loads(line) for line in CASES.read_text().splitlines()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Повтор id в контрольном наборе")
    return rows


def metrics(report: dict) -> dict:
    examples = cases()
    predictions = report["predictions"]
    if report["eval_sha256"] != sha(CASES) or len(predictions) != len(examples):
        raise ValueError("Версия или размер контрольного набора изменились")
    matrix = [[0, 0], [0, 0]]
    invalid_ok = 0
    invalid_count = 0
    valid_rejected = 0
    for row, item in zip(examples, predictions, strict=True):
        if row["id"] != item["id"] or row["expected"] != item["expected"]:
            raise ValueError(f"Неверный id или метка для {row['id']}")
        expected = row["expected"]
        predicted = item["predicted"]
        if predicted not in (0, 1, "reject"):
            raise ValueError(f"Неизвестный ответ для {row['id']}")
        if expected == "reject":
            invalid_count += 1
            invalid_ok += int(predicted == "reject")
        elif predicted == "reject":
            valid_rejected += 1
        else:
            matrix[expected][predicted] += 1
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    f1 = (tn / max(1, 2 * tn + fp + fn)) + (tp / max(1, 2 * tp + fp + fn))
    return {
        "macro_f1": f1,
        "confusion": matrix,
        "valid_rejected": valid_rejected,
        "invalid_ok": invalid_ok,
        "invalid_count": invalid_count,
        "passed": f1 >= MIN_F1 and invalid_ok == invalid_count and valid_rejected == 0,
    }


def validate(report: dict) -> dict:
    scores = metrics(report)
    if not scores["passed"]:
        raise ValueError(f"Выпуск заблокирован: {scores}")
    return scores


def tracking():
    import mlflow

    uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{Path('mlflow.db').resolve()}")
    mlflow.set_tracking_uri(uri)
    return mlflow.MlflowClient(tracking_uri=uri)


def prepare() -> None:
    rows = cases()
    manifest = {
        "eval_sha256": sha(CASES),
        "n_cases": len(rows),
        "model_digests": {name: fingerprint(Path("models") / name) for name in MODELS},
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    write(STATE / "prepared.json", manifest)


def infer(model, rows):
    from pydantic import ValidationError

    from toxicity.schema import PredictRequest

    results = []
    texts = []
    for row in rows:
        try:
            request = PredictRequest(text=row["text"])
        except ValidationError:
            predicted = "reject"
        else:
            texts.append(request.text)
            predicted = None
        results.append({"id": row["id"], "expected": row["expected"], "predicted": predicted})
    accepted = [item for item in results if item["predicted"] is None]
    for item, score in zip(accepted, model.predict_proba(texts), strict=True):
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Недопустимая вероятность")
        item.update(predicted=int(score >= 0.5), score=float(score))
    return results


def flatten(data: dict, prefix=""):
    for name, value in data.items():
        key = f"{prefix}{name}"
        if isinstance(value, dict):
            yield from flatten(value, key + ".")
        elif isinstance(value, (str, int, float, bool)):
            yield key, value


def evaluate(name: str) -> None:
    import mlflow

    from toxicity.models import load_model

    prepared = read(STATE / "prepared.json")
    if prepared["eval_sha256"] != sha(CASES):
        raise ValueError("Повторите prepare для новой версии eval")
    folder = Path("models") / name
    metadata = read(folder / "metadata.json")
    digest = fingerprint(folder)
    if prepared["model_digests"][name] != digest:
        raise ValueError("Вес модели изменился после prepare")
    predictions = infer(load_model(folder), cases())
    if fingerprint(folder) != digest:
        raise ValueError("Модель изменилась во время оценки")
    client = tracking()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        exp_id = client.create_experiment(
            EXPERIMENT, artifact_location=Path("mlruns").resolve().as_uri()
        )
    else:
        exp_id = experiment.experiment_id
    versions = {}
    for package in ("scikit-learn", "mlflow-skinny", "torch", "transformers", "pydantic"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    with mlflow.start_run(experiment_id=exp_id, run_name=name) as run:
        info = {
            "model": name,
            "model_sha256": digest,
            **prepared,
            "run_id": run.info.run_id,
            "experiment_id": exp_id,
            "versions": versions,
            "training": metadata,
            "predictions": predictions,
            "release_macro_f1_min": MIN_F1,
        }
        info["metrics"] = metrics(info)
        mlflow.set_tags(
            {
                "model": name,
                "code_commit": prepared["code_commit"],
                "eval_sha256": prepared["eval_sha256"],
                "model_sha256": digest,
            }
        )
        mlflow.log_params(dict(flatten(metadata)))
        mlflow.log_param("release_macro_f1_min", MIN_F1)
        mlflow.log_metrics(
            {key: value for key, value in info["metrics"].items() if type(value) in (float, int)}
        )
        mlflow.log_metrics(
            {
                key: value
                for key, value in flatten(metadata)
                if key.startswith("holdout.") and type(value) in (float, int)
            }
        )
        mlflow.log_dict(info, "evaluation.json")
        mlflow.log_artifact(str(CASES))
        mlflow.log_artifact(str(folder / "metadata.json"))
    write(REPORTS / f"{name}.json", info)


def validate_stage(name: str) -> dict:
    path = REPORTS / f"{name}.json"
    report = read(path)
    scores = validate(report)
    write(STATE / f"{name}-validated.json", {"report_sha256": sha(path), "metrics": scores})
    return scores


def select(requested: str) -> str:
    if requested != "auto":
        return requested
    eligible = []
    for name in MODELS:
        report = read(REPORTS / f"{name}.json")
        if metrics(report)["passed"]:
            eligible.append((report["training"]["holdout"]["f1_macro"], name))
    if not eligible:
        raise ValueError("Выпуск заблокирован: обе модели не прошли gate")
    return max(eligible)[1]


def activate(entry: dict) -> None:
    weights = Path(entry["model_dir"])
    if fingerprint(weights) != entry["model_sha256"]:
        raise ValueError("Веса выпуска изменились")
    client = tracking()
    registered = client.get_model_version(REGISTRY, entry["registry_version"])
    if registered.run_id != entry["run_id"]:
        raise ValueError("Run выпуска отличается от версии в Registry")
    client.set_registered_model_alias(REGISTRY, "champion", entry["registry_version"])
    write(RELEASE / "current.json", entry)


def publish(name: str) -> dict:
    from mlflow.exceptions import MlflowException

    path = REPORTS / f"{name}.json"
    if read(STATE / f"{name}-validated.json")["report_sha256"] != sha(path):
        raise ValueError("Повторите validate для текущего отчёта")
    report = read(path)
    validate(report)
    source = Path("models") / name
    digest = fingerprint(source)
    if report["model"] != name or report["model_sha256"] != digest:
        raise ValueError("Модель не соответствует отчёту")
    run_id = report["run_id"]
    release_id = f"{name}-v1-{run_id[:12]}"
    dest = RELEASE / "models" / f"{name}-{digest[:20]}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            bundle = Path(temp) / "bundle"
            shutil.copytree(source, bundle / "weights")
            if fingerprint(bundle / "weights") != digest:
                raise ValueError("Веса изменились во время копирования")
            write(
                bundle / "MLmodel",
                {
                    "flavors": {
                        "ru_toxicity": {"loader": "toxicity.models.load_model", "data": "weights"},
                    },
                },
            )
            os.rename(bundle, dest)
    if fingerprint(dest / "weights") != digest:
        raise ValueError("Проверьте сохранённую копию весов")
    client = tracking()
    try:
        client.create_registered_model(REGISTRY)
    except MlflowException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    entries = client.search_model_versions(f"name='{REGISTRY}' and run_id='{run_id}'")
    registered = (
        entries[0]
        if entries
        else client.create_model_version(
            REGISTRY,
            source=dest.resolve().as_uri(),
            run_id=run_id,
            tags={"eval_sha256": report["eval_sha256"], "model_sha256": digest},
        )
    )
    entry = {
        "model_dir": str(dest / "weights"),
        "version": release_id,
        "model": name,
        "run_id": run_id,
        "experiment_id": report["experiment_id"],
        "model_sha256": digest,
        "registry": REGISTRY,
        "registry_version": str(registered.version),
        "eval_sha256": report["eval_sha256"],
        "macro_f1": report["metrics"]["macro_f1"],
        "code_commit": report["code_commit"],
    }
    write(RELEASE / "history" / f"{release_id}.json", entry)
    activate(entry)
    return entry


@contextmanager
def locked():
    import fcntl

    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def main() -> None:
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("prepare")
    for action in ("evaluate", "validate", "publish", "run"):
        subs.add_parser(action).add_argument("model", choices=MODELS)
    selector = subs.add_parser("select")
    selector.add_argument("model", choices=("auto", *MODELS))
    subs.add_parser("check").add_argument("report", type=Path)
    subs.add_parser("rollback").add_argument("version")
    args = parser.parse_args()
    result: Any = None
    try:
        if args.action == "check":
            result = validate(read(args.report))
        else:
            with locked():
                if args.action in ("prepare", "run"):
                    prepare()
                if args.action in ("evaluate", "run"):
                    evaluate(args.model)
                if args.action in ("validate", "run"):
                    result = validate_stage(args.model)
                if args.action in ("publish", "run"):
                    result = publish(args.model)
                if args.action == "select":
                    candidate = select(args.model)
                    validate_stage(candidate)
                    print(candidate)
                if args.action == "rollback":
                    if Path(args.version).name != args.version:
                        raise ValueError("Неверный идентификатор версии")
                    result = read(RELEASE / "history" / f"{args.version}.json")
                    activate(result)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"{error}\n")
    if result is not None:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
