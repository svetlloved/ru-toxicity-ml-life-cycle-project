import copy

import pytest

from toxicity import pipeline


def report():
    return {
        "eval_sha256": pipeline.sha(pipeline.CASES),
        "predictions": [
            {"id": row["id"], "expected": row["expected"], "predicted": row["expected"]}
            for row in pipeline.cases()
        ],
    }


def test_gate_accepts_good_predictions():
    assert pipeline.validate(report())["macro_f1"] == 1


def test_gate_blocks_constant_model():
    result = report()
    for row in result["predictions"]:
        if row["expected"] != "reject":
            row["predicted"] = 0
    with pytest.raises(ValueError, match="заблокирован"):
        pipeline.validate(result)


def test_gate_checks_invalid_input_and_completeness():
    good = report()
    bad = copy.deepcopy(good)
    bad["predictions"][-1]["predicted"] = 0
    with pytest.raises(ValueError, match="заблокирован"):
        pipeline.validate(bad)
    good["predictions"].pop()
    with pytest.raises(ValueError, match="размер"):
        pipeline.validate(good)


def test_run_lock_creates_nested_airflow_state(tmp_path, monkeypatch):
    state = tmp_path / "airflow" / "run-id"
    monkeypatch.setattr(pipeline, "STATE", state)
    with pipeline.locked():
        assert (state / "lock").is_file()
