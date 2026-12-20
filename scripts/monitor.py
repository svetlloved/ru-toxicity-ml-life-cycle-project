import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median


def summarize(path: Path) -> dict:
    by_version: dict[str, list[dict]] = {}
    for line in path.read_text().splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            if row.get("event") == "request":
                by_version.setdefault(row["version"], []).append(row)
    summary = {}
    for version, requests in by_version.items():
        predictions = [r for r in requests if r["route"] == "/predict" and r["status"] == 200]
        times = sorted(r["latency_ms"] for r in predictions)
        summary[version] = {
            "requests": len(requests),
            "http_statuses": dict(sorted(Counter(r["status"] for r in requests).items())),
            "successful_predictions": len(times),
            "predict_p50_ms": median(times) if times else None,
            "predict_p95_ms": times[math.ceil(0.95 * len(times)) - 1] if times else None,
            "mean_valid_input_chars": (
                round(sum(r["input_chars"] for r in predictions) / len(times), 1) if times else None
            ),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сводка по JSONL-логам сервиса")
    parser.add_argument("log", type=Path)
    print(json.dumps(summarize(parser.parse_args().log), ensure_ascii=False, indent=2))
