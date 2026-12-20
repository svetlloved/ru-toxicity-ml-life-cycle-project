import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(base_url: str, path: str, payload: dict | None = None) -> tuple[int, dict, str]:
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if body else {}
    req = Request(base_url.rstrip("/") + path, data=body, headers=headers)
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.status, json.load(resp), resp.headers["X-Request-ID"]
    except HTTPError as exc:
        with exc:
            return exc.code, json.load(exc), exc.headers["X-Request-ID"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test сервиса токсичности")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--expect-version")
    args = parser.parse_args()
    status, health, _ = request(args.url, "/health")
    assert status == 200 and health["status"] == "ok", health
    status, release, _ = request(args.url, "/version")
    assert status == 200 and release["run_id"], release
    if args.expect_version:
        assert release["version"] == args.expect_version, release

    for text in ["Спасибо за совет!", "Идиот, заткнись.", "Тут есть ошибка в расчёте."]:
        status, result, request_id = request(args.url, "/predict", {"text": text})
        assert status == 200 and result["version"] == release["version"], result
        assert request_id and result["request_id"] == request_id, result
        assert 0.0 <= result["toxic_probability"] <= 1.0, result
        label = "toxic" if result["toxic_probability"] >= 0.5 else "neutral"
        assert result["label"] == label, result
        print(json.dumps(result, ensure_ascii=False))
    status, error, request_id = request(args.url, "/predict", {"text": "   "})
    assert status == 422 and error["request_id"] == request_id, error
    print(json.dumps({"smoke": "passed", **release}))


if __name__ == "__main__":
    main()
