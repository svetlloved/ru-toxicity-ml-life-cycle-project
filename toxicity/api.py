import json
import math
import os
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from toxicity.models import Classifier, load_model
from toxicity.schema import PredictRequest


class Version(BaseModel):
    version: str
    run_id: str


class Prediction(BaseModel):
    label: Literal["toxic", "neutral"]
    toxic_probability: float
    version: str
    request_id: str


def load_release() -> tuple[Version, Classifier]:
    path = Path(os.getenv("RELEASE_FILE", "release/current.json"))
    release = json.loads(path.read_text())
    return Version.model_validate(release), load_model(Path(release["model_dir"]))


def create_app(loader: Callable[[], tuple[Version, Classifier]] = load_release) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        app.state.release, app.state.model = loader()
        yield

    app = FastAPI(title="Классификатор токсичности", lifespan=lifespan)

    @app.middleware("http")
    async def log_request(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started = perf_counter()
        request_id = str(uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        route = request.scope.get("route")
        print(
            json.dumps(
                {
                    "event": "request",
                    "timestamp": datetime.now(UTC).isoformat(),
                    "request_id": request_id,
                    "route": getattr(route, "path", "unknown"),
                    "status": response.status_code,
                    "latency_ms": round((perf_counter() - started) * 1000, 3),
                    "version": app.state.release.version,
                    "input_chars": getattr(request.state, "input_chars", None),
                    "result": getattr(request.state, "result", None),
                }
            ),
            flush=True,
        )
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {
                "detail": "Ожидается поле text, строка от 1 до 2000 символов без NUL.",
                "request_id": request.state.request_id,
            },
            status_code=422,
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/version")
    def version() -> Version:
        return app.state.release

    @app.post("/predict")
    def predict(payload: PredictRequest, request: Request) -> Prediction:
        request.state.input_chars = len(payload.text)
        try:
            score = float(app.state.model.predict_proba([payload.text])[0])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("invalid probability")
        except Exception:  # noqa: BLE001
            raise HTTPException(503, detail="Ошибка классификатора") from None
        label = "toxic" if score >= 0.5 else "neutral"
        request.state.result = label
        return Prediction(
            label=label,
            toxic_probability=score,
            version=app.state.release.version,
            request_id=request.state.request_id,
        )

    return app


app = create_app()
