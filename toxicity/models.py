import json
from pathlib import Path
from typing import Protocol

import joblib


class Classifier(Protocol):
    def predict_proba(self, texts: list[str]) -> list[float]: ...


class Baseline:
    def __init__(self, path: Path):
        self.model = joblib.load(path / "model.joblib")

    def predict_proba(self, texts: list[str]) -> list[float]:
        return self.model.predict_proba(texts)[:, 1].tolist() if texts else []


class RuBert:
    def __init__(self, path: Path, max_length: int):
        from transformers import BertForSequenceClassification, BertTokenizerFast

        self.tokenizer = BertTokenizerFast.from_pretrained(str(path), local_files_only=True)
        self.model = BertForSequenceClassification.from_pretrained(str(path), local_files_only=True)
        self.model.eval()
        self.max_length = max_length

    def predict_proba(self, texts: list[str]) -> list[float]:
        import torch

        scores: list[float] = []
        with torch.inference_mode():
            for offset in range(0, len(texts), 32):
                inputs = self.tokenizer(
                    texts[offset : offset + 32],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                logits = self.model(**inputs).logits
                scores.extend(logits.softmax(dim=1)[:, 1].tolist())
        return scores


def load_model(path: Path) -> Classifier:
    meta = json.loads((path / "metadata.json").read_text())
    match meta["kind"]:
        case "baseline":
            return Baseline(path)
        case "rubert":
            return RuBert(path, meta["params"]["max_length"])
        case _:
            raise ValueError("Unknown model kind")
