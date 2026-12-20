import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from toxicity import data
from toxicity.models import load_model


def fit_baseline(train: list[tuple[str, int]], out: Path) -> dict:
    texts, labels = zip(*train, strict=True)
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True
    )
    classifier = LogisticRegression(
        C=4.0, class_weight="balanced", max_iter=500, random_state=data.SEED
    )
    model = make_pipeline(vectorizer, classifier)
    model.fit(list(texts), list(labels))
    joblib.dump(model, out / "model.joblib", compress=3)
    return {
        "analyzer": vectorizer.analyzer,
        "ngram_range": vectorizer.ngram_range,
        "min_df": vectorizer.min_df,
        "sublinear_tf": vectorizer.sublinear_tf,
        "C": classifier.C,
        "class_weight": classifier.class_weight,
        "max_iter": classifier.max_iter,
    }


def fit_rubert(train: list[tuple[str, int]], out: Path) -> dict:
    import torch
    from transformers import BertForSequenceClassification, BertTokenizerFast

    torch.manual_seed(data.SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    source = str(data.pretrained_dir())
    tokenizer = BertTokenizerFast.from_pretrained(source, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(
        source, local_files_only=True, num_labels=2
    )
    model.bert.embeddings.requires_grad_(False)
    model.train()
    lr, epochs, batch_size, max_length = 1e-4, 3, 32, 64
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    for epoch in range(epochs):
        total = 0.0
        order = torch.randperm(len(train)).tolist()
        for start in range(0, len(train), batch_size):
            batch = [train[i] for i in order[start : start + batch_size]]
            texts, labels = zip(*batch, strict=True)
            inputs = tokenizer(
                list(texts),
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs, labels=torch.tensor(labels)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(batch)
        print(f"epoch {epoch + 1}/{epochs}, train loss {total / len(train):.4f}", flush=True)
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    return {
        "source": data.BASE_MODEL,
        "source_revision": data.MODEL_REVISION,
        "epochs": epochs,
        "batch_size": batch_size,
        "max_length": max_length,
        "learning_rate": lr,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "frozen_layers": "embeddings",
        "grad_clip": 1.0,
        "device": "cpu",
        "threads": 4,
    }


def dump(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def fit(kind: str, root: Path) -> None:
    train, holdout = data.prepare()
    root.mkdir(exist_ok=True, parents=True)
    dest = root / kind
    if dest.exists():
        raise FileExistsError(f"{dest} already exists. Use --output-root for a fresh training run.")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / kind
        out.mkdir()
        started = perf_counter()
        params = fit_baseline(train, out) if kind == "baseline" else fit_rubert(train, out)
        seconds = perf_counter() - started
        packages = ["numpy", "scikit-learn", "joblib"]
        if kind == "rubert":
            packages.extend(["torch", "transformers", "safetensors"])
        hashes = {p.name: data.sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
        meta = {
            "kind": kind,
            "params": params,
            "versions": {"python": platform.python_version(), **{p: version(p) for p in packages}},
            "dataset": data.DATASET,
            "dataset_revision": data.DATA_REVISION,
            "dataset_sha256": data.DATA_HASHES,
            "train_size": len(train),
            "holdout_size": len(holdout),
            "train_positive": sum(y for _, y in train),
            "holdout_positive": sum(y for _, y in holdout),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "train_command": f"python -m toxicity.train {kind} --output-root {root}",
            "seed": data.SEED,
            "model_sha256": hashes,
            "training_seconds": seconds,
            "preprocessing_version": "paradetox-official-splits-v1",
            "feature_version": "char-wb-v1" if kind == "baseline" else "rubert-wordpiece-v1",
        }
        dump(out / "metadata.json", meta)
        model = load_model(out)
        labels = [y for _, y in holdout]
        scores = model.predict_proba([text for text, _ in holdout])
        predictions = [int(score >= 0.5) for score in scores]
        meta["holdout"] = {
            "f1_macro": float(f1_score(labels, predictions, average="macro")),
            "f1_toxic": float(f1_score(labels, predictions)),
            "accuracy": float(accuracy_score(labels, predictions)),
            "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        }
        with (out / "holdout.jsonl").open("w") as stream:
            for (text, y), score, pred in zip(holdout, scores, predictions, strict=True):
                key = hashlib.sha256(data.normalized(text).encode()).hexdigest()[:16]
                row = {"id": key, "expected": y, "score": score, "predicted": pred}
                stream.write(json.dumps(row) + "\n")
        dump(out / "metadata.json", meta)
        out.rename(dest)
        print(kind, meta["holdout"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["baseline", "rubert"])
    parser.add_argument("--output-root", type=Path, default=Path("models"))
    args = parser.parse_args()
    fit(args.kind, args.output_root)
