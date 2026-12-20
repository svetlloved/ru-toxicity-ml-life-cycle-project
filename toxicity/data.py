import csv
import hashlib
import json
import re
import tempfile
import unicodedata
from pathlib import Path
from urllib.request import urlopen

from sklearn.model_selection import train_test_split

CACHE = Path("data/cache")
DATASET = "s-nlp/ru_paradetox"
DATA_REVISION = "5ca97eb0cb200eeb490791bd38028bfca9744e10"
BASE_MODEL = "cointegrated/rubert-tiny"
MODEL_REVISION = "5441c5ea8026d4f6d7505ec004845409f1259fb1"
SEED = 42
TRAIN_SIZE = 6000

DATA_HASHES = {
    "train.tsv": "f5d09e9557c2a1c216e6144435435247d0493680cdc9912b2eb90a2678c64e3a",
    "dev.tsv": "734b23c77dbea04c80cff35e473260a9a292e0cbbf3f118fb5639da8e1387151",
}
MODEL_HASHES = {
    "config.json": "b7c05fdfcd0074315a9261876e0b5933856ad30fdb0a04017644c2857d102331",
    "model.safetensors": "69a21c123d486ce14f4d466a4a8966cd96c40d05e1fd961acd3e1373d1637e6a",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer.json": "b177f8e2180f8c6e966217bafa371a76523c1d079a1a83e089ffcb2296845231",
    "tokenizer_config.json": "fd8165d134305737020b2d6e7eb5a69e96af79ae76b97ee05f50efd8e9c367df",
    "vocab.txt": "f23c30b6a1f1b21926ef659a07c1bfaddd2fce80fbfd388226c5c10a0b8d80be",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_files(base_url: str, directory: Path, hashes: dict[str, str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, checksum in hashes.items():
        dest = directory / name
        if dest.exists() and sha256(dest) == checksum:
            continue
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            try:
                with urlopen(f"{base_url}/{name}", timeout=90) as response:
                    while block := response.read(1024 * 1024):
                        tmp.write(block)
                tmp.flush()
                if sha256(tmp_path) != checksum:
                    raise ValueError(f"SHA256 mismatch for {name}")
                tmp_path.replace(dest)
            finally:
                tmp_path.unlink(missing_ok=True)


def normalized(text: str) -> str:
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def pairs(path: Path) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [
            (r["ru_toxic_comment"].strip(), r["ru_neutral_comment"].strip())
            for r in csv.DictReader(stream, delimiter="\t")
        ]


def unpack(rows: list[tuple[str, str]]) -> list[tuple[str, int]]:
    samples: dict[str, tuple[str, int]] = {}
    conflicts: set[str] = set()
    for pair in rows:
        for text, label in zip(pair, (1, 0), strict=True):
            key = normalized(text)
            if not key:
                continue
            if key in samples and samples[key][1] != label:
                conflicts.add(key)
            samples[key] = (text, label)
    return [sample for key, sample in sorted(samples.items()) if key not in conflicts]


def prepare() -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATA_REVISION}"
    fetch_files(url, CACHE, DATA_HASHES)
    dev = pairs(CACHE / "dev.tsv")
    dev_keys = {normalized(text) for pair in dev for text in pair}
    manual_keys = {
        normalized(json.loads(line)["text"])
        for line in Path("eval/cases.jsonl").read_text().splitlines()
        if isinstance(json.loads(line).get("text"), str)
    }
    train_pairs = pairs(CACHE / "train.tsv")
    blocked = dev_keys | manual_keys
    blocked_originals = {
        normalized(original)
        for original, rewrite in train_pairs
        if normalized(original) in blocked or normalized(rewrite) in blocked
    }
    available = unpack(
        [pair for pair in train_pairs if normalized(pair[0]) not in blocked_originals]
    )
    train, _ = train_test_split(
        available, train_size=TRAIN_SIZE, stratify=[y for _, y in available], random_state=SEED
    )
    return list(train), unpack(dev)


def pretrained_dir() -> Path:
    folder = CACHE / "rubert-tiny"
    fetch_files(
        f"https://huggingface.co/{BASE_MODEL}/resolve/{MODEL_REVISION}", folder, MODEL_HASHES
    )
    return folder
