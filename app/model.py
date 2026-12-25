"""Скачивание базовой mT5-small фиксированной версии."""

import hashlib
import os
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def download():
    """Загружаем файлы только при отсутствии или повреждении базовой модели."""
    config = model_config()
    directory = ROOT / config["base_directory"]
    expected = config["base_sha256"]
    if all((directory / name).is_file() and digest(directory / name) == checksum for name, checksum in expected.items()):
        return directory
    print("Скачиваю mT5-small с Hugging Face и проверяю файлы (около 1,2 ГБ).", flush=True)
    from huggingface_hub import snapshot_download
    damaged = [name for name, checksum in expected.items()
               if (directory / name).is_file() and digest(directory / name) != checksum]
    snapshot_download(repo_id=config["model"], revision=config["revision"],
                      allow_patterns=list(expected), local_dir=directory, force_download=bool(damaged))
    for name, checksum in expected.items():
        if digest(directory / name) != checksum:
            raise ValueError("Не совпадает контрольная сумма: " + name)
    return directory


def model_config():
    return json.loads((ROOT / "models/model.json").read_text(encoding="utf-8"))


def tokenizer_and_snapshot(config):
    snapshot = download()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=False, legacy=True, local_files_only=True)
    tokenizer.model_max_length = config["max_input_tokens"]
    return tokenizer, snapshot
