"""Подготовка изолированной среды Windows и запуск локального переводчика."""
import argparse
import hashlib
from importlib import metadata
from pathlib import Path
import subprocess
import sys

from .model import ROOT


def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def install(cuda):
    requirements = ROOT / "requirements.txt"
    variant = "cu128" if cuda else "cpu"
    marker = Path(sys.prefix) / "translator-requirements.sha256"
    versions = {"torch": f"2.9.1+{variant}"}
    for line in requirements.read_text(encoding="utf-8").splitlines():
        if "==" in line:
            key, version = line.split("==")
            versions[key] = version
    fingerprint = hashlib.sha256(requirements.read_bytes() + versions["torch"].encode()).hexdigest()
    if (marker.exists() and marker.read_text(encoding="ascii").strip() == fingerprint
            and all(installed(k) == v for k, v in versions.items())):
        return
    print("Устанавливаю библиотеки для", "NVIDIA CUDA" if cuda else "процессора", flush=True)
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
    subprocess.run([*pip, "install", "--timeout", "120", "--extra-index-url",
                    f"https://download.pytorch.org/whl/{variant}", f"torch=={versions['torch']}",
                    "-r", str(requirements)], check=True)
    subprocess.run([*pip, "check"], check=True)
    marker.write_text(fingerprint, encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cuda", action="store_true")
    mode.add_argument("--cpu", action="store_true")
    parser.add_argument("--check", action="store_true")
    args, server_args = parser.parse_known_args()
    if (sys.version_info[:2] != (3, 10) or sys.maxsize <= 2**32
            or Path(sys.prefix).resolve() != (ROOT / ".venv").resolve()):
        raise SystemExit("Нужна .venv проекта с Python 3.10 x64. Проверьте папку .venv.")
    cuda = args.cuda or (not args.cpu and installed("torch") == "2.9.1+cu128")
    install(cuda)
    if args.check:
        from .translator import Translator
        translator = Translator()
        example = "Анна фотографирует Бориса."
        result = translator.translate(example)
        if result["formula"] != "Фотографировать_2(Анна, Борис)":
            raise SystemExit(f"Проверка перевода не пройдена. Ответ модели {result['raw']!r}")
        print(f"Модель D готова ({translator.device}). {example} → {result['formula']}")
    else:
        from .__main__ import main as serve
        sys.argv[1:] = server_args
        serve()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Не удалось запустить переводчик. {exc}") from exc
