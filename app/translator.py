"""Перевод с помощью mT5-small и адаптера D."""
import hashlib
import json
from threading import Lock

from .abstraction import abstract_input, grammar_args, restore
from .model import ROOT, digest, tokenizer_and_snapshot
from .logic import format_formula, signature
from .nlp import NatashaAnalyzer
from .prediction import generate_responses
from .prefix import POLICY, PrefixDecoder, PrefixGrammar, PrefixVocabulary


FINAL = ROOT / "models/final_d"


def load_config():
    cfg = json.loads((FINAL / "final.json").read_text(encoding="utf-8"))
    if (cfg["representation"] != "D-prefix-v1" or cfg["modes"] != ["abstract"]
            or cfg["output_format"] != POLICY or not cfg["constrained_decoding"]):
        raise ValueError("Ожидается финальная модель D с префиксным выходом.")
    if digest(FINAL / "adapter_model.safetensors") != cfg["weights_sha256"]:
        raise ValueError("Повреждены веса адаптера D.")
    for path, expected in cfg["files_sha256"].items():
        content = (ROOT / path).read_text(encoding="utf-8").encode("utf-8")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Файл {path} не совпадает с версией модели D.")
    return cfg


def tokenize_input(text, tokenizer, max_tokens):
    ids = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
    if len(ids) > max_tokens:
        raise ValueError(f"Вход не помещается целиком: {len(ids)} > {max_tokens}; обрезание запрещено")
    if tokenizer.unk_token_id in ids:
        raise ValueError("Токенизатор теряет символ входа")
    return ids


def render_answer(raw, context):
    """Сырой текст всегда остаётся доступен, даже при ошибке восстановления."""
    result = {"raw": raw, "formula": None, "warning": None}
    try:
        tree = PrefixGrammar(*grammar_args(context)).parse(raw)
        restored = restore(tree, context)
        names = {v: v for k, v in context["symbols"].items() if k.startswith("a")}
        signature(restored, names)
        result["formula"] = format_formula(restored, names)
    except (ValueError, KeyError, TypeError, IndexError) as error:
        result["warning"] = f"Не удалось восстановить формулу. {error}"
    return result


def analysis_rows(record):
    syntax = record["status"] == "ok"
    source = record if syntax else record.get("raw_analysis", {})
    words = [w for w in source.get("tokens", []) if w["pos"] != "PUNCT"]
    numbers = {w["id"]: i for i, w in enumerate(words, 1)}
    rows = []
    for w in words:
        head = numbers.get(w.get("head_id"))
        rows.append({"word": w["text"], "lemma": w["lemma"], "pos": w["pos"],
                     "case": w["feats"].get("Case"), "rel": w.get("rel") if syntax else None,
                     "head": head if syntax else None})
    return rows


class Translator:
    def __init__(self):
        cfg = self.cfg = load_config()
        self.tokenizer, snapshot = tokenizer_and_snapshot(cfg)
        import torch
        from peft import PeftModel
        from transformers import MT5ForConditionalGeneration

        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        base = MT5ForConditionalGeneration.from_pretrained(snapshot, dtype=torch.float32, local_files_only=True)
        self.model = PeftModel.from_pretrained(base, FINAL, is_trainable=False, local_files_only=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self.vocab = PrefixVocabulary(self.tokenizer)
        self.analyzer = NatashaAnalyzer()
        self.lock = Lock()

    def translate(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Введите предложение.")
        text = " ".join(text.split())
        if len(text) > 1600:
            raise ValueError("Сократите предложение до 1 600 знаков.")
        with self.lock:
            record = self.analyzer.parse_text(text)
            ctx = abstract_input(text, record, seed=self.cfg["evaluation_seed"])
            ids = tokenize_input(ctx["input"], self.tokenizer, self.cfg["max_input_tokens"])
            decoder = PrefixDecoder(self.vocab, *grammar_args(ctx))
            response, = generate_responses(self.model, self.tokenizer, [{"id": "demo", "input_ids": ids}],
                                            max_new_tokens=self.cfg["max_target_tokens"],
                                            constraints={"demo": decoder})
            answer = render_answer(response["raw_response"], ctx)
            return dict(answer, text=text, input=ctx["input"], symbols=ctx["symbols"],
                        status=ctx["analysis_status"], tokens=analysis_rows(record))
