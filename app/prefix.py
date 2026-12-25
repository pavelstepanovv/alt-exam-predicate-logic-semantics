"""Одна префиксная формула, без скобок и меток pred/var/const."""
from functools import lru_cache
import re

from .logic import TRANSLATION_ARITIES, valid_predicate

POLICY = "prefix-v1"
BINARY = ("and", "or", "implies")
BINDERS = ("exists", "forall")
LIMIT = 64


class _Pending(Exception):
    """Доступные следующие слова для ещё не законченной формулы."""


def _open_arity(word):
    if word.startswith("@") and 4 <= len(word) <= LIMIT + 3 and word[-1] in "12":
        arity = int(word[-1])
        if valid_predicate(word[1:], arity):
            return arity
    return None


class PrefixGrammar:
    def __init__(self, schema, entities, max_depth=12):
        self.arities = {name: info["arity"] for name, info in schema["predicates"].items()
                        if info["arity"] in TRANSLATION_ARITIES}
        self.variables = tuple(schema["variables"])
        self.names = tuple(entities)
        self.max_depth = max_depth

    def _read(self, words):
        # Один алгоритм проверяет готовый ответ и вычисляет продолжения.
        pos = 0

        def take(options, allow_open=False):
            nonlocal pos
            if pos == len(words):
                raise _Pending(tuple(options), allow_open)
            token = words[pos]
            pos += 1
            if token not in options and not (allow_open and _open_arity(token)):
                raise ValueError(f"Недопустимый элемент {pos} — {token}")
            return token

        def formula(env, depth):
            terms = env + self.names
            free = tuple(v for v in self.variables if v not in env)
            options = list(self.arities) if terms else []
            if depth < self.max_depth:
                if terms or depth + 1 < self.max_depth:
                    options.extend(("not", *BINARY))
                if free:
                    options.extend(BINDERS)
            op = take(options, bool(terms))
            if op in BINDERS:
                var = take(free)
                return [op, var, formula(env + (var,), depth + 1)]
            if op == "not":
                return [op, formula(env, depth + 1)]
            if op in BINARY:
                return [op, formula(env, depth + 1), formula(env, depth + 1)]
            args = []
            for _ in range(self.arities.get(op) or _open_arity(op)):
                term = take(terms)
                args.append(["var" if term in env else "const", term])
            return ["pred", op, *args]

        result = formula((), 0)
        if pos != len(words):
            raise ValueError("Лишние элементы после формулы")
        return result

    def parse(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > 40000:
            raise ValueError("Пустой или слишком длинный ответ")
        try:
            return self._read(text.split())
        except _Pending:
            raise ValueError("Не хватает аргументов или части формулы") from None

    def next_words(self, words):
        try:
            self._read(words)
        except _Pending as pending:
            return pending.args
        return (), False


class PrefixVocabulary:
    """Общая таблица частей слов mT5. Не содержит слов из эталонов."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pieces = {}
        self.initial, self.middle, self.hyphen = [], [], []
        self.endings = {}
        special = set(tokenizer.all_special_ids)
        for piece, index in tokenizer.get_vocab().items():
            if index in special:
                continue
            self.pieces[index] = piece
            if re.fullmatch(r"[А-ЯЁA-Z][а-яёa-z0-9]*(?:_[12]?)?", piece):
                self.initial.append(index)
            elif re.fullmatch(r"[а-яёa-z0-9]+(?:_[12]?)?", piece):
                self.middle.append(index)
            elif re.fullmatch(r"-(?:[а-яёa-z0-9]+(?:_[12]?)?)?", piece):
                self.hyphen.append(index)
            if piece in ("_", "_1", "_2", "1", "2"):
                self.endings[piece] = index
        self.at = self.encode("@")
        if len(self.at) != 1 or self.pieces[self.at[0]] != "▁@":
            raise ValueError("Ожидался токен mT5 для начала полного предиката")

    @lru_cache(maxsize=256)
    def encode(self, word):
        return tuple(self.tokenizer.encode(word, add_special_tokens=False))

    @lru_cache(maxsize=160)
    def open_next(self, length, hyphen):
        if length == 0:
            return self.initial
        ids = []
        if not hyphen:
            ids.extend(self.endings[k] for k in ("_", "_1", "_2") if k in self.endings)
        if length < LIMIT:
            remaining = LIMIT - length
            for group in (self.middle, [] if hyphen else self.hyphen):
                ids.extend(i for i in group if len(self.pieces[i].split("_")[0]) <= remaining
                           and not (self.pieces[i] == "-" and remaining == 1))
        return ids


class PrefixDecoder:
    """Учитывает границы слов SentencePiece, в том числе отдельный токен ▁."""
    def __init__(self, vocabulary, schema, entities):
        self.vocab = vocabulary
        self.grammar = PrefixGrammar(schema, entities)

    def allowed(self, identifiers):
        vocab = self.vocab
        tok = vocab.tokenizer
        if tok.eos_token_id in identifiers:
            return [tok.pad_token_id, tok.eos_token_id]
        if identifiers and identifiers[0] == tok.pad_token_id:
            identifiers = identifiers[1:]
        if not identifiers:
            return self._starts(*self.grammar.next_words(()))
        pieces = [vocab.pieces[i] for i in identifiers]
        start = max(i for i, piece in enumerate(pieces) if piece.startswith("▁"))
        # SentencePiece отмечает пробел символом ▁, а не обычным пробелом.
        done = "".join(pieces[:start]).replace("▁", " ").split()
        current = "".join(pieces[start:])[1:]
        if current.startswith("@"):
            if _open_arity(current):
                return self._starts(*self.grammar.next_words([*done, current]))
            if current.endswith("_"):
                return [vocab.endings[k] for k in ("1", "2")]
            return vocab.open_next(len(current) - 1, current.endswith("-"))

        options, _ = self.grammar.next_words(done)
        tail = tuple(identifiers[start:])
        result = set()
        for word in options:
            code = vocab.encode(word)
            if code[:len(tail)] != tail:
                continue
            if len(code) > len(tail):
                result.add(code[len(tail)])
            else:
                result.update(self._starts(*self.grammar.next_words([*done, word])))
        if not result:
            raise ValueError("Недопустимый префикс ответа mT5")
        return sorted(result)

    def _starts(self, words, allow_open):
        ids = {self.vocab.encode(word)[0] for word in words}
        if allow_open:
            ids.add(self.vocab.at[0])
        return sorted(ids) or [self.vocab.tokenizer.eos_token_id]
