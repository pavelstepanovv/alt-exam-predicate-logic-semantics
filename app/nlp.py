"""Разбор русского текста Natasha: без чтения формул и смысловых меток."""

from collections import defaultdict
from copy import deepcopy
import re


TOKEN_FIELDS = {"id", "start", "stop", "text", "lemma", "pos", "feats", "head_id", "rel"}
POS_TAGS = set("ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split())


def validate_parse(record):
    """Структурная проверка. Не исправляет леммы, падежи или зависимости."""
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    text, tokens, sentences = record["text"], record["tokens"], record["sentences"]
    require(isinstance(text, str) and bool(text.strip()), "Пустой исходный текст")
    require(record["status"] == "ok" and bool(tokens) and bool(sentences), "Нет слов или предложений")
    require(len({t["id"] for t in tokens}) == len(tokens), "Повторяются номера слов")
    previous = 0
    covered = set()
    for token in tokens:
        require(set(token) == TOKEN_FIELDS, "Лишние или отсутствующие поля слова")
        start, stop = token["start"], token["stop"]
        require(type(start) is int and type(stop) is int and previous <= start < stop <= len(text), "Неверные границы слова")
        require(text[start:stop] == token["text"], "Слово не совпадает с исходным текстом")
        require(not text[previous:start].strip(), "Пропущен фрагмент исходного текста")
        previous = stop
        require(isinstance(token["lemma"], str) and bool(token["lemma"]), "Нет начальной формы слова")
        require(token["pos"] in POS_TAGS, "Неизвестная часть речи")
        require(isinstance(token["feats"], dict) and all(isinstance(k, str) and isinstance(v, str) and k and v for k, v in token["feats"].items()), "Некорректные грамматические признаки")
        require(isinstance(token["rel"], str) and bool(re.fullmatch(r"[a-z]+(?::[a-z]+)?", token["rel"])), "Нет типа связи")
    require(not text[previous:].strip(), "Пропущен конец текста")
    by_id = {t["id"]: t for t in tokens}
    previous = 0
    for number, sentence in enumerate(sentences, 1):
        require(set(sentence) == {"id", "start", "stop", "token_ids"}, "Неверные поля предложения")
        require(sentence["id"] == number and previous <= sentence["start"] < sentence["stop"] <= len(text), "Неверные границы предложения")
        previous = sentence["stop"]
        ids = sentence["token_ids"]
        require(ids == [f"{number}_{i}" for i in range(1, len(ids)+1)] and bool(ids), "Неверная нумерация слов предложения")
        require(not covered.intersection(ids) and all(i in by_id for i in ids), "Неверный состав предложения")
        covered.update(ids)
        root = f"{number}_0"
        require(sum(by_id[i]["head_id"] == root for i in ids) == 1, "Должна быть одна главная вершина предложения")
        for identifier in ids:
            token = by_id[identifier]
            require(sentence["start"] <= token["start"] < token["stop"] <= sentence["stop"], "Слово вне предложения")
            require(token["head_id"] in ids or token["head_id"] == root, "Ссылка на отсутствующее слово или другое предложение")
            require((token["rel"] == "root") == (token["head_id"] == root), "Не согласована главная вершина")
            chain, current = set(), identifier
            while current != root:
                require(current not in chain, "Циклическая связь между словами")
                require(current in by_id and current in ids, "Неверная цепочка связей")
                chain.add(current)
                current = by_id[current]["head_id"]
    require(covered == set(by_id), "Не все слова включены в предложения")


class NatashaAnalyzer:
    def __init__(self):
        from natasha import Segmenter, NewsEmbedding, NewsMorphTagger, NewsSyntaxParser, MorphVocab
        self.segmenter = Segmenter()
        embedding = NewsEmbedding()
        self.morph = NewsMorphTagger(embedding)
        self.syntax = NewsSyntaxParser(embedding)
        self.vocab = MorphVocab()

    def analyze(self, text):
        from natasha import Doc
        doc = Doc(text)
        doc.segment(self.segmenter)
        doc.tag_morph(self.morph)
        for token in doc.tokens:
            token.lemmatize(self.vocab)
        doc.parse_syntax(self.syntax)
        return {"tokens": [{key: deepcopy(getattr(token, key)) for key in TOKEN_FIELDS} for token in doc.tokens],
                "sentences": [{"id": i, "start": sent.start, "stop": sent.stop, "token_ids": [t.id for t in sent.tokens]}
                              for i, sent in enumerate(doc.sents, 1)]}

    def parse_text(self, text):
        """При ошибке дерева повторяем разбор и сохраняем доступную морфологию."""
        for attempt in (1, 2):
            body = None
            try:
                body = self.analyze(text)
                record = dict(body, text=text, status="ok", attempts=attempt)
                validate_parse(record)
                return record
            except Exception:
                if attempt == 2:
                    if not body or not body.get("tokens"):
                        raise ValueError("Не удалось разобрать фразу. Введите одно предложение.")
                    return {"text": text, "status": "missing", "raw_analysis": body}


def _role(word, children, syntax, siblings=()):
    """Гипотеза для одного слова. У глагола может быть несколько арностей."""
    pos = word["pos"]
    if pos == "PROPN":
        return ["a", "C"]
    if pos == "ADV":
        return ["P"]
    if pos == "X":
        return ["UNK", "C"]
    if pos == "NOUN":
        # «Теорема Ферма» может потребовать второй аргумент. Выбор
        # остаётся за моделью, обычные определения используют один объект.
        dependent = any(c["rel"] in {"nmod", "appos"} or c["lemma"] == "чей" for c in children)
        # «Деталь из партии» иногда разбирается с привязкой обоих
        # существительных к глаголу вместо зависимости между ними.
        indirect = syntax and word["rel"] == "obj" and any(c["rel"] == "obl" for c in siblings)
        return ["C", "R2"] if dependent or indirect or not syntax else ["C"]
    if pos == "ADJ":
        return ["P"]
    if pos != "VERB":
        return [] if pos in {"PUNCT", "ADP", "PART", "CCONJ", "SCONJ", "DET", "AUX", "NUM"} else ["UNK"]
    return ["P", "R2"]


def from_analysis(text, record):
    if record["text"] != text:
        raise ValueError("Разбор относится к другому предложению")
    syntax = record["status"] == "ok"
    source = record if syntax else record.get("raw_analysis", {})
    words = source.get("tokens", [])
    children = defaultdict(list)
    if syntax:
        for word in words:
            children[word["head_id"]].append(word)
    tokens = []
    for word in words:
        token = {key: word[key] for key in ("id", "text", "lemma", "pos", "feats", "start", "stop")}
        if syntax:
            token.update(head_id=word["head_id"], rel=word["rel"])
        token["candidates"] = _role(word, children[word["id"]], syntax, children.get(word.get("head_id"), ()))
        tokens.append(token)
    return {"text": text, "mode": "syntax" if syntax else "morph" if tokens else "text", "tokens": tokens}
