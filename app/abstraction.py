"""Временные обозначения для входа D и восстановление названий."""
from copy import deepcopy
from functools import lru_cache
import random
import re

from .logic import check_translation_language, valid_predicate
from .nlp import from_analysis

ARITY = {"C": 1, "P": 1, "R": 2}
PREFIX = {"C": "C", "P": "P", "R2": "R", "a": "a"}


@lru_cache(maxsize=1)
def _morphology():
    # Тот же морфологический анализатор, что используется внутри Natasha.
    from pymorphy2 import MorphAnalyzer
    return MorphAnalyzer()


@lru_cache(maxsize=8192)
def _forms(word, lemma):
    forms = _morphology().parse(word)
    preferred = next((f for f in forms if name_key(f.normal_form) == name_key(lemma)), forms[0])
    base = preferred.normal_form if name_key(preferred.normal_form) == name_key(lemma) else lemma
    proper = sorted({f.normal_form.capitalize() for f in forms if "Name" in f.tag})
    # Если анализатор видит только множественное число (например, Паули),
    # сохраняем также исходное написание возможной несклоняемой фамилии.
    if word[:1].isupper() and all("plur" in f.tag for f in forms) and proper:
        proper.append(word)
    # При расхождении морфологического и синтаксического анализа
    # оставляем модели альтернативную лемму, не заглядывая в ответ.
    verbs = {f.normal_form.capitalize() for f in forms if f.tag.POS in {"VERB", "INFN", "PRTS", "PRTF"}}
    adjectives = {f.normal_form.capitalize() for f in forms if f.tag.POS == "ADJS"}
    return base.capitalize(), proper, sorted(verbs), sorted(adjectives)


def name_key(name):
    return name.casefold().replace("ё", "е")


def _abstract_sentence(text, parsed, candidates, slots):
    """D. Кодируем имена и предикаты, сохраняя варианты разбора."""
    tokens = parsed["tokens"]
    if not tokens:
        raise ValueError("Для абстрактного входа D нужны хотя бы словоформы")
    words = [w for w in tokens if w["pos"] != "PUNCT"]
    numbers = {w["id"]: i for i, w in enumerate(words, 1)}
    # Код названия в кавычках привязан к его словам без раскрытия названия.
    titles = [(m.start(1), m.end(1), slots["a", m[1]]) for m in re.finditer("«([^»]+)»", text)]
    # В обороте «по крайней мере» два слова выглядят как признак и класс.
    markers = [m.span() for m in re.finditer(r"\bпо\s+крайней\s+мере\b", text, re.IGNORECASE)]
    sentence, lines = [], []
    previous = 0
    for word, choices in zip(tokens, candidates, strict=True):
        raw, pos = word["text"], word["pos"]
        if word["start"] > previous:
            sentence.append(" ")
        previous = word["stop"]
        if pos == "PUNCT":
            sentence.append(raw)
            continue
        codes = [slots[choice] for choice in choices]
        for start, end, code in titles:
            if start <= word["start"] and word["stop"] <= end and code not in codes:
                codes.append(code)
        # Операторы не должны исчезнуть, даже если Natasha считает их предикатами.
        function = pos in {"ADP", "PART", "CCONJ", "SCONJ", "DET", "PRON", "NUM", "AUX"}
        logical = word["lemma"].casefold() in {"существовать", "быть", "есть", "являться", "нет",
                                               "неверно", "одновременно", "тогда", "где", "когда"}
        logical = logical or any(start <= word["start"] < end for start, end in markers)
        unknown = "UNK" in word["candidates"]
        visible = function or logical or unknown or not codes
        label = raw if visible else "/".join(codes)
        sentence.append(label)
        fields = [str(numbers[word["id"]]), label]
        if visible:
            fields.extend(codes)
        if unknown:
            fields.append("UNK")
        fields.extend((pos, word["feats"].get("Case", "_")))
        if parsed["mode"] == "syntax":
            head = 0 if word["rel"] == "root" else numbers.get(word["head_id"], "_")
            fields.extend((word["rel"], str(head)))
        lines.append(" ".join(fields))
    return "\n".join(["fol: " + "".join(sentence), *lines])


def abstract_input(text, analysis, *, seed):
    parsed = from_analysis(text, analysis)
    rng = random.Random(seed)
    tokens = parsed["tokens"]
    candidates = []
    for token in tokens:
        raw = token["text"]
        choices = []
        if token["pos"] not in {"PUNCT", "ADP", "PART", "CCONJ", "SCONJ", "DET", "NUM"}:
            label, proper, verbs, adjectives = _forms(raw, token["lemma"])
            for kind in token["candidates"]:
                if kind == "C" and token["pos"] == "PROPN" and proper:
                    continue
                if kind in PREFIX and kind != "a":
                    choices.append((PREFIX[kind], label))
            if token["pos"] in {"VERB", "NOUN", "ADJ", "X"}:
                for verb in verbs:
                    if token["pos"] != "VERB" or verb != label:
                        choices.extend((role, verb) for role in ("P", "R"))
                choices.extend(("P", adj) for adj in adjectives)
            if proper or "a" in token["candidates"] or (raw[:1].isupper() and token["pos"] in {"NOUN", "ADJ"}):
                # Сохраняем вариант имени и при ошибке регистра или части речи.
                if len(raw) > 1 or "a" in token["candidates"]:
                    names = set(proper + [label])
                    choices.extend(("a", name) for name in sorted(names))
        candidates.append(list(dict.fromkeys(
            (role, value) for role, value in choices
            if role == "a" or valid_predicate(f"{value}_{ARITY[role]}", ARITY[role])
        )))
    titles = [("a", name) for name in re.findall("«([^»]+)»", text)]
    slots = {}
    for prefix in (*ARITY, "a"):
        values = sorted({name for group in [*candidates, titles] for role, name in group if role == prefix})
        for name, number in zip(values, rng.sample(range(1, max(8, len(values)) + 1), len(values))):
            slots[prefix, name] = prefix + str(number)

    catalog = {code: name for (_, name), code in sorted(slots.items())}
    return {"input": _abstract_sentence(text, parsed, candidates, slots),
            "symbols": catalog, "analysis_status": parsed["mode"]}


def grammar_args(context):
    predictions = {code: {"arity": ARITY[code[0]]} for code in context["symbols"] if code[0] != "a"}
    names = {code: name for code, name in context["symbols"].items() if code[0] == "a"}
    return {"predicates": predictions, "variables": ("x", "y", "z", "u"), "open_names": True}, names


def _atoms(formula):
    if formula[0] == "pred":
        yield formula
    else:
        for node in formula[1:]:
            if isinstance(node, list):
                yield from _atoms(node)


def restore(formula, context):
    check_translation_language(formula)
    result = deepcopy(formula)
    symbols = context["symbols"]
    for node in _atoms(result):
        code = node[1]
        if code.startswith("@") and valid_predicate(code[1:], len(node) - 2):
            node[1] = code[1:]
        elif code in symbols and ARITY.get(code[0]) == len(node) - 2:
            node[1] = f"{symbols[code]}_{ARITY[code[0]]}"
        else:
            raise ValueError(f"Недопустимый предикат {code}")
        if not valid_predicate(node[1], len(node) - 2):
            raise ValueError(f"Недопустимое имя предиката {node[1]}")
        for term in node[2:]:
            if term[0] == "const":
                name = symbols[term[1]]
                term[1] = name
    return result
