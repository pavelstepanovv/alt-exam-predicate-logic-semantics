"""Проверка формулы и вывод с именами участников."""
import re

_CONNECTIVES = {"and": "∧", "or": "∨", "implies": "→"}
COUNTS = {"exactly": "=", "at_least": "≥", "at_most": "≤"}
_QUANTIFIERS = {"forall": "∀", "exists": "∃"}


def _check_name(value, path):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: ожидается непустая строка.")


def _check_entities(entities):
    if not isinstance(entities, dict):
        raise ValueError("entities: ожидается словарь идентификаторов и имён участников.")
    for entity_id, name in entities.items():
        _check_name(entity_id, "Идентификатор участника в entities")
        _check_name(name, f"entities[{entity_id!r}]")


def _validate_tree(formula, entities):
    active = set()

    def visit(node, bound, path):
        if not isinstance(node, list) or not node:
            raise ValueError(f"{path}: формула должна быть непустым списком.")
        if id(node) in active:
            raise ValueError(f"{path}: циклическая ссылка вместо дерева формулы.")
        active.add(id(node))
        try:
            operation = node[0]
            _check_name(operation, f"{path}[0]: операция")

            if operation == "pred":
                if len(node) < 2:
                    raise ValueError(f"{path}: у pred не указано имя предиката.")
                name = node[1]
                _check_name(name, f"{path}[1]: имя предиката")
                for index, term in enumerate(node[2:], start=2):
                    term_path = f"{path}[{index}]"
                    if (not isinstance(term, list) or len(term) != 2
                            or term[0] not in ("var", "const")):
                        raise ValueError(f"{term_path}: ожидается терм ['var', имя] или ['const', id].")
                    kind, value = term
                    _check_name(value, term_path)
                    if kind == "var" and value not in bound:
                        raise ValueError(f"{term_path}: переменная {value} не связана квантором.")
                    if kind == "const" and value not in entities:
                        raise ValueError(f"{term_path}: участник {value} не объявлен в entities.")

            elif operation == "not":
                if len(node) != 2:
                    raise ValueError(f"{path}: not ожидает одну вложенную формулу.")
                visit(node[1], bound, f"{path}[1]")

            elif operation in _CONNECTIVES:
                if len(node) != 3:
                    raise ValueError(f"{path}: {operation} ожидает две вложенные формулы.")
                visit(node[1], bound, f"{path}[1]")
                visit(node[2], bound, f"{path}[2]")

            elif operation in _QUANTIFIERS:
                if len(node) != 3:
                    raise ValueError(f"{path}: {operation} ожидает имя переменной и тело.")
                _check_name(node[1], f"{path}[1]: имя переменной")
                # Новый набор действует только в теле этого квантора.
                visit(node[2], bound | {node[1]}, f"{path}[2]")

            else:
                raise ValueError(f"{path}: неизвестная операция формулы {operation}.")
        finally:
            active.remove(id(node))

    visit(formula, frozenset(), "formula")


def format_formula(formula, entities):
    _check_entities(entities)
    _validate_tree(formula, entities)

    def scope(node):
        text = render(node)
        # Бинарные связки уже окружены скобками.
        return text if node[0] in _CONNECTIVES else f"({text})"

    def render(node):
        operation = node[0]
        if operation == "pred":
            arguments = [
                name if kind == "var" else entities[name]
                for kind, name in node[2:]
            ]
            return f"{node[1]}({', '.join(arguments)})"
        if operation == "not":
            return f"¬{scope(node[1])}"
        if operation in _CONNECTIVES:
            return f"({render(node[1])} {_CONNECTIVES[operation]} {render(node[2])})"
        return f"{_QUANTIFIERS[operation]}{node[1]} {scope(node[2])}"

    return render(formula)


TRANSLATION_ARITIES = (1, 2)


def check_translation_language(formula):
    """Допустимое подмножество для корпуса и модели после проверки структуры."""
    pending = [formula]
    while pending:
        node = pending.pop()
        if node[0] in COUNTS:
            raise ValueError(f"В переводчике исключён подсчёт объектов ({node[0]})")
        if node[0] == "pred":
            if len(node) - 2 not in TRANSLATION_ARITIES:
                raise ValueError("Для переводчика допустимы только один или два аргумента")
        else:
            pending.extend(child for child in node[1:] if isinstance(child, list))


def valid_predicate(name, arity):
    """Формат корпуса. Одна лемма, возможен дефис внутри слова."""
    return arity in TRANSLATION_ARITIES and bool(re.fullmatch(
        rf"[A-ZА-ЯЁ][a-zа-яё0-9]*(?:-[a-zа-яё0-9]+)*_{arity}", name))


def signature(formula, entities):
    """Арности выводятся только для одного дерева. Словоформ здесь нет."""
    _check_entities(entities)
    _validate_tree(formula, entities)
    predicates = {}
    pending = [formula]
    while pending:
        node = pending.pop()
        if node[0] == "pred":
            name, arity = node[1], len(node) - 2
            if predicates.setdefault(name, {"arity": arity})["arity"] != arity:
                raise ValueError(f"Разное число аргументов у {name}")
        else:
            pending.extend(child for child in node[1:] if isinstance(child, list))
    return {"predicates": predicates}
