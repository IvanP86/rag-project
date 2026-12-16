"""Проверка ответов и найденных фрагментов. Без модели: один ответ - всегда один балл."""
import re
import unicodedata

REFUSAL = (
    r"\bнет (?:\S+ ){0,4}(?:данных|сведени|информаци|ответ|результат|упоминани|указани)"
    r"|(?:данны[ехй]|сведени[йя]|информаци[ия]|результат\S*|упоминани[йя]|ответ\S*)(?: \S+){0,8} (?:нет|отсутству)"
    r"|отсутству\S+ (?:\S+ ){0,4}(?:данны|сведени|информаци|результат|упоминани)"
    r"|не (?:\S+ )?(?:указан|привод|привед|найден|нашл|наш[её]л|содерж|упомина|упомян|сообща|известн|опубликован)"
    r"|не (?:могу|удалось|удается) (?:\S+ ){0,3}(?:ответить|найти|определить|установить)"
    r"|не (?:был )?(?:построен|запущен)"
)


def variants(text):
    """Нормализованный текст: как есть и с числами в едином виде (20 000 -> 20000, 7,9 -> 7.9)."""
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    text = re.sub(r"[−–—‑‐]", "-", text)
    text = re.sub(r"[*`^{}$\\]", "", text)
    text = re.sub(r"\s+", " ", text)
    joined = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", text)
    return [text, re.sub(r"(?<=\d),(?=\d)", ".", text), re.sub(r"(?<=\d),(?=\d)", ".", joined)]


def has(text, pattern):
    return any(re.search(pattern, v) for v in variants(text))


def answer_ok(q, answer):
    if not answer.strip():
        return False
    if any(has(answer, p) for p in q.get("must_not", [])):
        return False
    if q.get("refuse"):
        return has(answer, REFUSAL)
    return all(has(answer, p) for p in q["must"])


def search_score(q, found, top=5):
    """Доля нужных фактов, попавших в первые `top` фрагментов. None, если искать нечего."""
    if not q.get("sources"):
        return None

    def hit(options):
        return any(
            chunk.get("file", "").replace("\\", "/").removeprefix("./").removeprefix("docs/") == option["file"]
            and all(has(chunk.get("text", ""), p) for p in option["text"])
            for chunk in found[:top]
            for option in options
        )

    return sum(hit(options) for options in q["sources"]) / len(q["sources"])
