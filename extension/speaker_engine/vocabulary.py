"""User terms and literal, single-pass substitutions for all ASR engines."""

import re
from functools import lru_cache

PROMPT_ENGINES = {"whisper", "qwen3-asr"}


@lru_cache(maxsize=8)
def parse(text):
    terms = []
    rules = {}
    if len(text) > 32000:
        raise ValueError("Dictionary exceeds 32000 characters")
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        source, sep, target = line.partition("=>")
        source, target = source.strip(), target.strip()
        if not source or (sep and (not target or "=>" in target)):
            raise ValueError(f"{number}: {line}")
        if sep:
            if source.lower() in rules:
                raise ValueError(f"{number}: {source}")
            rules[source.lower()] = target
        terms.append(target or source)
    alternatives = "|".join(re.escape(s) for s in sorted(rules, key=len, reverse=True))
    pattern = re.compile(r"(?<!\w)(?:" + alternatives + r")(?!\w)", re.I) if rules else None
    return tuple(dict.fromkeys(terms)), pattern, rules


def prompt(settings):
    if settings.engine not in PROMPT_ENGINES:
        return None
    terms, _, _ = parse(settings.dictionary)
    return " ".join(filter(None, [settings.initial_prompt, ", ".join(terms)])) or None


def apply(rows, text):
    _, pattern, rules = parse(text)
    if pattern:
        for row in rows:
            replaced = pattern.sub(lambda m: rules.get(m[0].lower(), m[0]), row.text)
            if replaced != row.text:
                row.text = replaced
                row.words = None
