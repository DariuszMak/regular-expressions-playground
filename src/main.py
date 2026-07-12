from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Union

try:
    import regex as _regex

    HAS_REGEX = True
except ImportError:
    HAS_REGEX = False

MatchType = Union[re.Match[str], "_regex.Match[str]"]

logger = logging.getLogger(__name__)


def load_dev_env(env_path: str = "dev.env") -> dict[str, str]:

    loaded: dict[str, str] = {}
    path = Path(env_path)
    if not path.exists():
        logger.warning("Env file not found: %s", env_path)
        return loaded
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if os.getenv(key) is None:
                os.environ[key] = value
                logger.debug("Loaded env var: %s=%s", key, value)
            else:
                logger.debug("Skipped env var (already set): %s=%s", key, value)
            loaded[key] = value
    logger.info("Loaded %d var(s) from %s", len(loaded), env_path)
    return loaded


def find_numbers_before_kg(text: str) -> list[str]:
    return re.findall(r"\d+(?=kg)", text)


def find_numbers_not_before_kg(text: str) -> list[str]:
    return re.findall(r"\d+(?!\d)(?!kg)", text)


def find_numbers_after_dollar(text: str) -> list[str]:
    return re.findall(r"(?<=\$)\d+", text)


def find_numbers_not_after_dollar(text: str) -> list[str]:
    return re.findall(r"(?<!\$)\b\d+", text)


def find_duplicated_words(text: str) -> list[str]:
    return re.findall(r"(\w+)\s+\1", text)


def find_duplicated_words_named(text: str) -> list[str]:
    return re.findall(r"(?P<word>\w+)\s+(?P=word)", text)


def find_matching_html_tags(text: str) -> list[tuple[str, str]]:
    return re.findall(r"<(\w+)>(.*?)</\1>", text)


def match_with_atomic_group(text: str) -> MatchType | None:
    if not HAS_REGEX:
        raise RuntimeError("The 'regex' library is required for atomic groups.")
    return _regex.search(r"(?>a+)+b", text)


def match_without_atomic_group(text: str) -> re.Match[str] | None:
    return re.search(r"(a+)+b", text)


def match_possessive(text: str) -> MatchType | None:
    if not HAS_REGEX:
        raise RuntimeError("The 'regex' library is required for possessive quantifiers.")
    return _regex.search(r"\d++\w", text)


def demonstrate_possessive_vs_greedy(text: str) -> dict[str, bool]:
    if not HAS_REGEX:
        raise RuntimeError("The 'regex' library is required for possessive quantifiers.")
    greedy_match = re.search(r"\d+[A-Za-z]", text)
    possessive_match = _regex.search(r"\d++[A-Za-z]", text)
    return {
        "greedy": greedy_match is not None,
        "possessive": possessive_match is not None,
    }


def find_after_variable_digits(text: str) -> list[str]:
    if not HAS_REGEX:
        raise RuntimeError("The 'regex' library is required for variable-length lookbehind.")
    return _regex.findall(r"(?<=\d+)[a-zA-Z]+", text)


def fuzzy_find(pattern: str, text: str, max_errors: int = 1) -> MatchType | None:
    if not HAS_REGEX:
        raise RuntimeError("The 'regex' library is required for fuzzy matching.")
    fuzzy_pattern = f"({pattern}){{e<={max_errors}}}"
    return _regex.search(fuzzy_pattern, text)


def fuzzy_find_all(pattern: str, text: str, max_errors: int = 1) -> list[str]:
    if not HAS_REGEX:
        raise RuntimeError("The 'regex' library is required for fuzzy matching.")
    fuzzy_pattern = f"({pattern}){{e<={max_errors}}}"
    return _regex.findall(fuzzy_pattern, text)


def remove_duplicate_words(text: str) -> str:
    return re.sub(r"(\w+)(\s+\1)+", r"\1", text)


def extract_prices(text: str) -> list[str]:
    return re.findall(r"(?<=\$)\d+(?:\.\d{2})?", text)


def validate_repeated_password(password: str, confirmation: str) -> bool:
    pattern = re.compile(r"^(.+)$")
    m = pattern.match(password)
    if not m:
        return False
    return bool(re.fullmatch(re.escape(m.group(1)), confirmation))


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    load_dev_env()
