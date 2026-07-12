from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import pytest

from src.main import (
    HAS_REGEX,
    demonstrate_possessive_vs_greedy,
    extract_prices,
    find_after_variable_digits,
    find_duplicated_words,
    find_duplicated_words_named,
    find_matching_html_tags,
    find_numbers_after_dollar,
    find_numbers_before_kg,
    find_numbers_not_after_dollar,
    find_numbers_not_before_kg,
    fuzzy_find,
    fuzzy_find_all,
    load_dev_env,
    match_possessive,
    match_with_atomic_group,
    match_without_atomic_group,
    remove_duplicate_words,
    validate_repeated_password,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture()
def tmp_env_file(tmp_path: Path) -> Path:
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "EXAMPLE_VARIABLE_NAME=Hi it is me!\n# This is a comment\nANOTHER_VAR=hello\n\n  SPACED_VAR=spaced  \n",
        encoding="utf-8",
    )
    return env_file


def test_loads_variables(tmp_env_file: Path) -> None:
    for key in ("EXAMPLE_VARIABLE_NAME", "ANOTHER_VAR", "SPACED_VAR"):
        os.environ.pop(key, None)

    loaded = load_dev_env(str(tmp_env_file))

    assert loaded["EXAMPLE_VARIABLE_NAME"] == "Hi it is me!"
    assert loaded["ANOTHER_VAR"] == "hello"
    assert loaded["SPACED_VAR"] == "spaced"
    assert os.getenv("EXAMPLE_VARIABLE_NAME") == "Hi it is me!"


def test_skips_comments_and_blank_lines(tmp_env_file: Path) -> None:
    loaded = load_dev_env(str(tmp_env_file))
    assert all(not k.startswith("#") for k in loaded)


def test_does_not_override_existing_env_var(tmp_env_file: Path) -> None:
    os.environ["ANOTHER_VAR"] = "original"
    load_dev_env(str(tmp_env_file))
    assert os.getenv("ANOTHER_VAR") == "original"
    os.environ.pop("ANOTHER_VAR", None)


def test_missing_file_returns_empty() -> None:
    loaded = load_dev_env(".nonexistent.env")
    assert loaded == {}


def test_dev_env_file_loads_example_variable() -> None:
    os.environ.pop("EXAMPLE_VARIABLE_NAME", None)
    load_dev_env(".dev.env")
    assert os.getenv("EXAMPLE_VARIABLE_NAME") == "Hi it is me!"


def test_logs_debug_for_loaded_var(tmp_env_file: Path, caplog: pytest.LogCaptureFixture) -> None:
    for key in ("EXAMPLE_VARIABLE_NAME", "ANOTHER_VAR", "SPACED_VAR"):
        os.environ.pop(key, None)

    with caplog.at_level(logging.DEBUG, logger="src.main"):
        load_dev_env(str(tmp_env_file))

    assert any("Loaded env var: EXAMPLE_VARIABLE_NAME=" in m for m in caplog.messages)
    assert any("Loaded env var: ANOTHER_VAR=" in m for m in caplog.messages)


def test_logs_debug_for_skipped_var(tmp_env_file: Path, caplog: pytest.LogCaptureFixture) -> None:
    os.environ["ANOTHER_VAR"] = "original"

    with caplog.at_level(logging.DEBUG, logger="src.main"):
        load_dev_env(str(tmp_env_file))

    assert any("Skipped env var (already set): ANOTHER_VAR=" in m for m in caplog.messages)
    os.environ.pop("ANOTHER_VAR", None)


def test_logs_info_summary(tmp_env_file: Path, caplog: pytest.LogCaptureFixture) -> None:
    for key in ("EXAMPLE_VARIABLE_NAME", "ANOTHER_VAR", "SPACED_VAR"):
        os.environ.pop(key, None)

    with caplog.at_level(logging.INFO, logger="src.main"):
        load_dev_env(str(tmp_env_file))

    assert any("Loaded 3 var(s) from" in m for m in caplog.messages)


def test_logs_warning_for_missing_file(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="src.main"):
        load_dev_env(".nonexistent.env")

    assert any("Env file not found: .nonexistent.env" in m for m in caplog.messages)


needs_regex = pytest.mark.skipif(not HAS_REGEX, reason="'regex' library not installed")


class TestPositiveLookahead:
    def test_matches_numbers_before_kg(self) -> None:
        assert find_numbers_before_kg("100kg 200lb 50kg") == ["100", "50"]

    def test_ignores_numbers_without_kg_suffix(self) -> None:
        assert find_numbers_before_kg("200lb 30g") == []

    def test_empty_string(self) -> None:
        assert find_numbers_before_kg("") == []

    def test_multiple_consecutive_kg_values(self) -> None:
        assert find_numbers_before_kg("1kg2kg") == ["1", "2"]


class TestNegativeLookahead:
    def test_returns_numbers_not_followed_by_kg(self) -> None:
        assert find_numbers_not_before_kg("100kg 200lb 50kg") == ["200"]

    def test_returns_all_when_no_kg(self) -> None:
        assert find_numbers_not_before_kg("10 20 30") == ["10", "20", "30"]

    def test_empty_string(self) -> None:
        assert find_numbers_not_before_kg("") == []


class TestPositiveLookbehind:
    def test_matches_numbers_after_dollar(self) -> None:
        assert find_numbers_after_dollar("$100 €200 $50") == ["100", "50"]

    def test_ignores_numbers_without_dollar(self) -> None:
        assert find_numbers_after_dollar("100 200") == []

    def test_empty_string(self) -> None:
        assert find_numbers_after_dollar("") == []

    def test_mixed_currencies(self) -> None:
        assert find_numbers_after_dollar("$9 £5 $3") == ["9", "3"]


class TestNegativeLookbehind:
    def test_returns_numbers_not_after_dollar(self) -> None:
        assert find_numbers_not_after_dollar("$100 200 $50") == ["200"]

    def test_all_numbers_when_no_dollar(self) -> None:
        result = find_numbers_not_after_dollar("10 20 30")
        assert result == ["10", "20", "30"]

    def test_empty_string(self) -> None:
        assert find_numbers_not_after_dollar("") == []


class TestNumberedBackreference:
    def test_finds_simple_duplicate(self) -> None:
        assert find_duplicated_words("hello hello") == ["hello"]

    def test_finds_multiple_duplicates(self) -> None:
        result = find_duplicated_words("hello hello world world foo bar")
        assert result == ["hello", "world"]

    def test_no_duplicates(self) -> None:
        assert find_duplicated_words("one two three") == []

    def test_case_sensitive(self) -> None:

        assert find_duplicated_words("Hello hello") == []

    def test_empty_string(self) -> None:
        assert find_duplicated_words("") == []


class TestNamedGroupBackreference:
    def test_finds_duplicate(self) -> None:
        assert find_duplicated_words_named("the the quick") == ["the"]

    def test_finds_multiple_duplicates(self) -> None:
        assert find_duplicated_words_named("the the quick brown fox fox") == ["the", "fox"]

    def test_no_duplicates(self) -> None:
        assert find_duplicated_words_named("one two three") == []

    def test_empty_string(self) -> None:
        assert find_duplicated_words_named("") == []


class TestHtmlTagBackreference:
    def test_finds_matching_pair(self) -> None:
        assert find_matching_html_tags("<b>bold</b>") == [("b", "bold")]

    def test_finds_multiple_pairs(self) -> None:
        result = find_matching_html_tags("<b>bold</b> <i>italic</i>")
        assert result == [("b", "bold"), ("i", "italic")]

    def test_ignores_unclosed_tag(self) -> None:
        result = find_matching_html_tags("<b>unclosed")
        assert result == []

    def test_ignores_mismatched_tags(self) -> None:
        result = find_matching_html_tags("<b>content</i>")
        assert result == []

    def test_empty_string(self) -> None:
        assert find_matching_html_tags("") == []


@needs_regex
class TestAtomicGroups:
    def test_matches_when_b_present(self) -> None:
        assert match_with_atomic_group("aaab") is not None

    def test_no_match_without_b(self) -> None:
        assert match_with_atomic_group("aaac") is None

    def test_single_a_then_b(self) -> None:
        assert match_with_atomic_group("ab") is not None

    def test_comparison_with_non_atomic(self) -> None:
        assert match_with_atomic_group("aaab") is not None
        assert match_without_atomic_group("aaab") is not None

        assert match_with_atomic_group("aaac") is None
        assert match_without_atomic_group("aaac") is None


@needs_regex
class TestPossessiveQuantifiers:
    def test_matches_digits_then_word_char(self) -> None:
        assert match_possessive("123a") is not None

    def test_no_match_pure_digits(self) -> None:
        assert match_possessive("123") is None

    def test_no_match_empty_string(self) -> None:
        assert match_possessive("") is None

    def test_greedy_vs_possessive_same_result_for_valid_input(self) -> None:
        result = demonstrate_possessive_vs_greedy("123a")
        assert result["greedy"] is True
        assert result["possessive"] is True

    def test_greedy_vs_possessive_both_fail_on_pure_digits(self) -> None:
        result = demonstrate_possessive_vs_greedy("123")
        assert result["greedy"] is False
        assert result["possessive"] is False


@needs_regex
class TestVariableLengthLookbehind:
    def test_finds_word_chars_after_digits(self) -> None:
        assert find_after_variable_digits("123abc 4xyz") == ["abc", "xyz"]

    def test_ignores_non_digit_prefix(self) -> None:
        assert find_after_variable_digits("abc") == []

    def test_empty_string(self) -> None:
        assert find_after_variable_digits("") == []

    def test_single_digit_prefix(self) -> None:
        assert find_after_variable_digits("1a") == ["a"]

    def test_mixed_content(self) -> None:
        result = find_after_variable_digits("56! 123abc €99price")

        assert "abc" in result


@needs_regex
class TestFuzzyFind:
    def test_finds_exact_match(self) -> None:
        assert fuzzy_find("hello", "hello world") is not None

    def test_finds_one_substitution(self) -> None:
        assert fuzzy_find("hello", "hallo world") is not None

    def test_no_match_above_threshold(self) -> None:
        assert fuzzy_find("hello", "hxllo world", max_errors=0) is None

    def test_finds_with_higher_threshold(self) -> None:
        assert fuzzy_find("hello", "hxllo world", max_errors=1) is not None

    def test_empty_text(self) -> None:
        assert fuzzy_find("hello", "") is None


@needs_regex
class TestFuzzyFindAll:
    def test_finds_all_variants(self) -> None:
        results = fuzzy_find_all("world", "world wörld wrld")
        assert "world" in results
        assert "wörld" in results
        assert "wrld" in results

    def test_transposition_requires_two_errors(self) -> None:
        assert "wrold" not in fuzzy_find_all("world", "wrold")
        assert "wrold" in fuzzy_find_all("world", "wrold", max_errors=2)

    def test_empty_text(self) -> None:
        assert fuzzy_find_all("hello", "") == []


class TestRemoveDuplicateWords:
    def test_removes_single_duplicate(self) -> None:
        assert remove_duplicate_words("the the quick") == "the quick"

    def test_removes_multiple_duplicates(self) -> None:
        result = remove_duplicate_words("the the quick brown fox fox jumps")
        assert result == "the quick brown fox jumps"

    def test_no_duplicates_unchanged(self) -> None:
        text = "one two three"
        assert remove_duplicate_words(text) == text

    def test_triple_duplicate_collapsed(self) -> None:
        assert remove_duplicate_words("ha ha ha") == "ha"

    def test_empty_string(self) -> None:
        assert remove_duplicate_words("") == ""


class TestExtractPrices:
    def test_extracts_dollar_amounts(self) -> None:
        assert extract_prices("Pay $10 or $200") == ["10", "200"]

    def test_ignores_non_dollar_currencies(self) -> None:
        assert extract_prices("€50 £30") == []

    def test_mixed_currencies(self) -> None:
        assert extract_prices("$9 €5 $3") == ["9", "3"]

    def test_empty_string(self) -> None:
        assert extract_prices("") == []


class TestValidateRepeatedPassword:
    def test_matching_passwords(self) -> None:
        assert validate_repeated_password("s3cr3t", "s3cr3t") is True

    def test_mismatching_passwords(self) -> None:
        assert validate_repeated_password("s3cr3t", "wrong") is False

    def test_empty_passwords_match(self) -> None:
        assert validate_repeated_password("", "") is False

    def test_case_sensitive(self) -> None:
        assert validate_repeated_password("Secret", "secret") is False
