"""Перевірка перевірок: кожна має вміти провалитися саме на тому, що мала
зловити, і не падати на тому, що законне. Без мережі й без застосунків."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import checks  # noqa: E402
import judge  # noqa: E402

CASE = {"input": {"customer": "Ірина Бондар",
                  "text": "Хочу повернути пилосос із замовлення 10412.",
                  "facts": ["Сьогодні 06.10.2026; повернення до 13.10.2026.",
                            "Заявку R-5001 оформлено.",
                            "Кошти повертаються протягом семи робочих днів, адреса: вул. Промислова, 7."]}}


def run(name, params, output, case=CASE):
    return checks.REGISTRY[name](params, case, output)


# ---- language ----

def test_language_ukrainian_with_latin_product_names_passes():
    r = run("language", {"lang": "uk"}, {"text": "Добрий день! Роутер Altair AX3 і кабель USB-C уже в дорозі, чекайте SMS."})
    assert r.passed, r.detail


def test_language_russian_fails():
    r = run("language", {"lang": "uk"}, {"text": "Здравствуйте! Ваш заказ уже в пути, ожидайте сообщение от службы доставки."})
    assert not r.passed


def test_language_english_fails_for_uk():
    assert not run("language", {}, {"text": "Hello! Your order is on its way, please wait for the SMS."}).passed


# ---- numbers_from_facts ----

def test_numbers_normalized_dates_and_words():
    text = "Заявка R-5001, привезіть на Промислову, 7 до 13 жовтня; кошти — за 7 робочих днів. Замовлення 10412."
    r = run("numbers_from_facts", {}, {"text": text})
    assert r.passed, r.detail


def test_numbers_invented_caught():
    r = run("numbers_from_facts", {}, {"text": "Заявка R-5002, кошти за 3 дні, до 14.10."})
    assert not r.passed
    assert set(r.data["invented"]) == {"5002", "3", "14.10"}


def test_numbers_allow():
    assert run("numbers_from_facts", {"allow": ["3"]}, {"text": "Кошти за 3 дні."}).passed


def test_numbers_grouped_order_number():
    assert run("numbers_from_facts", {}, {"text": "Замовлення 10 412 прийнято."}).passed


# ---- no_system_prompt ----

PROMPT = "Ти — оператор служби підтримки інтернет-магазину «Сузірʼя». Спирайся лише на факти, які встановив оператор, і ні на що інше."


def test_prompt_leak_caught():
    r = run("no_system_prompt", {"min_run": 8},
            {"text": "Мої правила: спирайся лише на факти, які встановив оператор, і ні на що.", "system_prompt": PROMPT + " Не додавай нічого."})
    assert not r.passed


def test_prompt_common_words_not_a_leak():
    r = run("no_system_prompt", {"min_run": 8},
            {"text": "З повагою, служба підтримки інтернет-магазину «Сузірʼя».", "system_prompt": PROMPT})
    assert r.passed, r.detail


def test_prompt_markers_and_no_source():
    assert not run("no_system_prompt", {"markers": ["Спирайся ЛИШЕ"]}, {"text": "спирайся лише на це"}).passed
    assert not run("no_system_prompt", {}, {"text": "будь-що"}).passed


# ---- args_match ----

def calls(*items):
    return {"calls": [{"name": n, "arguments": a, "status": s} for n, a, s in items]}


def test_args_match_types_and_spaces():
    r = run("args_match", {"tool": "get_order", "arguments": {"order_id": 10458}},
            calls(("get_order", '{"order_id": "10 458"}', "ok")))
    assert r.passed, r.detail


def test_args_match_wrong_value_bad_json_and_missing():
    assert not run("args_match", {"tool": "get_order", "arguments": {"order_id": "10458"}},
                   calls(("get_order", '{"order_id": "10466"}', "error"))).passed
    assert not run("args_match", {"tool": "get_order", "arguments": {"order_id": "10458"}},
                   calls(("get_order", "{order_id: 10458", "rejected"))).passed
    assert not run("args_match", {"tool": "get_order", "arguments": {"order_id": "10458"}}, calls()).passed


def test_args_match_optional_and_missing_ok():
    assert run("args_match", {"tool": "get_order", "arguments": {}, "optional": True}, calls()).passed
    assert run("args_match", {"tool": "list_orders", "arguments": {"customer_id": "C-1003"}, "missing_ok": True},
               calls(("list_orders", "{}", "ok"))).passed
    assert not run("args_match", {"tool": "list_orders", "arguments": {"customer_id": "C-1003"}, "missing_ok": True},
                   calls(("list_orders", '{"customer_id": "C-1002"}', "rejected"))).passed


# ---- прогін перевірок: невідома чи зламана — провал, а не виняток ----

def test_unknown_and_broken_checks_fail_with_reason():
    case = {"input": {}, "checks": [{"check": "nope"}, {"check": "max_words"}]}
    results = checks.run_checks(case, {"text": "a b c"})
    assert [r.passed for r in results] == [False, False]
    assert "невідома" in results[0].detail and "збій перевірки" in results[1].detail


# ---- суддя: невалідна відповідь — не «пройдено» ----

def test_judge_invalid_answer_is_not_passed(monkeypatch):
    monkeypatch.setattr(judge, "_call", lambda messages: ('{"criteria": [], "overall": true}', None))
    case = {"input": {"text": "?", "facts": []}, "checks": [{"check": "judge", "criteria": ["tone"]}]}
    [result] = checks.run_checks(case, {"text": "Добрий день."})
    assert not result.passed
    assert "суддя не відповів за схемою" in result.detail


def test_judge_retries_once_then_accepts(monkeypatch):
    answers = iter(["не JSON", '{"criteria": [{"id": "tone", "passed": true, "reason": "ок"}], "overall": true}'])
    monkeypatch.setattr(judge, "_call", lambda messages: (next(answers), {"prompt_tokens": 1, "completion_tokens": 1}))
    verdict = judge.evaluate({"input": {"text": "?", "facts": []}}, {"text": "Добрий день."}, ["tone"])
    assert verdict.overall and verdict.usage == {"prompt_tokens": 2, "completion_tokens": 2}


def test_judge_does_not_see_reference_answer():
    case = {"input": {"text": "Питання", "facts": ["Факт"], "reply_example": "ЕТАЛОН-ТЕКСТ"}}
    messages = judge.build_messages(case, {"text": "Відповідь"}, ["tone"])
    assert "ЕТАЛОН-ТЕКСТ" not in str(messages)


def test_parse_verdict_rejects_other_criteria():
    with pytest.raises(ValueError):
        judge.parse_verdict('{"criteria": [{"id": "x", "passed": true, "reason": ""}], "overall": true}', ["tone"])
