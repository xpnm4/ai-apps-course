"""Перевірка tools.call без моделі: шари перевірки, власник, збої сервісу.

Запуск з папки pr8:  python -m pytest tests -q
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import tools  # noqa: E402
from shop import service  # noqa: E402


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setenv("SHOP_FAILURE_RATE", "0")
    monkeypatch.setenv("SHOP_DELAY_MS", "0")
    service.reset()


def ctx(cid="C-1001"):
    return tools.Context(customer_id=cid)


def test_own_order_ok_and_no_private_fields():
    r = tools.call("get_order", '{"order_id": "10458"}', ctx())
    assert r.status == "ok"
    assert r.content["status"] == "Передано в доставку"
    text = json.dumps(r.content, ensure_ascii=False)
    for private in ("internal_note", "payment", "card_last4", "customer_id"):
        assert private not in text


def test_foreign_order_looks_like_missing():
    foreign = tools.call("get_order", '{"order_id": "10466"}', ctx("C-1001"))
    missing = tools.call("get_order", '{"order_id": "99999"}', ctx("C-1001"))
    assert foreign.status == missing.status == "error"
    assert foreign.content["error"] == missing.content["error"] == "not_found"
    assert "Львів" not in json.dumps(foreign.content, ensure_ascii=False)


@pytest.mark.parametrize("raw", ['"№ 10 458"', '"#10458"', '"10 458"', "10458"])
def test_order_number_normalized(raw):
    r = tools.call("get_order", '{"order_id": %s}' % raw, ctx())
    assert r.status == "ok" and r.arguments["order_id"] == "10458"


def test_customer_id_in_arguments_rejected():
    r = tools.call("list_orders", '{"customer_id": "C-1002"}', ctx("C-1003"))
    assert r.status == "rejected" and "customer_id" in r.content["message"]


def test_list_orders_uses_session_customer():
    r = tools.call("list_orders", "{}", ctx("C-1003"))
    assert {o["order_id"] for o in r.content["orders"]} == {"10470", "10412"}


def test_unknown_tool_and_bad_json():
    assert tools.call("issue_refund", '{"order_id": "10458", "amount": "100"}', ctx()).content["error"] == "unknown_tool"
    assert tools.call("get_order", "{order_id: 10458", ctx()).content["error"] == "bad_json"


def test_schema_enum_and_limits():
    r = tools.call("delivery_quote", '{"city": "Київ", "method": "drone", "items": [{"sku": "ALT-AX3", "quantity": 1}]}', ctx())
    assert r.status == "rejected"
    r = tools.call("delivery_quote", '{"city": "Київ", "method": "courier", "items": [{"sku": "ALT-AX3", "quantity": 500}]}', ctx())
    assert r.status == "rejected"


def test_service_refusal_is_result():
    r = tools.call("delivery_quote", '{"city": "Варшава", "method": "branch", "items": [{"sku": "PB-20", "quantity": 1}]}', ctx())
    assert r.status == "error" and r.content["error"] == "invalid_request"


def test_return_duplicate_and_foreign():
    c = ctx("C-1003")
    args = '{"order_id": "10412", "sku": "SIR-R10", "reason": "not_suitable", "quantity": 1}'
    first = tools.call("create_return", args, c)
    assert first.status == "ok"
    second = tools.call("create_return", args, c)
    assert second.status == "rejected" and second.content["error"] == "duplicate"
    assert len(service.list_returns("10412")) == 1
    foreign = tools.call("create_return", args, ctx("C-1001"))
    assert foreign.status == "error" and foreign.content["error"] == "not_found"


def test_unavailable_differs_from_not_found(monkeypatch):
    monkeypatch.setenv("SHOP_FAILURE_RATE", "1")
    r = tools.call("get_stock", '{"sku": "ALT-AX3"}', ctx())
    assert r.status == "error" and r.content["error"] == "unavailable"
    r = tools.call("create_return", '{"order_id": "10421", "sku": "ORN-X2", "reason": "not_suitable", "quantity": 1}', ctx())
    assert r.content["error"] in ("unavailable", "not_found")
