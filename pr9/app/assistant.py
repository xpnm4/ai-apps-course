"""Цикл помічника: модель -> виклики -> результати -> модель ... -> відповідь.

Що вирішив:
* звертань не більше TOOL_MAX_ROUNDS; останнє - з tool_choice="none",
  тобто модель мусить відповісти з тим, що вже отримала. Якщо й тоді
  тексту немає - клієнт бачить контрольоване повідомлення, stopped=limit;
* кілька викликів в одній відповіді виконую по черзі (сервіс один, а
  порядок у журналі тоді збігається з виконанням). Читання - усі, а
  змін (create_return) - не більше однієї за відповідь моделі: решта
  відхиляється, щоб модель не оформила кілька заявок наосліп;
* на кожен виклик в історії обовʼязково є результат з його tool_call_id,
  навіть на відхилений - інакше наступний запит не приймуть;
* час моделі й інструментів рахую окремо, токени сумую.
"""

import json
import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

from . import llm, tools

load_dotenv()

MAX_ROUNDS = int(os.getenv("TOOL_MAX_ROUNDS", "4"))

LIMIT_TEXT = ("Не вдалося підготувати відповідь за відведену кількість кроків. "
              "Спробуйте поставити питання простіше або зверніться до оператора.")
EMPTY_TEXT = "Не вдалося сформувати відповідь. Спробуйте ще раз або зверніться до оператора."


@dataclass
class ToolTrace:
    """Один виклик: round - на якому звертанні; name і arguments - як
    повернула модель; status/reason - що зробив код; result - що пішло моделі."""

    round: int
    name: str
    arguments: str
    status: str
    reason: str | None = None
    result: dict | list | str | None = None
    elapsed: float | None = None


@dataclass
class Answer:
    text: str
    calls: list[ToolTrace] = field(default_factory=list)
    rounds: int = 0
    stopped: str = "answer"
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def answer(question: str, customer_id: str, max_rounds: int | None = None) -> Answer:
    max_rounds = max_rounds or MAX_ROUNDS
    ctx = tools.Context(customer_id=customer_id)
    specs = tools.specs()
    messages = llm.build_messages(question)
    traces: list[ToolTrace] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    t_model = t_tools = 0.0
    model = None

    for rnd in range(1, max_rounds + 1):
        last = rnd == max_rounds
        res = llm.chat(messages, specs, tool_choice="none" if last else "auto")
        t_model += res["elapsed"]
        usage["prompt_tokens"] += res["usage"]["prompt_tokens"]
        usage["completion_tokens"] += res["usage"]["completion_tokens"]
        model = res["model"]

        def done(text, stopped):
            return Answer(text=text, calls=traces, rounds=rnd, stopped=stopped, model=model,
                          elapsed={"model": round(t_model, 2), "tools": round(t_tools, 3)}, usage=usage)

        if not res["tool_calls"]:
            text = res["text"].strip()
            if not text:
                return done(EMPTY_TEXT, "empty")
            # відповідь на останньому, примусовому звертанні після викликів - це межа
            had_calls = any(t.round == rnd - 1 for t in traces)
            return done(text, "limit" if last and had_calls else "answer")

        if last:  # модель проігнорувала tool_choice=none
            return done(LIMIT_TEXT, "limit")

        messages.append(res["message"])
        mutating_done = False
        for c in res["tool_calls"]:
            start = time.perf_counter()
            if c["name"] in tools.MUTATING and mutating_done:
                result = tools.ToolResult("rejected", {"error": "one_change_at_a_time",
                                                       "message": "за один крок виконується лише одна зміна"},
                                          reason="друга зміна в одній відповіді")
            else:
                result = tools.call(c["name"], c["arguments"], ctx)
                if c["name"] in tools.MUTATING:
                    mutating_done = True
            spent = time.perf_counter() - start
            t_tools += spent
            traces.append(ToolTrace(round=rnd, name=c["name"], arguments=c["arguments"], status=result.status,
                                    reason=result.reason, result=result.content, elapsed=round(spent, 3)))
            messages.append({"role": "tool", "tool_call_id": c["id"],
                             "content": json.dumps(result.content, ensure_ascii=False)})

    raise AssertionError("недосяжно: останнє звертання завжди повертає")
