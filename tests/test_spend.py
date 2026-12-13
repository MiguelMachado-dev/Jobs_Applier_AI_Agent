"""The local cost estimate shown for each application."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from aihawk.llm import Spend, application_cost, chat, money
from aihawk.store import Store


def usage(prompt: int, completion: int, cached: int = 0) -> SimpleNamespace:
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, prompt_tokens_details=SimpleNamespace(cached_tokens=cached))


def test_cached_and_uncached_input_and_output_are_priced_separately() -> None:
    spend = Spend()
    spend.note("gpt-6.2-sol", usage(1_000_000, 10_000, cached=100_000))
    assert round(spend.total, 6) == 1.91


def test_a_model_without_prices_and_a_missing_usage_do_not_add_to_the_estimate() -> None:
    spend = Spend()
    spend.note("unknown", usage(10, 10))
    spend.note("gpt-6.2-sol", None)
    assert spend.total == 0.0


def test_each_application_only_pays_for_its_own_calls() -> None:
    async def create(**kwargs: object) -> SimpleNamespace:
        await asyncio.sleep(0)
        return SimpleNamespace(usage=usage(100, 10))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    async def form(count: int) -> float:
        with application_cost() as spend:
            for _ in range(count):
                await chat(client, model="gpt-6.2-sol")  # type: ignore[arg-type]
        return round(spend.total, 6)

    async def run() -> None:
        assert await asyncio.gather(form(1), form(2)) == [0.0003, 0.0006]

    asyncio.run(run())


def test_money_says_a_cost_as_a_person_would() -> None:
    assert money(0.0001) == "under a cent"
    assert money(0.0431) == "4 cents"
    assert money(1.2) == "1.20 $"


def test_a_store_from_before_costs_were_kept_gets_the_column_and_an_application_keeps_its_cost(tmp_path: Path) -> None:
    path = tmp_path / "jobs.db"
    old = sqlite3.connect(path)
    old.execute(
        "CREATE TABLE jobs (id TEXT PRIMARY KEY, company TEXT NOT NULL, title TEXT NOT NULL, location TEXT NOT NULL, url TEXT NOT NULL,"
        " apply_url TEXT NOT NULL, description TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'new', score REAL, report TEXT, ref TEXT,"
        " lexical REAL NOT NULL DEFAULT 0, evidence REAL, note TEXT, sent_at TEXT, final_url TEXT, verdict TEXT, verdict_evidence TEXT,"
        " page_text TEXT, screenshot TEXT, first_seen TEXT NOT NULL, updated TEXT NOT NULL)"
    )
    old.execute(
        "INSERT INTO jobs (id, company, title, location, url, apply_url, description, status, first_seen, updated)"
        " VALUES ('a', 'Co', 'Eng', 'Rome', 'a', 'u', 'd', 'submitted', 't', 't')"
    )
    old.commit()
    old.close()
    store = Store(path)
    assert store.sent()[0].cost is None
    store.set_cost("a", 0.0312)
    assert store.sent()[0].cost == 0.0312
    store.close()


def test_an_account_is_kept_per_host_and_read_back(tmp_path: Path) -> None:
    # What the applications made, so the next form on that site signs in instead of registering again.
    store = Store(tmp_path / "jobs.db")
    assert store.account("nvidia.wd5.myworkdayjobs.com") is None
    store.set_account("NVIDIA.wd5.MyWorkdayJobs.com", "ada@example.com")
    known = store.account("nvidia.wd5.myworkdayjobs.com")
    assert known is not None and known[0] == "ada@example.com" and known[1].startswith("20")
    store.set_account("nvidia.wd5.myworkdayjobs.com", "other@example.com")
    changed = store.account("nvidia.wd5.myworkdayjobs.com")
    assert changed is not None and changed[0] == "other@example.com"
    store.close()
