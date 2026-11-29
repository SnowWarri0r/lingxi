"""A page already written up is not news again, however it is reworded."""

from datetime import date, datetime

import pytest

from lingxi.facts.models import Fact, FactType, Source
from lingxi.world.models import DailyBriefing, NewsItem
from lingxi.world.scheduler import WorldScheduler


class _Store:
    def __init__(self, facts):
        self.facts = facts

    async def query(self, **kw):
        return self.facts


class _Retriever:
    def __init__(self, facts):
        self._store = _Store(facts)


class _Writer:
    def __init__(self):
        self.written = []

    async def write(self, **kw):
        self.written.append(kw)


def _old(content, url):
    return Fact(subject="world", content=content, type=FactType.EVENT, source=Source.WORLD_FETCH,
                ts=datetime(2026, 3, 5), tags=["圈内", f"url:{url}"])


def _sched(held):
    w = _Writer()
    s = WorldScheduler(llm=None, persona=None, world_writer=w)
    s._fact_retriever = _Retriever(held)
    return s, w


@pytest.mark.asyncio
async def test_a_page_scanned_days_ago_is_dropped_when_retold():
    s, w = _sched([_old("漫展那边追加了一天 三月底", "example.com/news/123")])
    await s._write(DailyBriefing(date=date(2026, 3, 9), items=[
        NewsItem(headline="漫展追加日", voice="突然说漫展要加一天 这不就是在等我吗",
                 url="https://example.com/news/123/"),
        NewsItem(headline="新单曲", voice="小林她们的新单曲今天发了", url="https://example.com/news/456"),
    ]))
    assert [x["content"] for x in w.written] == ["小林她们的新单曲今天发了"]


@pytest.mark.asyncio
async def test_the_page_is_kept_with_the_fact():
    s, w = _sched([])
    await s._write(DailyBriefing(date=date(2026, 3, 9), items=[
        NewsItem(headline="新单曲", voice="小林她们的新单曲今天发了",
                 category="圈内", url="HTTPS://Example.com/news/456#top"),
    ]))
    assert w.written[0]["tags"] == ["圈内", "url:example.com/news/456"]


@pytest.mark.asyncio
async def test_one_page_twice_in_a_scan_is_written_once():
    s, w = _sched([])
    await s._write(DailyBriefing(date=date(2026, 3, 9), items=[
        NewsItem(headline="a", voice="漫展要加一天", url="example.com/n/1"),
        NewsItem(headline="b", voice="漫展追加日的票明天开卖", url="https://example.com/n/1"),
    ]))
    assert len(w.written) == 1


@pytest.mark.asyncio
async def test_items_without_a_page_are_not_held_back():
    s, w = _sched([_old("x", "example.com/n/1")])
    await s._write(DailyBriefing(date=date(2026, 3, 9), items=[
        NewsItem(headline="天气", voice="今天总算放晴了"),
        NewsItem(headline="天气2", voice="风还挺大"),
    ]))
    assert len(w.written) == 2


# ── Whose show it was ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_her_sentence_keeps_the_headline_that_says_whose_it_is():
    s, w = _sched([])
    await s._write(DailyBriefing(date=date(2026, 3, 9), items=[
        NewsItem(headline="春季漫展 追加公演决定", voice="突然官宣追加场 这不就是在等我吗"),
    ]))
    assert w.written[0]["content"] == "突然官宣追加场 这不就是在等我吗（春季漫展 追加公演决定）"


@pytest.mark.asyncio
async def test_a_headline_already_in_her_sentence_is_not_repeated():
    s, w = _sched([])
    await s._write(DailyBriefing(date=date(2026, 3, 9), items=[
        NewsItem(headline="春季漫展", voice="春季漫展要加一天了"),
    ]))
    assert w.written[0]["content"] == "春季漫展要加一天了"


@pytest.mark.asyncio
async def test_a_headline_she_could_not_say_stays_behind():
    from lingxi.persona.models import Identity, PersonaConfig
    persona = PersonaConfig(
        name="阿澪", id="amio",
        identity=Identity(full_name="阿澪", background="阿澪在杭州长大，平时说普通话。"),
        world_interests=["漫展"])
    w = _Writer()
    s = WorldScheduler(llm=None, persona=persona, world_writer=w)
    s._fact_retriever = _Retriever([])
    await s._write(DailyBriefing(date=date(2026, 3, 9), items=[
        NewsItem(headline="春の同人イベント追加公演が決定しました", voice="漫展突然说要加一天"),
    ]))
    assert w.written[0]["content"] == "漫展突然说要加一天"
