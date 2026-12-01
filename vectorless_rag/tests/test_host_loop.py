"""Document threads on one host loop: what the parsers share keeps working when documents are indexed in parallel."""
import asyncio
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from pathlib import Path

import pytest
import uvloop

from vectorless_rag.host_loop import host_loop, run_coroutine
from vectorless_rag.parser.offices import convert as office_to_pdf

DOCUMENT: ContextVar[str] = ContextVar("document")


def on_threads(jobs: list, runner=asyncio.run):
    """Run each ``job`` on its own thread inside ``host_loop``, the way ``EvidenceIndex.ingest`` does."""

    async def main():
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(len(jobs)) as pool, host_loop(loop):
            return await asyncio.gather(*(loop.run_in_executor(pool, copy_context().run, job) for job in jobs))

    return runner(main())


@pytest.mark.parametrize("runner", [asyncio.run, uvloop.run], ids=["asyncio", "uvloop"])
def test_office_conversions_over_the_limit_queue_instead_of_failing(monkeypatch, tmp_path, runner):
    async def unoconvert(_binary, _src, output, _timeout):
        await asyncio.sleep(0.05)
        Path(output).write_bytes(b"%PDF")

    monkeypatch.setattr(office_to_pdf, "_run_unoconvert", unoconvert)
    monkeypatch.setattr(office_to_pdf.shutil, "which", lambda _: "unoconvert")
    monkeypatch.setattr(office_to_pdf, "_CONVERT_SEMAPHORE", asyncio.Semaphore(1))
    docs = [tmp_path / f"{i}.docx" for i in range(4)]

    def convert(doc: Path):
        return lambda: run_coroutine(office_to_pdf.convert_office_to_pdf(str(doc)))

    outputs = on_threads([convert(doc) for doc in docs], runner)
    assert [Path(out).name for out in outputs] == [f"{i}.pdf" for i in range(4)]
    for out in outputs:
        shutil.rmtree(Path(out).parent)


@pytest.mark.parametrize("runner", [asyncio.run, uvloop.run], ids=["asyncio", "uvloop"])
def test_coroutine_runs_on_the_host_loop_with_the_threads_context(runner):
    async def seen():
        return asyncio.get_running_loop(), DOCUMENT.get()

    def job(name: str):
        def run():
            DOCUMENT.set(name)
            return run_coroutine(seen())
        return run

    results = on_threads([job("a"), job("b")], runner)
    assert results[0][0] is results[1][0]
    assert [document for _, document in results] == ["a", "b"]


def test_exception_reaches_the_caller_with_its_type():
    class Refused(Exception):
        pass

    async def fail():
        raise Refused("x")

    with pytest.raises(Refused):
        on_threads([lambda: run_coroutine(fail())])


def test_without_a_host_loop_each_coroutine_gets_its_own():
    async def value():
        return 7

    assert run_coroutine(value()) == 7
