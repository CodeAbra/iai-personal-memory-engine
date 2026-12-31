from __future__ import annotations

import inspect
import logging
import threading
import time

import pytest

from iai_mcp import retrieve


class TestSerialization:
    def test_four_threads_observe_max_concurrency_one(self) -> None:
        active = 0
        max_active = 0
        lock = threading.Lock()
        order: list[str] = []

        def worker(n: int) -> None:
            nonlocal active, max_active
            with retrieve.background_store_work(
                f"worker-{n}", max_wait_s=1.0, max_retries=5, backoff_base_s=0.02,
            ):
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                    order.append(f"start-{n}")
                time.sleep(0.05)
                with lock:
                    active -= 1
                    order.append(f"end-{n}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "a worker thread failed to complete"

        assert max_active == 1, (
            f"observed concurrency {max_active} > 1 -- the gate must bound "
            f"concurrent lock-holders to exactly 1"
        )
        assert len(order) == 8
        for i in range(0, 8, 2):
            start_n = order[i].split("-")[1]
            end_n = order[i + 1].split("-")[1]
            assert start_n == end_n, (
                f"interleaved execution detected: {order[i]} not immediately "
                f"followed by end-{start_n} (got {order[i + 1]})"
            )

    def test_no_task_starved_past_max_wait_budget(self) -> None:
        acquired_via_gate = [False] * 4
        lock = threading.Lock()

        def worker(n: int) -> None:
            with retrieve.background_store_work(
                f"fair-{n}", max_wait_s=0.3, max_retries=5, backoff_base_s=0.02,
            ):
                with lock:
                    acquired_via_gate[n] = True
                time.sleep(0.03)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        assert all(acquired_via_gate), (
            "every worker must acquire the gate within its retry budget under "
            "4-way contention -- a False here means a worker was starved past "
            "its bounded-wait budget"
        )


class TestCompletionUnderContention:
    def test_long_holder_plus_three_waiters_all_complete(self) -> None:
        completed: list[str] = []
        lock = threading.Lock()

        def long_holder() -> None:
            with retrieve.background_store_work(
                "long-holder", max_wait_s=1.0, max_retries=10, backoff_base_s=0.02,
            ):
                time.sleep(0.15)
            with lock:
                completed.append("long-holder")

        def waiter(n: int) -> None:
            with retrieve.background_store_work(
                f"waiter-{n}", max_wait_s=0.3, max_retries=10, backoff_base_s=0.02,
            ):
                time.sleep(0.01)
            with lock:
                completed.append(f"waiter-{n}")

        threads = [threading.Thread(target=long_holder)]
        threads += [threading.Thread(target=waiter, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "a contending thread never completed"

        assert set(completed) == {"long-holder", "waiter-0", "waiter-1", "waiter-2"}, (
            f"not all 4 tasks completed under contention: {completed!r}"
        )


class TestDeferral:
    def test_acquire_always_timing_out_yields_false(self, monkeypatch, caplog) -> None:
        monkeypatch.setattr(
            retrieve._BACKGROUND_STORE_WORK_GATE, "acquire", lambda timeout=None: False,
        )
        ran = []
        with caplog.at_level(logging.WARNING, logger="iai_mcp.retrieve"):
            with retrieve.background_store_work(
                "always-times-out", max_wait_s=0.01, max_retries=2, backoff_base_s=0.01,
            ) as gate_ok:
                if gate_ok:
                    ran.append(True)

        assert ran == [], (
            "a busy gate must yield False so the caller defers — running "
            "anyway is the stampede that summed resident sets past the "
            "watchdog kill"
        )
        assert any(
            "not acquired" in rec.message and "deferring" in rec.message
            for rec in caplog.records
        ), "a warning must be logged when the gate defers the caller"

    def test_acquire_raising_still_runs_body(self, monkeypatch, caplog) -> None:
        def _boom(timeout=None):
            raise RuntimeError("gate implementation bug")

        monkeypatch.setattr(retrieve._BACKGROUND_STORE_WORK_GATE, "acquire", _boom)
        ran = []
        with caplog.at_level(logging.WARNING, logger="iai_mcp.retrieve"):
            with retrieve.background_store_work(
                "acquire-raises", max_wait_s=0.01, max_retries=1, backoff_base_s=0.01,
            ) as gate_ok:
                if gate_ok:
                    ran.append(True)

        assert ran == [True], (
            "a broken gate (acquire raising) must never prevent the body from "
            "running — a gate bug must not silence the boot fleet"
        )
        assert any(
            "acquire raised" in rec.message for rec in caplog.records
        ), "a warning must be logged when acquire itself raises"

    def test_no_release_on_never_acquired(self, monkeypatch) -> None:
        release_calls = []
        monkeypatch.setattr(
            retrieve._BACKGROUND_STORE_WORK_GATE, "acquire", lambda timeout=None: False,
        )
        monkeypatch.setattr(
            retrieve._BACKGROUND_STORE_WORK_GATE, "release",
            lambda: release_calls.append(1),
        )
        with retrieve.background_store_work(
            "never-acquired", max_wait_s=0.01, max_retries=1, backoff_base_s=0.01,
        ):
            pass
        assert release_calls == [], (
            "release() must not be called when the gate was never acquired"
        )

    def test_real_semaphore_not_corrupted_after_deferral(self) -> None:
        outer_entered = threading.Event()
        release_outer = threading.Event()

        def hold_gate() -> None:
            with retrieve.background_store_work(
                "outer-holder", max_wait_s=1.0, max_retries=5, backoff_base_s=0.02,
            ):
                outer_entered.set()
                release_outer.wait(timeout=5.0)

        t = threading.Thread(target=hold_gate)
        t.start()
        assert outer_entered.wait(timeout=5.0), "outer holder never entered the gate"

        ran = []
        with retrieve.background_store_work(
            "defers-while-held", max_wait_s=0.05, max_retries=1, backoff_base_s=0.01,
        ) as gate_ok:
            if gate_ok:
                ran.append(True)
        assert ran == [], "a contending short-budget caller must defer, not run"

        release_outer.set()
        t.join(timeout=5.0)
        assert not t.is_alive()

        acquired = retrieve._BACKGROUND_STORE_WORK_GATE.acquire(timeout=1.0)
        assert acquired, "the real semaphore must not be left corrupted/exhausted"
        retrieve._BACKGROUND_STORE_WORK_GATE.release()


class TestRecallUngated:
    def test_core_dispatch_never_references_the_gate(self) -> None:
        from iai_mcp import core as _core_module

        src = inspect.getsource(_core_module)
        assert "background_store_work" not in src, (
            "core.dispatch (the recall/dispatch entry point) must never "
            "acquire the boot-fleet gate -- recall is reader-isolated and "
            "must always preempt the background fleet"
        )
        assert "_BACKGROUND_STORE_WORK_GATE" not in src


class TestLaunchSiteWiring:
    def test_boot_preload_routes_through_gate(self) -> None:
        from iai_mcp import daemon as _daemon_module

        src = inspect.getsource(_daemon_module)
        body_start = src.index("def _boot_preload_body")
        body_end = src.index("async def _boot_preload(")
        segment = src[body_start:body_end]
        assert "background_store_work(" in segment
        assert "_rebuild_and_save_rgc(store)" in segment
        assert "build_runtime_graph(store)" in segment
        gate_idx = segment.index("background_store_work(")
        rebuild_idx = segment.index("_rebuild_and_save_rgc(store)")
        graph_idx = segment.index("build_runtime_graph(store)")
        assert gate_idx < rebuild_idx < graph_idx, (
            "the gate must wrap both the DB->child rebuild and the runtime "
            "graph reconstruction, not merely appear somewhere in the same "
            "function"
        )

    def test_s4_background_scan_routes_through_gate(self) -> None:
        from iai_mcp import daemon as _daemon_module

        src = inspect.getsource(_daemon_module)
        body_start = src.index("def _s4_body")
        body_end = src.index("await asyncio.to_thread(_s4_body)")
        segment = src[body_start:body_end]
        assert "background_store_work(" in segment
        assert "s4_background_scan(store, 50)" in segment
        gate_idx = segment.index("background_store_work(")
        call_idx = segment.index("s4_background_scan(store, 50)")
        assert gate_idx < call_idx

    def test_forage_for_connections_routes_through_gate(self) -> None:
        from iai_mcp import daemon as _daemon_module

        src = inspect.getsource(_daemon_module)
        body_start = src.index("def _forage_body")
        body_end = src.index("_foraged = await asyncio.to_thread(_forage_body)")
        segment = src[body_start:body_end]
        assert "background_store_work(" in segment
        assert "forage_for_connections(store, 3)" in segment
        gate_idx = segment.index("background_store_work(")
        call_idx = segment.index("forage_for_connections(store, 3)")
        assert gate_idx < call_idx

    def test_drain_deferred_captures_routes_through_gate(self) -> None:
        from iai_mcp import daemon as _daemon_module

        src = inspect.getsource(_daemon_module)
        body_start = src.index("def _drain_body")
        body_end = src.index("async def _drain_and_report(")
        segment = src[body_start:body_end]
        assert "background_store_work(" in segment
        assert "_drain(store)" in segment
        gate_idx = segment.index("background_store_work(")
        call_idx = segment.index("_drain(store)")
        assert gate_idx < call_idx

    def test_preload_ready_set_still_in_finally(self) -> None:
        from iai_mcp import daemon as _daemon_module

        src = inspect.getsource(_daemon_module)
        boot_preload_start = src.index("async def _boot_preload(")
        boot_preload_end = src.index("asyncio.create_task(_boot_preload())")
        segment = src[boot_preload_start:boot_preload_end]
        assert "finally:" in segment
        assert "preload_ready.set()" in segment
        finally_idx = segment.index("finally:")
        set_idx = segment.index("preload_ready.set()")
        assert finally_idx < set_idx

    def test_all_four_sites_use_distinct_names(self) -> None:
        from iai_mcp import daemon as _daemon_module

        src = inspect.getsource(_daemon_module)
        names = {
            "boot_preload",
            "s4_background_scan",
            "forage_for_connections",
            "drain_deferred_captures",
        }
        for name in names:
            assert f'background_store_work("{name}")' in src, (
                f"expected a background_store_work(\"{name}\") call site"
            )


class TestGatePrimitive:
    def test_gate_is_bounded_semaphore_of_one(self) -> None:
        assert isinstance(retrieve._BACKGROUND_STORE_WORK_GATE, type(threading.BoundedSemaphore(1)))

    def test_default_constants_are_sane(self) -> None:
        assert retrieve._BACKGROUND_GATE_MAX_WAIT_SEC_DEFAULT > 0
        assert retrieve._BACKGROUND_GATE_MAX_RETRIES_DEFAULT >= 1
        assert retrieve._BACKGROUND_GATE_BACKOFF_BASE_SEC_DEFAULT > 0

    def test_exception_inside_body_still_releases_gate(self) -> None:
        with pytest.raises(ValueError):
            with retrieve.background_store_work(
                "raises-inside", max_wait_s=0.5, max_retries=2, backoff_base_s=0.01,
            ):
                raise ValueError("boom inside the gated body")

        acquired = retrieve._BACKGROUND_STORE_WORK_GATE.acquire(timeout=1.0)
        assert acquired, "gate was not released after an exception inside the body"
        retrieve._BACKGROUND_STORE_WORK_GATE.release()
