import pytest

from resolver.backoff import call_with_backoff
from resolver.ratelimit import BudgetExhausted, Limiter


def mk(clock, **kw):
    return Limiter("t", clock=clock.clock, wall=clock.wall, sleep=clock.sleep, **kw)


def test_requests_per_second_waits(clock):
    lim = mk(clock, rps=1)
    lim.acquire()
    t0 = clock.t
    lim.acquire()
    assert clock.t - t0 == pytest.approx(1.0, abs=0.01)
    assert lim.waits[0][0] == "requests_per_second"


def test_min_interval_arxiv_style(clock):
    lim = mk(clock, min_interval=3.0)
    lim.acquire()
    t0 = clock.t
    lim.acquire()
    assert clock.t - t0 == pytest.approx(3.0, abs=0.01)


def test_requests_per_minute(clock):
    lim = mk(clock, rpm=2)
    lim.acquire(); lim.acquire()
    t0 = clock.t
    lim.acquire()
    assert clock.t - t0 == pytest.approx(60.0, abs=0.01)


def test_tokens_per_minute_and_reconcile(clock):
    lim = mk(clock, tpm=100)
    t = lim.acquire(60)
    lim.reconcile(t, 10)          # real usage was lower
    t0 = clock.t
    lim.acquire(60)               # 10 + 60 <= 100: no wait
    assert clock.t == t0
    lim.acquire(60)               # 70 + 60 > 100: wait for the window
    assert clock.t > t0
    assert lim.waits[-1][0] == "tokens_per_minute"


def test_single_request_above_tpm_is_refused(clock):
    with pytest.raises(ValueError):
        mk(clock, tpm=100).acquire(500)


def test_safety_margin_floors(clock):
    assert mk(clock, rpm=10, margin=0.85).rpm == 8


def test_daily_budget_persists_and_resets(clock, tmp_path):
    state = tmp_path / "s.json"
    lim = mk(clock, rpd=2, state_path=state)
    lim.acquire(); lim.acquire()
    with pytest.raises(BudgetExhausted):
        lim.acquire()
    again = mk(clock, rpd=2, state_path=state)      # restart, same day
    with pytest.raises(BudgetExhausted):
        again.acquire()
    clock.w += 86400                                # next day
    mk(clock, rpd=2, state_path=state).acquire()


def test_daily_tokens(clock):
    lim = mk(clock, tpd=100)
    lim.acquire(90)
    with pytest.raises(BudgetExhausted):
        lim.acquire(20)


def test_backoff_retries_then_succeeds():
    calls, sleeps = [], []

    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("429")
        return "ok"

    out = call_with_backoff(fn, classify=lambda e: (True, None), max_attempts=4, base_delay=1, max_delay=30,
                            sleep=sleeps.append, rand=lambda: 1.0)
    assert out == "ok" and len(calls) == 3 and sleeps == [1.0, 2.0]


def test_backoff_honors_retry_after_and_stops():
    sleeps = []

    def fn():
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        call_with_backoff(fn, classify=lambda e: (True, 7.0), max_attempts=3, base_delay=1, max_delay=30,
                          sleep=sleeps.append)
    assert sleeps == [7.0, 7.0]


def test_backoff_non_retryable_raises_immediately():
    sleeps = []
    with pytest.raises(ValueError):
        call_with_backoff(lambda: (_ for _ in ()).throw(ValueError()), classify=lambda e: (False, None),
                          max_attempts=5, base_delay=1, max_delay=30, sleep=sleeps.append)
    assert sleeps == []
