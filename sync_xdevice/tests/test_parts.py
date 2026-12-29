"""The single steps: matching, lighter, reading, use of the machine."""

import h5py
import numpy as np
import pytest
from conftest import F0, RATE, World, write_mat, write_wav

from sync_xdevice import lighter, machine
from sync_xdevice.curves import count, loudness
from sync_xdevice.match import Curves, accepted, accepted_near_hint, link, rough_start
from sync_xdevice.measure import Measured
from sync_xdevice.recordings import Recording
from sync_xdevice.session import common_drift, place_gopro
from sync_xdevice.sound import Sound, Unreadable


def curves_of(world, start, seconds, drift=0.0, seed=0, noise=0.6):
    """Loudness curves of 1000 values per second, without making sound: `world` = events (times, strengths per band)."""
    times, size = world
    x = np.random.default_rng(seed).normal(0, noise, (4, int(seconds * 1000)))
    i = np.round((times - start) / (1 + drift * 1e-6) * 1000).astype(int)
    for k in range(12):                                             # every event fades over 12 ms
        ok = (i + k >= 0) & (i + k < x.shape[1])
        np.add.at(x, (slice(None), i[ok] + k), size[:, ok] * (1 - k / 12))
    return Curves(x)


@pytest.fixture(scope="module")
def pool():
    rng = np.random.default_rng(5)
    times = np.sort(rng.uniform(-100, 2000, 5000))
    return times, rng.exponential(2, (4, len(times)))


def test_start_and_drift(pool):
    a, b = curves_of(pool, 0, 1800, seed=1), curves_of(pool, 12.345, 1700, drift=30, seed=2)
    guess, _ = rough_start(b, a)
    k = link(b, [(a, 0.0)], guess, step=30)
    assert accepted(k) and k.rival <= 2
    assert k.drift == pytest.approx(30, abs=2)
    assert k.start_at_first_sample(k.drift) == pytest.approx(12.345, abs=0.003)
    assert k.start == pytest.approx(12.345 + 30e-6 * 850, abs=0.003)             # as seen from the middle


def test_two_references_and_one_drift_for_all(pool):
    a, b = curves_of(pool, 0, 1800, seed=1), curves_of(pool, -4, 1800, seed=2)
    old = [link(curves_of(pool, s, 360, drift=20, seed=9 + i), [(a, 0.0), (b, -4.0)], s + 0.5) for i, s in enumerate((100, 461, 822))]
    assert all(k.windows == 34 and accepted(k) for k in old)
    assert common_drift(old) == pytest.approx(20, abs=4)
    assert common_drift([]) == 0


def test_other_sounds_are_refused(pool):
    rng = np.random.default_rng(6)
    other = np.sort(rng.uniform(-100, 2000, 5000)), rng.exponential(2, (4, 5000))
    a = curves_of(pool, 0, 1800, seed=1)
    for i in range(12):
        x = curves_of(other, 100 * i, 360, seed=20 + i)
        assert not accepted(link(x, [(a, 0.0)], rough_start(x, a)[0]))
        assert not accepted_near_hint(link(x, [(a, 0.0)], 100 * i, reach=2, window=20, step=20))
    assert link(a, [(a, 0.0)], 5000) is None and not accepted(None)               # no overlap


def test_files_are_one_recording(tmp_path):
    """The border between two files must not cost or add anything, wherever it lies."""
    x = World(4, 30).heard(0, 30)
    write_wav(tmp_path / "whole.wav", x)
    cuts = [0, 777_777, 1_500_001, len(x)]
    for i in range(3):
        write_wav(tmp_path / f"{i}.wav", x[cuts[i]:cuts[i + 1]])
    one, three = Sound([str(tmp_path / "whole.wav")]), Sound([str(tmp_path / f"{i}.wav") for i in range(3)])
    assert one.frames == three.frames and three.file_starts == [c / RATE for c in cuts[:3]]
    assert np.array_equal(one.read(700_000, 1_600_000), three.read(700_000, 1_600_000))
    y = one.read(0, one.frames)
    assert loudness(y, RATE).shape == (4, count(len(y), RATE))


def test_mat(tmp_path):
    x = np.random.default_rng(1).normal(size=(50_000, 4)).astype("f4")
    write_mat(tmp_path / "20261214_15.33.43_log._1.mat", x[:20_000])
    write_mat(tmp_path / "20261214_15.33.43_log._2.mat", x[20_000:])
    s = Sound([str(tmp_path / "20261214_15.33.43_log._1.mat")])
    assert (s.frames, s.rate, len(s.file_seconds)) == (50_000, RATE, 1)
    assert np.array_equal(s.read(15_000, 33_333), x[15_000:33_333, :3])
    with h5py.File(tmp_path / "other.mat", "w") as h:                            # another layout, no rate stored
        h["data"] = x
    s = Sound([str(tmp_path / "other.mat")])
    assert s.rate == 500_000 and np.array_equal(s.read(10, 20), x[10:20, :3])


def test_hydrophones_of_a_five_channel_recorder(tmp_path):
    x = np.arange(500).reshape(100, 5) / 1000
    write_wav(tmp_path / "a.wav", x)
    assert np.allclose(Sound([str(tmp_path / "a.wav")]).read(0, 100), x[:, 2:5], atol=1e-4)
    write_wav(tmp_path / "b.wav", x[:, :3])
    with pytest.raises(Unreadable):
        Sound([str(tmp_path / "a.wav"), str(tmp_path / "b.wav")])


def search(x, part="start"):
    scores = [lighter.pitch_scores(np.ascontiguousarray(c), RATE) for c in x.T.astype("f4")]
    return [p for p in (lighter.press(x.astype("f4"), RATE, c, part, 0.0) for c in lighter.candidates(scores)) if p]


def test_lighter_at_any_pitch():
    n = np.arange(20 * RATE) / RATE
    for f0 in (16_100.0, 17_600.0, 20_300.0):
        x = 0.05 * np.random.default_rng(3).normal(size=(len(n), 3))
        on = (n >= 7.0) & (n < 8.2)
        x[on] += 0.05 * np.sin(2 * np.pi * 2 * f0 * n[on])[:, None]
        x += 0.05 * np.sin(2 * np.pi * 30_000 * n)[:, None]                       # hum all the time does not count
        best = max(search(x), key=lambda p: p.score)
        assert best.f0 == pytest.approx(f0, abs=30)
        assert (best.t0, best.t1) == (pytest.approx(7.0, abs=0.006), pytest.approx(8.2, abs=0.006))


def test_no_lighter_no_press():
    assert not [p for p in search(World(8, 20).heard(0, 20)) if p.score >= lighter.LOUD]


def test_pairs():
    tone = np.ones(2000)
    p = lambda score, f0, t0, t1, part="start": lighter.Press(part, score, f0, t0, t1, tone)
    mine, theirs = [p(70, 17600, 10, 11.2), p(20, 21000, 50, 50.5)], [p(75, 17610, 13, 14.2), p(20, 21000, 90, 90.5)]
    assert lighter.alone(mine, theirs)[0] == pytest.approx(3)
    assert len(lighter.confirming(mine, theirs, 3.02)) == 1 and not lighter.confirming(mine, theirs, 4)
    assert not lighter.pairs(mine, [p(75, 17610, 13, 15)])                        # another length
    assert not lighter.pairs(mine, [p(75, 16100, 13, 14.2)])                      # another pitch
    assert lighter.alone(mine[1:], theirs[1:]) is None                            # too faint to decide alone


def test_lighter_and_sound_disagree(pool):
    """One of the two is wrong and nobody knows which: check, and the uncertainty is not known."""
    a, b = curves_of(pool, 0, 200, seed=1), curves_of(pool, 30, 100, seed=2)
    press = lambda t: lighter.Press("start", 70, 17600, t, t + 1.2, np.ones(2000))
    place = lambda mine: place_gopro((Recording("B", "B", ["b.wav"]), Measured(None, None, [press(mine)]), b), [(a, 0.0, [press(50.0)])])[0]
    agree, other = place(20.0), place(25.0)
    assert (agree.verdict, agree.source, agree.uncertainty) == ("ok", "sound+lighter", 0.01)
    assert (other.verdict, other.source, other.uncertainty) == ("check", "sound", None) and "DISAGREES" in other.evidence
    assert other.start == pytest.approx(30, abs=0.003)


def test_shifted_keeps_time_and_phase():
    for rate in (96_000, 192_000, 500_000):
        t = np.arange(rate) / rate
        x = (np.cos(2 * np.pi * (2 * F0 + 5) * t) * (t > 0.5)).astype("f4")
        z = lighter.shifted(x, rate, 2 * F0)
        assert len(z) == lighter.TONE_RATE
        assert np.argmax(np.abs(z) > 0.25) / lighter.TONE_RATE == pytest.approx(0.5, abs=0.0006)
        s = np.arange(3000, 3900) / lighter.TONE_RATE
        assert np.allclose(z[3000:3900], 0.5 * np.exp(2j * np.pi * 5 * s), atol=0.01)


def test_jobs_fit_the_machine(monkeypatch):
    gb = 10 ** 9
    assert machine.jobs(gb // 10, 28, 64 * gb) == 28                              # big: every core
    assert machine.jobs(gb // 10, 8, 2 * gb) == 8
    assert machine.jobs(gb, 28, 10 * gb) == 7                                     # limited by memory
    assert machine.jobs(gb, 28, 10 * gb, reserved=5 * gb) == 2
    assert machine.jobs(gb, 4, gb // 10) == 1                                     # always at least one
    monkeypatch.delenv("SYNC_XDEVICE_CORES", raising=False)
    everything = machine.cores()
    monkeypatch.setenv("SYNC_XDEVICE_CORES", "1")
    assert machine.cores() == 1 <= everything
    monkeypatch.setenv("SYNC_XDEVICE_MEMORY_GB", "0.5")
    assert machine.free_memory() <= gb // 2
