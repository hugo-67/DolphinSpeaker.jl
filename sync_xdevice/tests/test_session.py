"""A whole session from the files to the table."""

import csv
import json
import os

import numpy as np
import pytest
from conftest import OLD, RATE, START_B, World, listing, touch, write_wav

import sync_xdevice
from sync_xdevice import OneRig, cli, measure, sync_session, table


@pytest.fixture(scope="module")
def solved(session, tmp_path_factory):
    before = listing(session)
    results = tmp_path_factory.mktemp("results")
    rows = sync_session(str(session), str(results))
    return dict(rows=rows, results=results, before=before, session=session)


def by_file(rows):
    return {(r["rig"], r["recorder_file"]): r for r in rows}


def test_starts_are_right(solved):
    r = by_file(solved["rows"])
    first, second, _ = OLD
    assert r["A", "261216_001_0001.WAV"]["start_s"] == 0
    assert r["A", "261216_001_0002.WAV"]["start_s"] == pytest.approx(61.2345, abs=1e-4)
    assert r["B", "261216_001_0001.WAV"]["start_s"] == pytest.approx(START_B, abs=0.003)
    assert r["Old", f"{first}.flac"]["start_s"] == pytest.approx(OLD[first], abs=0.003)
    assert r["Old", f"{second}._1.mat"]["start_s"] == pytest.approx(OLD[second], abs=0.003)


def test_verdicts_and_sources(solved):
    r = by_file(solved["rows"])
    first, second, third = OLD
    assert [(x["verdict"], x["source"], x["uncertainty_s"]) for x in (r["A", "261216_001_0001.WAV"], r["B", "261216_001_0001.WAV"])] \
        == [("ok", "reference", 0), ("ok", "sound+lighter", 0.01)]
    assert r["Old", f"{first}.flac"]["source"] == "sound+lighter"           # faint, beside the hum
    assert r["Old", f"{second}._1.mat"]["source"] == "sound"                # no press during this one
    leftover = r["Old", f"{third}.flac"]                                    # hears nothing of the others
    assert (leftover["verdict"], leftover["source"], leftover["uncertainty_s"]) == ("check", "file_name", 1)
    assert leftover["start_s"] == pytest.approx(OLD[third], abs=1.0)


def test_one_row_per_recorder_file_in_order(solved):
    first, second, third = OLD
    assert [(r["rig"], r["recording"], r["recorder_file"]) for r in solved["rows"]] == [
        ("A", 1, "261216_001_0001.WAV"), ("A", 1, "261216_001_0002.WAV"), ("B", 1, "261216_001_0001.WAV"),
        ("Old", 1, f"{first}.flac"), ("Old", 2, f"{second}._1.mat"), ("Old", 3, f"{third}.flac")]
    r = by_file(solved["rows"])
    assert r["Old", f"{second}._1.mat"]["duration_s"] == pytest.approx(62)              # both halves
    assert r["A", "261216_001_0001.WAV"]["rig_folder"] == "New_device/A"


def test_files_on_disk(solved):
    with open(solved["results"] / "session_sync.csv", encoding="utf-8", newline="") as f:
        text = f.read()
    assert text == table.csv_text(solved["rows"])
    rows = list(csv.DictReader(text.splitlines()))
    assert tuple(rows[0]) == table.COLUMNS and len(rows) == 6
    facts = json.loads((solved["results"] / "session_sync.json").read_text(encoding="utf-8"))
    assert set(facts) == {"format", "format_version", "created_utc", "program", "program_version", "session_folder",
                          "reference", "verdict", "left_out", "warnings"}
    assert (facts["format"], facts["format_version"], facts["program"]) == ("session_sync", 1, "sync_xdevice")
    assert facts["reference"] == {"rig": "A", "recording": 1, "rig_folder": "New_device/A"}
    assert facts["verdict"] == "check" and facts["session_folder"] == str(solved["session"])
    assert [os.path.basename(x["path"]) for x in facts["left_out"]] == ["UW_taptest"]


def test_nothing_is_written_into_the_data_folder(solved):
    assert listing(solved["session"]) == solved["before"]


def test_second_run_uses_the_cache(solved, monkeypatch):
    def fail(*_):
        raise AssertionError("measured again")
    monkeypatch.setattr(measure, "_measure", fail)
    assert sync_session(str(solved["session"]), str(solved["results"])) == solved["rows"]
    with pytest.raises(AssertionError):                                     # other settings: the cache does not count
        monkeypatch.setattr(measure, "SETTINGS", ("changed",))
        sync_session(str(solved["session"]), str(solved["results"]))


def test_damaged_cache_and_little_memory_give_the_same(solved, tmp_path, monkeypatch):
    for f in (solved["results"] / measure.CACHE).iterdir():
        (tmp_path / measure.CACHE).mkdir(exist_ok=True)
        (tmp_path / measure.CACHE / f.name).write_bytes(b"broken")
    monkeypatch.setenv("SYNC_XDEVICE_MEMORY_GB", "0.4")
    monkeypatch.setenv("SYNC_XDEVICE_CORES", "2")
    rows = sync_session(str(solved["session"] / "New_device"), str(tmp_path))                 # only A and B, to save time
    assert [r["start_s"] for r in rows] == [r["start_s"] for r in solved["rows"][:3]]


def test_recording_that_does_not_belong_is_refused(solved, tmp_path, capsys):
    root = tmp_path / "session"
    write_wav(root / "A/261216_001_0001.WAV", World(1, 90).heard(0, 90, seed=1))
    write_wav(root / "B/261216_001_0001.WAV", World(2, 90).heard(0, 90, seed=2))
    touch(root / "A/GH01.MP4"), touch(root / "B/GH01.MP4")
    assert cli.main([str(root), str(tmp_path / "out")]) == 1
    row = list(csv.DictReader(open(tmp_path / "out/session_sync.csv", encoding="utf-8")))[1]
    assert (row["rig"], row["start_s"], row["drift_ppm"], row["uncertainty_s"]) == ("B", "", "0.000", "")
    assert (row["verdict"], row["source"]) == ("failed", "none")


def test_silence_has_no_vote(tmp_path):
    """Half a minute of digital silence in a recording, or in the reference, must not spoil the match."""
    world = World()
    a = world.heard(0.0, 130, seed=1)
    b = world.heard(3.0, 125, seed=2)
    old = world.heard(-4.0, 130, channels=4, seed=3)
    a[40 * RATE:70 * RATE] = 0
    old[60 * RATE:92 * RATE] = 0
    for path, x in (("A/261216_001_0001.WAV", a), ("B/261216_001_0001.WAV", b), ("Old_device/20261214_15.33.43_log.flac", old)):
        write_wav(tmp_path / "data" / path, x)
    for path in ("A/GH01.MP4", "B/GH02.MP4", "Old_device/20261214_15.33.43_log.mkv"):
        touch(tmp_path / "data" / path)
    _, in_b, in_old = sync_session(str(tmp_path / "data"), str(tmp_path / "results"))
    assert (in_old["verdict"], in_b["verdict"]) == ("ok", "ok")
    assert (in_old["start_s"], in_b["start_s"]) == (pytest.approx(-4.0, abs=0.003), pytest.approx(3.0, abs=0.003))


def test_unreadable_file_is_left_out(tmp_path):
    root, world = tmp_path / "session", World(1, 90)
    write_wav(root / "A/261216_001_0001.WAV", world.heard(0, 90, seed=1))
    write_wav(root / "B/261216_001_0001.WAV", world.heard(4, 80, seed=2))
    write_wav(root / "Old/20261216_10.00.00_log.flac", world.heard(9, 70, seed=3))
    (root / "Old/20261216_10.02.00_log.mat").write_bytes(b"not a mat file")
    for name in ("A/GH01.MP4", "B/GH01.MP4", "Old/20261216_10.00.00_log.mkv"):
        touch(root / name)
    rows = sync_session(str(root), str(tmp_path / "out"))
    assert [r["rig"] for r in rows] == ["A", "B", "Old"] and all(r["verdict"] == "ok" for r in rows)
    facts = json.loads((tmp_path / "out/session_sync.json").read_text())
    assert facts["left_out"][0]["path"].endswith("10.02.00_log.mat") and "cannot be read" in facts["warnings"][0]


def test_second_take_is_a_recording_of_its_own(tmp_path):
    """A stops and starts again; B runs through. The second take shares no sound with the first, only with B."""
    root, world = tmp_path / "session", World(3, 150)
    write_wav(root / "A/261216_001_0001.WAV", world.heard(0, 60, seed=1))
    write_wav(root / "A/261216_002_0001.WAV", world.heard(72.5, 55, seed=2))
    write_wav(root / "B/261216_001_0001.WAV", world.heard(6, 130, seed=3))
    touch(root / "A/GH01.MP4"), touch(root / "B/GH01.MP4")
    rows = sync_session(str(root), str(tmp_path / "out"))
    assert [(r["rig"], r["recording"], r["verdict"]) for r in rows] == [("A", 1, "ok"), ("A", 2, "ok"), ("B", 1, "ok")]
    assert np.allclose([r["start_s"] for r in rows], [0, 72.5, 6], atol=0.003)


def test_command_line(solved, tmp_path, capsys):
    session, results = str(solved["session"]), str(solved["results"])
    assert cli.main([session, results]) == 0                                # check is not failed
    assert "session_sync.csv" in capsys.readouterr().out
    assert cli.main([session, str(tmp_path / "new"), "--dry-run"]) == 0 and not (tmp_path / "new").exists()
    assert "UW_taptest" in capsys.readouterr().out
    assert cli.main([str(tmp_path / "missing"), results]) == 2
    assert cli.main([session, str(solved["session"] / "results")]) == 2     # never into the data
    assert cli.main([str(tmp_path), results]) == 2                          # no recordings
    assert cli.main([session, results, "--skip-list=" + str(tmp_path / "no.txt")]) == 2
    with pytest.raises(SystemExit) as stop:
        cli.main([session])
    assert stop.value.code == 2


def test_one_rig(solved, tmp_path):
    only = str(solved["session"] / "New_device/A")
    assert cli.main([only, str(tmp_path)]) == 0 and not (tmp_path / "session_sync.csv").exists()
    with pytest.raises(OneRig):
        sync_session(only, str(tmp_path))


def test_nothing_old_is_left_when_it_fails(tmp_path):
    root, out = tmp_path / "session", tmp_path / "out"
    out.mkdir()
    tables = [out / "session_sync.csv", out / "session_sync.json"]
    for rig in "AB":
        (root / rig).mkdir(parents=True)
        (root / rig / "261216_001_0001.WAV").write_text("not a recording")
        touch(root / rig / "GH01.MP4")
    for path in tables:
        path.write_text("of an earlier run")
    assert cli.main([str(root), str(out), "--dry-run"]) == 0 and all(p.exists() for p in tables)
    assert cli.main([str(root), str(out)]) == 2 and not any(p.exists() for p in tables)


def test_version():
    assert sync_xdevice.__version__
