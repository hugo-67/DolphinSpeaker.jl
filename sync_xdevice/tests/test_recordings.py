"""Finding the recordings: the rules of src/recording_folders.jl."""

from pathlib import Path

import pytest
from conftest import touch

from sync_xdevice.recordings import (DEFAULT_SKIP_LIST, device_of, find_session, gopro_takes, load_skip_list, name_time,
                                     old_takes, skipped)


def make(root, *names):
    for name in names:
        touch(root / name)
    return str(root)


def rigs(root, **kw):
    root = Path(root).resolve()
    return [(r.rig, r.number, str(Path(r.folder).relative_to(root)), [Path(f).name for f in r.files])
            for r in find_session(root, **kw).recordings]


def test_skip_list_is_the_runners():
    runner = Path(__file__).parents[2] / "config/skip_recordings.txt"
    if not runner.exists():
        pytest.skip("the package is used without the rest of the repo")
    assert DEFAULT_SKIP_LIST.read_text(encoding="utf-8") == runner.read_text(encoding="utf-8")


def test_skipped_names():
    skip = load_skip_list()
    assert all(skipped(n, skip) for n in ("UW Tap_test", "UW_taptest", "UW_test", "Results", "calibration 2", "x_overlaid.mp4"))
    assert not any(skipped(n, skip) for n in ("Clicker_test", "Old_device", "New_device", "20261214_15.33.43_log.mkv"))


def test_three_rigs(tmp_path):
    root = make(tmp_path, "New_device/A/GH01.MP4", "New_device/A/261216_001_0001.WAV", "New_device/A/261216_001_0002.WAV",
                "New_device/B/GH01.MP4", "New_device/B/261216_001_0001.WAV",
                "Old_device/20261214_15.33.43_log.mkv", "Old_device/20261214_15.33.43_log.flac",
                "od2/mat/20261214_15.33.43_log..mat", "od2/UW_test/20261214_15.19.02_log.mkv", "notes.rtf", ".DS_Store")
    assert rigs(root) == [("A", 1, "New_device/A", ["261216_001_0001.WAV", "261216_001_0002.WAV"]),
                          ("B", 1, "New_device/B", ["261216_001_0001.WAV"]),
                          ("Old", 1, "Old_device", ["20261214_15.33.43_log.flac"])]
    assert {(Path(p).name, why) for p, why in find_session(root).left_out} \
        == {("mat", "recorder files but no video"), ("UW_test", "in the skip list")}


def test_videos_and_sound_in_subfolders(tmp_path):
    root = make(tmp_path, "Acoustics/New_device/GoPro/01.mp4", "Acoustics/New_device/Recorder/251126_001_0001.WAV",
                "Acoustics/Old_device/20251126_14.09.29_log.mkv", "Acoustics/Old_device/20251126_14.09.29_log._1.mat",
                "Acoustics/Old_device/20251126_14.09.29_log._2.mat", "Drone/DJI.MP4")
    assert rigs(root) == [("New", 1, "Acoustics/New_device", ["251126_001_0001.WAV"]),
                          ("Old", 1, "Acoustics/Old_device", ["20251126_14.09.29_log._1.mat"])]


def test_rigs_at_two_levels_are_one_session(tmp_path):
    root = make(tmp_path, "New_device/1.mp4", "New_device/251205_001_0001.WAV",
                "Acoustics/Old_device/20251205_10.11.45_log.mkv", "Acoustics/Old_device/20251205_10.11.45_log.flac")
    assert [r[0] for r in rigs(root)] == ["New", "Old"]


def test_several_sessions_are_refused(tmp_path):
    root = make(tmp_path, *(f"{day}/{rig}/{f}" for day in ("01", "02") for rig in "AB" for f in ("GH01.MP4", "261216_001_0001.WAV")))
    with pytest.raises(ValueError, match="several sessions"):
        find_session(root)
    assert [r[0] for r in rigs(tmp_path / "01")] == ["A", "B"]


def test_several_days_are_refused(tmp_path):
    make(tmp_path, "16_11/GH01.MP4", "16_11/261116_001.WAV", "17_11/GH02.MP4", "17_11/261117_001_0001.WAV", "17_11/261117_001_0002.WAV")
    with pytest.raises(ValueError, match=r"2 days \(261116, 261117\)"):
        find_session(tmp_path)
    make(tmp_path / "17_11", "Old_device/1.mkv", "Old_device/20261214_15.33.43_log.flac")          # the old device's date does not count
    assert [r[0] for r in rigs(tmp_path / "17_11")] == ["New", "Old"]


def test_rig_named_above(tmp_path):
    root = make(tmp_path, "A/2.Off/GH01.MP4", "A/2.Off/261125_004_0001.WAV", "A/3.On/GH02.MP4", "A/3.On/261125_005_0001.WAV",
                "B/2.Off/GH01.MP4", "B/2.Off/261125_004_0001.WAV")
    assert [r[:3] for r in rigs(root)] == [("A", 1, "A/2.Off"), ("A", 1, "A/3.On"), ("B", 1, "B/2.Off")]


def test_devices():
    assert [device_of(n) for n in ("x/A", "x/New_device_A", "New device B", "New_device", "Recorder")] == ["A", "A", "B", "New", "New"]
    assert device_of("x/A", ["1.mkv"]) == "Old"


def test_takes_are_not_glued_together():
    names = ["261216_001_0001.WAV", "261216_001_0002.WAV", "261216_001_0004.WAV", "261216_002_0001.WAV", "other.wav"]
    assert gopro_takes(names) == [names[:2], names[2:3], names[3:4], names[4:]]


def test_camera_sound_is_not_the_recorder(tmp_path):
    root = make(tmp_path, "A/GH01.MP4", "A/GH01.wav", "A/261216_001_0001.WAV")
    assert rigs(root) == [("A", 1, "A", ["261216_001_0001.WAV"])]


def test_old_copies_and_halves(tmp_path):
    make(tmp_path, "20261214_15.33.43_log._1.mat", "20261214_15.33.43_log._2.mat", "20261214_15.33.43_log.flac",
         "20261214_15.39.44_log.flac", "20261214_15.39.44_log..wav")
    assert [Path(t[0]).name for t in old_takes([str(p) for p in tmp_path.iterdir()])] \
        == ["20261214_15.33.43_log._1.mat", "20261214_15.39.44_log.flac"]


def test_name_time():
    assert name_time("20261214_15.39.44_log.flac") - name_time("20261214_15.33.43_log.flac") == 361
    assert name_time("20261215_00.00.10_log.flac") - name_time("20261214_23.59.50_log.flac") == 20
    assert name_time("a.flac") is None and name_time("20269999_15.39.44_log.flac") is None
