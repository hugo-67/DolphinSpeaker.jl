"""The output format of docs/session_sync_format.md."""

from pathlib import Path

import pytest

from sync_xdevice import table

ROW = dict(rig="B", recording=1, recorder_file="a, b.WAV", rig_folder="New_device/B", duration_s=744.944198, start_s=-0.00001,
           drift_ppm=-3.66, picture_lag_s=0, verdict="ok", source="sound", uncertainty_s=0.01, evidence='sound 5/6, "x"')


def test_text():
    unknown = ROW | dict(recorder_file="c.flac", start_s=None, drift_ppm=0.0, verdict="failed", source="none", uncertainty_s=None,
                         evidence="no clear match")
    assert table.csv_text([ROW, unknown]) == (
        "rig,recording,recorder_file,rig_folder,duration_s,start_s,drift_ppm,picture_lag_s,verdict,source,uncertainty_s,evidence\n"
        'B,1,"a, b.WAV",New_device/B,744.9442,0.0000,-3.660,0,ok,sound,0.01,"sound 5/6, ""x"""\n'
        "B,1,c.flac,New_device/B,744.9442,,0.000,0,failed,none,,no clear match\n")


def test_worst_verdict():
    assert table.worst([ROW, ROW | dict(verdict="check")]) == "check"
    assert table.worst([ROW | dict(verdict="failed"), ROW]) == "failed"


def test_columns_are_those_of_the_description():
    text = Path(__file__).parents[2] / "docs/session_sync_format.md"
    if not text.exists():
        pytest.skip("the package is used without the rest of the repo")
    assert ",".join(table.COLUMNS) in text.read_text(encoding="utf-8")
