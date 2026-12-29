# test-group: data
"""Data-dependent dry run of the calibrate_rig driver (T15): discovery + S0 only, read-only.

Uses the real A/B folders $CALF_ROOT/upload/clicker_20261125 and $CALF_ROOT/upload/checkerboard_20261127
(skipped when absent). Writes only into pytest's tmp dir. About 3 s (ffprobe on 47 files).
    .venv/bin/python -I -m pytest -q test/calibrate_rig/driver
"""
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
import calibrate_rig as cr  # noqa: E402

CALF = Path(os.environ.get("CALF_ROOT", "/media/spin/anas2/data/calf"))
CLICKER = CALF / "upload" / "clicker_20261125"
BOARD = CALF / "upload" / "checkerboard_20261127"

pytestmark = pytest.mark.skipif(not (CLICKER.is_dir() and BOARD.is_dir()), reason="real A/B data not mounted")


def snapshot(*roots):
    return sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for r in roots for p in r.rglob("*"))


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    before = snapshot(CLICKER, BOARD)
    c = cr.open_campaign(tmp_path_factory.mktemp("dry") / "work", paths=[CLICKER, BOARD])
    c.advance(until="S0_discover")
    assert snapshot(CLICKER, BOARD) == before, "the source folders changed"
    return c


def test_s0_done_and_rigs_matched(campaign):
    assert campaign.stage("S0_discover")["status"] == "done", campaign.checklist()
    assert set(campaign.state["rigs"]) == {"gopro_d3_A", "gopro_d3_B"}
    assert all(campaign.stage(s)["status"] == "pending" for s in cr.STAGES[1:])


def test_sessions_match_the_hand_made_plans(campaign):
    plan = campaign.resolve()
    got = {(c["rig_id"], c["setting_id"]): [Path(p).name for p in c["audio"]] for c in plan["clickers"]}
    assert got == {
        ("gopro_d3_A", "hs_boost"): ["261125_003.WAV"], ("gopro_d3_B", "hs_boost"): ["261125_003.WAV"],
        ("gopro_d3_A", "off"): ["261125_004_0001.WAV", "261125_004_0002.WAV"],
        ("gopro_d3_B", "off"): ["261125_004_0001.WAV", "261125_004_0002.WAV"],
        ("gopro_d3_A", "hs_eis"): ["261125_005_0001.WAV"], ("gopro_d3_B", "hs_eis"): ["261125_005.WAV"]}
    for c in plan["clickers"]:
        assert len(c["videos"]) == 2                       # GHccNNNN chapters linked
    groups = {}
    for c in plan["clickers"]:
        groups.setdefault(c["group"], set()).add(c["rig_id"])
    assert all(v == {"gopro_d3_A", "gopro_d3_B"} for v in groups.values())   # A/B recorded together
    boards = {(g["rig_id"], g["setting_id"]): len(g["videos"]) for g in plan["boards"]}
    assert boards == {("gopro_d3_A", "hs_boost"): 6, ("gopro_d3_A", "hs_eis"): 7, ("gopro_d3_A", "off"): 6}


def test_checklist_names_what_is_missing(campaign):
    items = campaign.detail_items()
    assert not [i for i in items if i["level"] == "MISSING"]
    no_board = {i["title"]: i for i in items if i["title"].startswith("No checkerboard video for GoPro B")}
    assert set(no_board) == {f"No checkerboard video for GoPro B, {s}"
                             for s in ("HyperSmooth Boost", "HyperSmooth On", "Stabilisation off")}
    for i in no_board.values():                      # A's lens of the same setting is borrowed -> provisional
        assert i["level"] == "WARN" and "GoPro A" in i["detail"] and "provisional" in i["detail"]
    assert not [i for i in items if i["level"] == "FAIL"]
    unused = [i for i in items if i["title"].startswith("Sound file not used: 261125_002.WAV")]
    assert len(unused) == 2
