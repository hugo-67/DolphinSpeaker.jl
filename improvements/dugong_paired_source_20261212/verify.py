"""Verify saved results by rescoring exported Raven and re-running the inference CLI."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf
from scipy.special import expit

from measure import all_thresholds
from project import ART, CFG, GROUPS, HERE, ROOT, SR, audio, digest, dump, inputs, segment
from raven_io import read_table

SCORE_KEY = "D1_080426/20260408_090547.flac"


def run_cli(*args):
    return subprocess.run([sys.executable, str(HERE/"scan.py"), *map(str,args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    parser.add_argument("--audio-root",type=Path,default=ROOT)
    args = parser.parse_args()
    out = ART/"verification"
    out.mkdir(parents=True,exist_ok=True)
    records,_ = inputs()
    result_path = ART/"evaluation"/"results.json"
    results = json.loads(result_path.read_text())
    same = {}
    for arm in ("ordinary","paired"):
        same[arm] = {}
        for profile in ("f2","review_10"):
            root = ART/"evaluation"/"profiles"/arm/profile/"raven"
            rows = {key:read_table(root/f"{key}.Table.1.selections.txt")[0] for key in records}
            metrics,_ = all_thresholds(rows,detail=False)
            for name, observed in metrics.items():
                saved = results["methods"][arm]["profiles"][profile][name]
                for field in ("tp","unmatched","fn","hits","subtype_confusion","hours"):
                    if observed[field] != saved[field]:
                        raise ValueError(f"Raven re-score differs in {arm}/{profile}/{name}/{field}")
            same[arm][profile] = {name:value["tp"] for name,value in metrics.items()}
    key_file = args.audio_root/SCORE_KEY
    model = ART/"fit"/"A"/"paired.pt"
    original = ART/"natural"/"A"/"A"/f"{SCORE_KEY}.npz"
    rescored = out/"normal_inference.npz"
    cut_path = ART/"evaluation"/"calibration"/"A.json"
    cut = json.loads(cut_path.read_text())["arms"]["paired"]["f2"]["cutoff"]
    run_cli("--device",args.device,"file",model,key_file,rescored,"--pool",original,"--cutoff",cut)
    with np.load(original,allow_pickle=False) as truth, np.load(rescored,allow_pickle=False) as actual:
        np.testing.assert_array_equal(actual["boxes"],truth["boxes"])
        exact = float(np.max(abs(actual["logits"]-truth["paired"]),initial=0))
        rank_score = expit(truth["paired"].max(axis=1).astype(np.float64))
        score_diff = float(np.max(abs(rank_score-actual["score"]),initial=0))
        different_subtypes = int(np.count_nonzero(np.argmax(truth["paired"],axis=1)!=actual["subtype"]))
        different_alerts = int(np.count_nonzero((rank_score>=cut)!=actual["selected"]))
        candidate_count = len(actual["boxes"])
        if args.device == "cuda":
            # One pool may choose a different (hop-aligned) context halo than two pools.
            np.testing.assert_allclose(actual["logits"],truth["paired"],rtol=0,atol=.001)
            assert different_subtypes == different_alerts == 0
    demo = out/"held_excerpt.wav"
    comp = out/"held_excerpt_components.wav"
    # Present a 12+ second held excerpt so waveform verification crosses a chunk boundary.
    with audio(SCORE_KEY, args.audio_root) as stream:
        y = segment(stream,frame:=min(stream.frames-13*SR,25*SR),13*SR)
    sf.write(demo,y,SR,subtype="FLOAT")
    run_cli("--device",args.device,"file",model,demo,comp)
    bands, sr = sf.read(comp,dtype="float32",always_2d=True)
    assert (len(bands),sr,bands.shape[1]) == (len(y),SR,3)
    np.testing.assert_allclose(bands.sum(axis=1),y,rtol=0,atol=2e-7)
    zero_key, = (k for k,v in records.items() if v["frames"] == 0)
    zero_group = records[zero_key]["group"]
    with np.load(ART/"natural"/zero_group/zero_group/f"{zero_key}.npz",allow_pickle=False) as zero:
        assert len(zero["boxes"]) == len(zero["paired"]) == len(zero["ordinary"]) == 0
    dump(out/"receipt.json",dict(normal_file_inference=dict(recording=SCORE_KEY,max_abs_logit_difference=exact,
                                    max_abs_probability_difference=score_diff, changed_subtypes=different_subtypes,
                                    changed_alerts=different_alerts, n_candidates=candidate_count,
                                    output_sha256=digest(rescored)),
                                 raven_recount=same,results_sha256=digest(result_path),
                                 reconstruction=dict(start_sample=frame,samples=len(y),
                                     max_abs_mix_residual=float(np.max(abs(bands.sum(axis=1)-y))),
                                     output_sha256=digest(comp)),
                                 zero_frame_entry=zero_key))
    print("Raven recount, regular file inference and waveform-sum parity passed",flush=True)


if __name__ == "__main__":
    main()
