"""Controlled event experiments with fixed parents, then equal numbers of exported rows."""
import argparse
from collections import Counter

import numpy as np

from common import OUT, POOLS, SPEC, arrays, digest, load, parents, read, save, tsv
from features import neighbors, words
from fit import run_fit
from metrics import (Geometry, Ledger, KIND, RID, contrasts, counts, sensitivity, write_ledgers)
from ranking import chosen, path, predictions
from segments import MODES, descriptions, retrieve

BUDGETS = (1233,3452,6166)
PRIMARY = SPEC["events"]["primary_n"]


def tag(pool,m):
    return f"events/{pool}/{m}"


def estimates(pool,t,part,m,workers,recount):
    dest = OUT/tag(pool,m)
    g = part.g
    if m=="grown":
        pred = predictions(path(pool))
        assert np.array_equal(g.pid,pred["pid"])
        save(dest/"parent_scores.json",dict(predictions=digest(OUT/path(pool)/"predictions.npz")))
    elif not recount:
        x = descriptions(t,pool,part)
        a = neighbors(g,x)
        word = words(g.rec,g.ev)
        save(dest/"labels.json",dict(labels=dict(Counter(word)),parents=len(t["rec"]),children=len(g),
             sources=digest(OUT/"partition"/pool/(m+".npz"))))
        return run_fit(tag(pool,m),g,dict(S=x,C=np.c_[x,a]),word,workers=workers)
    else:
        pred = predictions(tag(pool,m))
        assert np.array_equal(pred["uid"],g.uid)
    return ({k:pred["order_"+k] for k in ("S","C","G")},
            {k:pred["keep_"+k] for k in ("C_24","C_28")}, (pred["type_p"]>.5).astype(np.int8))


def report(new, parent, whole, owner):
    """Distinguish improved segmentation from new parents entering a list."""
    stats = new.summary()
    delta = new.hit["matched"] & ~whole.hit["matched"]
    first = parent.hit["found"]
    ref_ix = np.flatnonzero(delta)
    parent_was_selected = np.zeros(len(delta),bool)
    parent_was_selected[ref_ix] = whole.mask[owner[new.assigns["matched"][ref_ix]]]
    stats.update(parent_matched=counts(parent.hit["matched"]),parent_found=counts(first),
                 parent_review_seconds=parent.g.seconds(parent.mask),
                 new_match_over_whole=counts(delta),lost_match_over_whole=counts(whole.hit["matched"] & ~new.hit["matched"]),
                 new_match_already_found=counts(delta & whole.hit["found"]),
                 new_match_from_old_list_parent=counts(delta & parent_was_selected),
                 new_match_within_current_parent_coverage=counts(delta & first),
                 net_new_parent_finds=counts(first & ~whole.hit["found"]),
                 lost_parent_finds=counts(~first & whole.hit["found"]))
    return stats


def evaluate(pool,partset,est,base):
    folder = OUT / "events" / pool
    base_g = partset["grown"].g
    parent_ledger = Ledger(base_g)
    base_types = (base["type_p"]>.5).astype(np.int8)
    whole = {f"{arm}_{n}":parent_ledger.evaluate(chosen(base,arm,n),base_types)
             for arm in ("C","S","G") for n in BUDGETS}
    whole.update({f"C_{n}":parent_ledger.evaluate(chosen(base,"C",str(n)),base_types) for n in (24,28)})
    record, scores = {}, {}
    for m,part in partset.items():
        g = part.g
        event = Ledger(g)
        ranks, keep, typed = est[m]
        fixed, equal, sources = {}, {}, {}
        d = record[m] = {"fixed":{}, "equal":{}}
        rows = scores[m] = {}
        for key, old in whole.items():
            arm, value = key.split("_")
            n = int(value)
            if arm=="C":
                fixed[key] = q = event.evaluate(np.flatnonzero(old.mask[part.owner]), typed)
                d["fixed"][key] = report(q,old,old,part.owner)
            ix = ranks[arm][:n] if n in BUDGETS else np.flatnonzero(keep[key])
            equal[key] = event.evaluate(ix, typed)
            sources[key] = parent_ledger.evaluate(np.unique(part.owner[ix]),base_types)
            rows[key] = report(equal[key],sources[key],old,part.owner)
            d["equal"][key] = rows[key]
        for name,results in [("fixed",fixed),("equal",equal),("parents",sources)]:
            write_ledgers(folder/m/(name+".npz"),results)
        save(folder/m/"details.json",dict(fixed={k:v.summary(detailed=True) for k,v in fixed.items()},
                                          equal={k:v.summary(detailed=True) for k,v in equal.items()}),indent=None)
        # Retain outcomes for paired rematching, never use a label to choose a partition.
        d["objects"] = {"fixed":fixed,"equal":equal,"parents":sources}
        r = rows["C_3452"]
        print(pool,m,"3452 exported",r["matched"],"tight",r["time50"],"parent",r["parent_found"],flush=True)
    for a,b in [("valley","equal"),("conservative","equal_conservative")]:
        for key in record[a]["fixed"]:
            assert record[a]["fixed"][key]["alerts"] == record[b]["fixed"][key]["alerts"]
    paired = {}
    ledger_rows = []
    for a,b in [("grown","core"),("padded","grown"),("valley","equal"),("conservative","equal_conservative"),
                ("conservative","grown"),("conservative","padded"),("conservative","valley")]:
        for which in ("fixed","equal"):
            for n in BUDGETS:
                key = f"C_{n}"
                x,y = [record[q]["objects"][which][key] for q in (a,b)]
                name = f"{which}_{a}_vs_{b}_{n}"
                paired[name] = contrasts(x,y)
                baseline = whole[key]
                for i in np.flatnonzero(x.hit["matched"] != y.hit["matched"]):
                    src = x if x.hit["matched"][i] else y
                    j = src.assigns["matched"][i]
                    ledger_rows.append([name,i,RID[i],int(baseline.hit["found"][i]),"gain" if src is x else "loss",
                                        src.g.uid[j],src.g.pid[j]])
    tsv(folder/"changes.tsv.gz",["contrast","ref","reference","already_found","direction","child","parent"],ledger_rows)
    for d in record.values():
        del d["objects"]
    save(folder/"summary.json",record)
    save(folder/"paired.json",paired,indent=None)
    col = f"C_{PRIMARY}"
    ch = record["conservative"]["equal"][col]
    rule = {}
    for comp in ("grown","equal_conservative"):
        incumbent = record[comp]["equal"][col]
        rule[comp] = dict(strictly_more_trills=ch["matched"][1]>incumbent["matched"][1],
                          more_trills_at_half=ch["time50"][1]>incumbent["time50"][1],
                          preserves_chirps=ch["matched"][0]>=incumbent["matched"][0],
                          preserves_parent_coverage=all(a>=b for a,b in zip(ch["parent_found"],incumbent["parent_found"])))
    save(folder/"gates.json",dict(primary="conservative",cost=PRIMARY,rules=rule,
                                  natural_pass=all(all(z.values()) for z in rule.values())))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--pool",choices=POOLS)
    ap.add_argument("--recount",action="store_true")
    a=ap.parse_args()
    for pool in (a.pool,) if a.pool else POOLS:
        t = parents(pool)
        base = predictions(path(pool))
        assert np.array_equal(t["pid"],base["pid"])
        partset = {m:retrieve(pool,t,m) for m in MODES}
        est = {m:estimates(pool,t,partset[m],m,a.workers,a.recount) for m in MODES}
        evaluate(pool,partset,est,base)


if __name__ == "__main__":
    main()
