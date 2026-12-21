# What the later signal-machine results change in this review

**Purpose.** This note lists every statement in `20261212_acoustic_company/` that is
outdated, superseded, or needs re-testing after the later work in
[`../20261212_signal_machine/`](../20261212_signal_machine/), and the items whose
conclusion changes as a result. It does not edit the original acoustic files: the
snapshot in `results/lines.npz` / `results/envelopes.npz` remains a valid historical
record of the `june_a` experiment. Tags: **[conclusion-changing]** = the headline
recommendation or interpretation must change; **[numbers stale]** = quoted counts no
longer describe the current signal-machine pool; **[needs retest]** = plausible but
unproven on the new ears/decoder; **[still stands]** = checked, not overturned.

## Verdict in one paragraph

The acoustic partition measurement on `june_a` is internally sound, but three of its
headline conclusions are superseded by signal-machine results that postdate the
snapshot: (1) "only 14.4% matched a Raven call, so automated reporting still faces a
large precision problem" — Raven is now shown incomplete, and blind audits rate the
top of the signal-machine queues 75–95% clear calls; Raven agreement can no longer be
read as precision or used to rank good detectors. (2) "June is therefore unsuitable
for independently qualifying this combination" — true for descendants of the
June-noise ears (`june_a`, `june_b`), but signal-machine's `april_b` ear (April noise
only) passed a frozen, pre-registered June exam at 93%/97% found; the acoustic
combination itself still has no June qualification because it was never rerun on
`april_b` tracks. (3) "Keep the physical tracker and two event policies … use the old
detector selectively for trills" — signal-machine now recommends replacing the
box-proposal detectors outright, its final ears find 225/240 trills at 28/h with no
fallback, and detection is shown ~2 dB from the physical limit, shifting the
bottleneck to naming and truth annotation. The acoustic ranker still beats
signal-machine naming on the *same* `june_a` tracks at IoU ≥ .30 (727 vs 652 at
10/h, padded), so that specific comparison is **not** superseded — it is untested on
the new pools. `PROPOSAL.md` strengthens the acoustic position into an architecture
and a frozen hybrid baseline; §13 shows its Stage-B segmentation, Stage-C encoder
and baseline-freeze must likewise be demoted pending retest against signal's final
pipeline (which has no partition step and already implements PU naming + atlas).

## Chronology: what "new progress" means here

The acoustic follow-up froze an early signal-machine scan (`PARTITION.md:3`,
`REPRODUCE.md:16`, `lines.py:10,51-54`): ear `june_a`, 6,000 training steps, narrow
width `(32,48,80,128,160)`, 10 h of unlabelled **June** noise (`D1_180626`), no
wake library, no voice-avoidance — 11,112 grouped April tracks.

Signal-machine then added, in order (ear recipes are stored in each `.pt`):

| Ear / pool | Recipe (from `artifacts/ears/*.pt` args) | Decoder / naming | April pool |
|---|---|---|---|
| `june_a` | 6,000 steps, narrow, 10 h June noise, no library | original decode, average-odds rank | 11,112 grouped tracks |
| `june_b` | 14,000 steps, wide `(40,64,104,160,208)`, 12 h June noise, wake library 932 contours (`libraries/june_a.npz`), `--avoid heard/june_a_on_june` | original decode | 11,108 (`results/heard_june_b.json`) |
| `june_b2` | same `june_b` weights re-heard (`artifacts/jobs/june_b2.json`: `hear.py ears/june_b.pt heard/june_b2`) | new decoder: detect high / trace low (`decode.py:_grow`, `faint=-3.0`); PU naming (`name.py:unlabelled`) | 11,066 raw → **10,661** after `settled()` (`results/heard_june_b2.json`) |
| `april_b` | 14,000 steps, wide, 12 h **April** noise (`D1_080426`, `D1_120426`), wake library 3,647 contours (`libraries/april_b.npz`), `--avoid heard/june_b` | same final decoder + PU naming, frozen for June (`june.py`) | 8,790 raw → 8,529 settled (`artifacts/heard/april_b/table.pkl`); **no committed `heard_april_b.json`** |

`wake.py` collects strong contours heard on real audio (no labels read) to season
the next round of synthetic dreams; `train.py:31-32,104-106` keeps previously heard
voices out of the noise pool so the ear is never taught a real call is noise. Neither
mechanism exists in the acoustic snapshot's description of its input.

---

## 1. The candidate pool is frozen at `june_a` — ceilings, counts and queues are [numbers stale]

Every downstream acoustic number derives from the 11,112 `june_a` tracks:
`lines.py:44` asserts `len(rows) == 11112`, `envelope.py:53` asserts
`set(range(11112))`, `REPRODUCE.md:36` recounts "161, 549, 923 and 932 matches",
`PARTITION.md:5` diagnoses on "11,112 grouped tracks". The current pools differ:

| Pool (April, 834 chirps / 240 trills) | Ear-alone IoU ≥ .30 at 2/10/50/h, ceiling | Ceiling "found" (§2) |
|---|---|---|
| `june_a` (acoustic input) | 161 / 549 / 923, ceiling **743 C + 189 T** (`results/heard_june_a.json`) | 754 C + 225 T |
| `june_b` | 137 / 521 / 924, ceiling 738 C + 193 T (`results/heard_june_b.json`) | 748 C + 223 T |
| `june_b2` (settled) | 144 / 536 / 951, ceiling **770 C + 193 T** (`results/heard_june_b2.json`) | **787 C + 228 T** |
| `april_b` (settled) | not published as a JSON — only June-exam cuts (`results/june_exam.json`) | — |

Consequences for acoustic text:

- `README.md:43-49` boundary table (whole 743/189 → padded 786/192 → troughs
  791/211 → conservative 791/215) and `PARTITION.md:13` ("raised the ceiling to
  791 chirps and 211 trills") are `june_a`-only numbers. On `june_b2` the unsplit
  ceiling already starts 27 chirps higher (770 vs 743).
- `README.md:30-35` comparison table rows "Signal-machine reported named score
  194/652/928" is the `june_a` *named-by-sound-and-company* arm
  (`results/heard_june_a.json`). The final signal-machine April arms are
  `june_b2`: named-by-sound 200/678/952 and named-by-sound-and-company
  **201/700/961** IoU at 2/10/50/h. The acoustic rows (whole 207/716/931, padded
  209/727/977, conservative+fallback 1,016 at 50/h) still lead on this IoU metric
  — see §6 — but the table must gain `june_b`/`june_b2`/`april_b` rows and say
  which ear each row uses.
- `RESCUE.md:3` "follows the 215/240 trill ceiling measured on the conservative
  partition" — that ceiling is superseded as a premise (see §5).

**[needs retest]** The partition experiment itself (trough cuts vs same-count equal
cuts, 16 ms pad / 64 ms minimum, 40% conservative rule — `partition.py`,
`README.md:14`) was only run on `june_a` tracks whose ends came from the old
decoder. `june_b2` tracks already have their ends followed outward through faint
cells (`decode.py:115-157`, `_grow`); padding may double-count. The same-count
equal-cut control logic **[still stands]** as method, but the effect size must be
remeasured on `june_b2` and `april_b` tracks before the policy recommendation is
carried over.

## 2. A second recall metric appeared: "found" (half-traversed) — IoU-only miss counts are [conclusion-changing]

Signal-machine's `evaluate.py:26-56` (`reach`/`found`) counts a reference as found
if a heard contour traverses at least half of it inside the annotated band
(±150 Hz slack), in addition to one-to-one IoU ≥ .30 matches. The annotator often
boxed only the loud stretches of one continuous call, so IoU calls those "misses"
although the call was heard (`../20261212_signal_machine/README.md:28`,
`learnings.md:22`).

- Ceilings: `june_a` IoU 743 C + 189 T vs found 754 C + 225 T; `june_b2` IoU
  770 C + 193 T vs found 787 C + 228 T (`results/heard_june_*.json`). The trill
  gap (+36/+35) is an annotation-boxing artefact, not unheard sound.
- The acoustic diagnosis (`README.md:9`, `learnings.md:3`): "Of 51 trills missed
  by the complete 11,112-track list, 34 shared 22 longer tracks" — signal-machine
  reports the same phenomenon as "37 of 51 'missed' trills lie under one longer
  contour" (`learnings.md:22`; count differs by ear/definition, `lines.py:91-102`
  classifies by coverage/length). Both wordings must be qualified: these trills
  are **IoU-missed, not undetected**. Under "found", `june_b2` unsplit already
  reaches 225/240 trills at 28/h (`results/strata_heard_june_b2_28.json`,
  named-by-sound-and-company) — more than the acoustic conservative partition's
  IoU ceiling of 215.
- June exam shows the same split: matched 108 C + 49 T vs found 115 C + 61 T
  (`results/june_exam.json`).
- The partition gains (troughs vs equal: +13 trills at identical count,
  +27 at IoU ≥ .50, `README.md:49`; pad: +43 chirps) are gains **under the
  historical IoU convention**. For science/reporting they are largely moot;
  for Raven-benchmark comparability they still count. Acoustic text that presents
  partition/fallback as recovering otherwise-missed calls (`README.md:14-15,81`)
  must be restated under both metrics.

## 3. Precision: "only 14.4% matched" can no longer be read as a precision problem — [conclusion-changing]

Acoustic headline (`README.md:3,60,63,71`): 7,031 transferred alerts, 1,010 temporal
matches, 6,021 unmatched (2,542 in files with no marked target, 2,451 distant,
764 near, 264 unused-eligible), Raven agreement 14.4%, "at 1,010 true matches,
>80% precision would allow at most 252 false alerts", and (`learnings.md:9`) "A
scrambled-noise control … cannot establish biological precision."

Signal-machine provides the missing evidence — with caveats the acoustic text must
carry if it cites it:

- **The reference is incomplete.** April 14 05:00 has no annotation and ~59 evenly
  spaced arch chirps (`../20261212_signal_machine/README.md:36`, `learnings.md:33`,
  `results/unannotated_bout_20260414_050000.png`); a random sample of "distant"
  alerts contained textbook unannotated chirps (`learnings.md:7`). Raven confirms
  only 57% of the top 1,233 signal-machine detections, while the audit says ~95%
  are calls (`README.md:36`).
- **Blind audits with hidden controls** (one AI reader, *not* a dugong expert —
  `README.md:29`): April `june_b2` named-by-sound-and-company queue, blind3:
  top 1,233 (10/h) **95% clear** (90% interval 91–98), top 2,467 (20/h) 84%,
  top 3,453 (28/h) 75% clear / 89% clear-or-possible
  (`results/blind3/precision.json`, drawn by `audit.py:33-59`). Controls: annotated
  23/25 clear, scrambled 2/35 clear (`README.md:29`). Earlier blind1: 17/24 sampled
  unannotated top-1,233 detections clear, 3 more human speech (`learnings.md:34`).
  A label-free rhythm estimate (similar voice within 10 s vs displaced times,
  `company.py`) implies 76% calls [62–100] in the top 1,233 — an upper estimate
  (`learnings.md:35`).
- **June audit:** 64% clear (58–71%) / 75% clear-or-possible at the frozen 923
  (`results/blind_june/precision.json`); most of the shortfall is speech during
  deployment/retrieval (see §4).
- **Raven-based ranking is saturated:** if ~1 in 8 unlabelled voices is a real
  call, a perfect classifier scores AUC ≈ 0.94 against Raven; the sound-only
  ranker is at 0.92 (`learnings.md:36`). Acoustic "Raven agreement" and F2 columns
  (`README.md:55-61`: archived .403, padded .681, transferred .446) therefore
  *understate* every detector, better ones more so, and differences at the top of
  the queue are compressed. They must be relabelled "agreement with incomplete
  Raven", not precision/F2 quality.

**What does not follow:** signal-machine audit percentages cannot be imported onto
the acoustic 7,031-alert queue. That queue is a different ear (`june_a`), ranker,
partition and fallback, at 57.0 alerts/h actual — well beyond the audited ≤28/h
range — and its candidates include opening-recording voices signal-machine discards
(§4). The honest update is: headline sentence becomes "only 14.4% matched a Raven
call; Raven is now known to miss many real calls, and audited signal-machine queues
at ≤28/h are 75–95% clear calls — the acoustic queue itself has not been audited."
The acoustic recommendation to spend expert time on high-volume families
(`README.md:81`) survives, but §9 below shows that test has now been done on
`june_b2`; the acoustic queue needs its own audit (signal's `audit.py draw/count`
is the template).

## 4. June qualification: reversed for `april_b`, still barred for `june_a` descendants — [conclusion-changing]

Acoustic statements to correct: `README.md:5` "June is therefore unsuitable for
independently qualifying this combination"; `PARTITION.md:3` "June no longer
provides independent qualification for any descendant of that model";
`PROTOCOL.md:3` "Keep June and other deployments outside this analysis."

Signal-machine's June exam (`june.py`, `results/june_frozen.json`,
`results/june_exam.json`): ear `april_b` trained on April noise only; naming/cuts
frozen and committed (hashes of ear, names model, June scores; cuts at April
10/24/40/h = 0.792 / −2.603 / −4.763) *before* June labels were read. Result at the
frozen April-24/h cut: **923 detections (11.2/h over 82.17 h), matched
108 C + 49 T, found 115/123 chirps (93%) + 61/63 trills (97%)**; the earlier
network needed 164,022 detections for similar recall. At the best 599: found
108 + 58. Two lessons transfer directly to acoustic §"Can a cutoff transfer?":

- **Fixed score, not fixed rate:** the same score gave 11.2/h in June vs 24/h in
  April (`learnings.md:51`). The acoustic finding "nominal 50/h thresholds
  actually emitted 57.0 alerts/h" (`README.md:63`) is the same phenomenon in the
  other direction — rates drift across deployments; carry score cuts and monitor
  the score/scrambled distribution per deployment.
- **Speech is the main June false alarm:** deployment took ~10 min and retrieval
  was recorded; dropping those stretches post hoc removes no annotated call and
  gives 80% clear (91% with possible) at 9.3/h (`results/june_posthoc.json`) —
  explicitly post hoc, to be confirmed on new recordings
  (`../20261212_signal_machine/README.md:14`).

**Ear-by-ear wording required.** June *is* independent qualification for the
`april_b` descendant (April-noise training, frozen protocol). It is *not* for
`june_a`/`june_b` descendants (June noise in training, `train.py:97`) and therefore
not yet for the acoustic partition+fallback combination, which sits on `june_a`
tracks. Rerunning the acoustic pipeline on `april_b` tracks today would be post hoc
with respect to June labels (already read for the exam) unless frozen anew;
signal-machine's own next step — "Both months are now used. Annotate a few fresh,
randomly chosen hours" (`README.md:84`) — is the clean qualification path. The
acoustic April bootstrap ranges (`README.md:70`: chirp 91.3–96.3%, trill
88.8–97.6% over 8 dates) remain April-only and are not widened by the June exam
(different ear).

**Opening-recording voices (pool hygiene).** Signal-machine's `name.py:settled`
drops the first 180 s of each deployment's first recording from training/scoring
pools: 384 voices in `june_a`, 408 in `june_b`, 405 in `june_b2`, 261 in `april_b`
(all unlabelled; counts from `artifacts/heard/*/table.pkl`). The acoustic snapshot
keeps them (`lines.py` imports raw `june_a/real` predictions, no settled trim):
**320 of the 7,031 transferred alerts** are in the first 180 s of the two April
deployments (238 + 82, counted in `results/transferred_alerts.tsv`). Any acoustic
queue comparison at fixed budget spends slots on voices the final pipeline excludes
a priori. June also shows 180 s is too short when deployment/retrieval speech lasts
~10 min — trim by field log (`README.md:91`), not a fixed skip.

## 5. Recommendation: "keep two event policies + old-detector trill fallback" vs "replace the box detectors" — [conclusion-changing]

Acoustic (`README.md:81`, `RESCUE.md:3-5`): padded whole tracks for a short review
list; conservative trough partition + local wide-overlay fallback (protect 20/h,
1-in-4 further slots for predicted trills) for sensitive searches.

Signal-machine (`../20261212_signal_machine/README.md:3`): "replace the box-proposal
detectors with this one." Evidence bearing on the fallback specifically:

- `april_b` alone (no fallback, no partition) found 61/63 June trills;
  `june_b2` named-by-sound-and-company found 225/240 April trills at 28/h
  (`results/strata_heard_june_b2_28.json`), IoU ceiling 193/240.
- The acoustic fallback's own accounting is marginal: at transferred thresholds
  it added a net **+1 chirp / +12 trills for 1,429 alerts** after rematching
  (`learnings.md:5`; gross backup hits 2 C + 23 T in `results/audit.json`),
  and +11 pooled at 50/h (1,005 → 1,016, `README.md:35,37`). Under the "found"
  metric most of that recovery is already counted without splitting (§2).
- The fallback pool is the archived wide overlay trained with unlabelled-as-negative
  and hard-negative heritage — exactly what signal-machine shows is unsafe (§6).

Update required: the fallback and the padded-vs-conservative two-policy preference
(10/h: padded 727 vs conservative 707 IoU; 50/h: 977 vs 1,005) must be demoted to
"retest on `june_b2`/`april_b` settled pools, under both IoU and found metrics,
with net-rematching and audited precision cost" — not carried as a recommendation.
Whether the acoustic ranker on new tracks still beats signal PU naming (it did on
`june_a`: §6) is the open experiment that decides this.

## 6. Naming/ranking: PU correction and hard-negative warning supersede the training premise — [conclusion-changing for retraining, numbers pending]

Acoustic rankers treat unlabelled candidates as negatives: overlay protocol
(`PROTOCOL.md:21,24`, positives scaled to 1/10 of unlabelled weight) and
`rank_lines.py:29-31` (`y = w > 0`, negatives weight 1). Signal-machine proves this
premise unsafe on unlabelled audio where the annotator misses calls at random —
ranking survives (odds scaled) but *mining* hard negatives concentrates weight on
exactly the unannotated calls and trained earlier models to reject real calls
(`learnings.md:8`, `README.md:41`).

Final signal naming (`name.py:1-9,85-117`): marks are positives, everything else
*unknown*; Elkan–Noto PU correction splits each unmarked voice into positive/
negative shares (`unlabelled()`), 6-bag HistGB, per-recording √marks weights so one
long bout cannot own the model, scored by models that never saw the held date
group. Reported gain: matched at 10/h 638 → 674 by sound alone, 667 → 697 with
neighbours (`learnings.md:47`). **Provenance gap to flag:** those two pairs appear
only in `learnings.md` prose, not in a committed `heard_*.json`; regenerate the
ablation JSON before citing as settled evidence.

Fairness note: on identical `june_a` tracks the acoustic ranker (2 fit groups +
separate calibration group, 31 partition features + neighbours) reaches 727 IoU at
10/h (padded) vs signal naming's 652 (company) — the acoustic disjoint-calibration
design is stricter for cutoff transfer. The superseded claim is not "our ranker
wins" but the *training premise* shared by both acoustic arms and the old fallback.
Head-to-head on `june_b2`/`april_b` with PU weighting is untested and is P1 work (§8).

Feature sets also diverged: signal `describe.py` rides the contour at 7 frequency
ratios (incl. harmonics 2×/3×/½×/1.5× and decoys 1.23×/0.81×) on *whitened* audio
with 1/instantaneous-noise weighting, yielding 32 features (`describe.NAMES`);
acoustic `envelope.py` single-ride demodulation on raw mono audio (sidebands
≈235–563 Hz, `README.md:13`) yields the partition `own()` 31 features
(`partition.py:98-120`). Acoustic envelope features are not drop-in replacements
for `describe.ride` outputs, and vice versa — snapshots must be regenerated per ear.

## 7. "Company" now means three different things — acoustic prose must disambiguate

1. **Raw 256-word dictionary pairs** (`DISCOVERY.md:9-11`): 50.57% partner-vs-displaced
   over 4,439,480 tiles. **[still stands]** — signal-machine does not overturn it;
   its company features operate on detected contours, not raw tiles.
2. **Archived-proposal neighbour overlay** (`DISCOVERY.md:45-54`): strict burden
   236,018 (local) → 39,669 (+alerts) → 30,073 (both) vs 33,742 (waveform displaced).
   **[numbers stale as general claims]** — these are specific to the 838,019-row
   archived narrow pool and do not transfer quantitatively to ear contours.
3. **Signal neighbour features on heard contours** (`table.py:18-44`: counts within
   2/10/60/600 s, alike-voice counts, gaps, beat): `june_a` @10/h IoU 647 → 652;
   `june_b2` @10/h 678 → 700 but trills 133 → 118 IoU (found 155 → 136), chirps
   545 → 582. Isolated calls (none within 10 s) found @10/h: 58/88 by sound vs
   42/88 with company; @28/h 82 vs 78 (`results/strata_heard_june_b2_*.json`,
   `learnings.md:49`). So "context mainly helped the weak tail" (`learnings.md:7`
   acoustic) needs the signal qualification: **neighbours help long pooled lists,
   hurt isolated calls on short lists**. The acoustic isolated counts at the
   transferred point (19/21 C, 38/40 T, `README.md:69`) use different denominators
   at 57/h and are not comparable.

Signal's `company.py` rhythm estimator (similar voice within 10 s, real vs
displaced) is a fourth use — estimating the unannotated-call share — not a ranker.

## 8. Few-shot, generality, foundation models, physical limits — acoustic §"What generalizes" is [conclusion-changing]

- **Few-shot naming works once detection is solved.** Acoustic centre-link test
  (`DISCOVERY.md:29-39`: 5 examples/class → duration 64.3% macro-recall beats
  contour clusters 50.1%, 3-class incl. 34 whistles) measures a harder, different
  task. Signal `few.py` ranks *already-heard* contours by shrinkage discriminant:
  `june_b2` 10+10 marks → 537 @10/h (mean, range 491–564), 30+30 → 582, all → 601
  (`results/few_heard_june_b2.json`); `june_a` 3+3 → 444, 10+10 → 533, 30+30 → 593
  (`learnings.md:28`). "Low confidence in a universal few-shot species classifier"
  (`README.md:77`) must be narrowed to centre-linked classification; few-shot
  *ranking* of detected contours is demonstrated, saturating ~30/type.
- **Dolphins (same weights, no retraining):** `june_b` ear at half speed matches
  1,823/2,089 humpback whistles in time+band (87%) vs 7% displaced
  (`results/dolphins_june_b.json`); whistle *types* from 10 examples/shape: 47%
  balanced accuracy cross-encounter (chance 17%), 61% all examples; label-free
  kinds AMI 0.23 vs annotator types (`results/dolphin_shapes_june_b.json`).
  Existence transfers; typing is useful for sorting, not unattended labelling.
  This answers acoustic's "reuse the physical front end and measure whether the
  gesture vocabulary transfers" — done, with those limits.
- **Perch 2.0:** embeddings rank 513–560 @10/h vs 647 for the 32 physical
  measurements; combined found-in-3,000 937 vs 918 (`README.md:68`,
  `learnings.md:29`; `perch.py`, ONNX venv untracked in `artifacts/`). Keep as
  second opinion; acoustic text never mentions it.
- **Physical limits:** injections in scrambled April noise at 5 false/h —
  ear finds half of chirps at E/σ² = 16.9 dB vs ~15 dB for a matched filter that
  knows the exact shape; trills 21.4 dB; hand tracker 18.2 dB chirps and never
  half of trills (`results/limits.json`, `learnings.md:40`). Longer/wider/
  wake-seasoned training (`june_b`) gained +0.3 dB chirps / +1.2 dB trills yet
  Raven agreement was unchanged (642 vs 647 @10/h; 967 vs 973 found @50/h,
  `learnings.md:41`). Implication the acoustic recommendation must absorb:
  further track/partition tweaks are unlikely to move Raven hits; gains now come
  from naming and better truth. (Note: limits were measured for `june_a`/`june_b`
  ears and the evidence tracker, not for an acoustic partition — an injection
  comparison of partition policies is still missing.)

## 9. The "untested next experiment" (atlas) has been done — on `june_b2`, [numbers stale]

Acoustic recommendation (`README.md:81`): "compare repeated contour families
across independent recordings against already identified non-target tones … an
untested next experiment", based on its 256-word→12-community atlas
(`DISCOVERY.md:9`, `results/atlas.tsv`) and 48-cluster contour catalogues
(`results/contour_catalog.tsv`, few-example 50.1%).

Signal `atlas.py` does exactly this on detected contours: Gaussian mixture (BIC
chooses k) over 16 weighted physical features of *settled, clear* `june_b2` calls
→ **24 kinds** (`results/atlas_heard_june_b2.tsv/.png`), e.g. kind 3: 230 calls,
149 marked chirps/1 trill; kind 13: 82 calls, 0 chirps/39 trills; kind 20: 49 calls
at ~1 kHz, 0 marked — flat machine lines among them. "Naming a kind once labels all
its members." Acoustic atlas/catalogue IDs (per-rotation, `june_a` lines) do not
map onto these kinds; the raw-dictionary atlas remains only as the negative-result
record of §7.1. The high-volume-family expert review acoustic proposes should now
be executed on the 24 signal kinds (and, for the acoustic queue, on its own
failures), starting with whole unannotated bouts (`README.md:83` signal).

## 10. Operating points and research gates — pass/fail statement must be rewritten — [conclusion-changing]

Acoustic gates (`PROTOCOL.md:11`): ≥473/140 with ≤1,344 unmatched (moderate) and
≥751/217 with <23,338 unmatched (strict); `README.md:63` "Each April research
target has a passing operating point." Signal goal (`README.md:20`): >90% recall
each type **and** >80% precision at one setting. Signal April (`june_b2`,
company, found + blind3 clear): 10/h → 71% C / 57% T, 95% clear; 20/h → 90% / 84%,
84% clear; 28/h → 93% / 94%, **75% clear** — "April comes within a few points and
does not reach it" (no single setting satisfies both; June post-hoc trim reaches
80% clear but is post hoc, §4).

So the acoustic passing-point claim is true only under Raven-unmatched gates with
no audited precision. At the acoustic transferred workload (57.0/h actual) clear-call
precision is unmeasured and, given the falling audited trend (blind3: 95% at
10/h → 75% at 28/h; the earlier blind2 list falls to 53% clear by 5,000),
will very likely be far below 80%. Rewrite: keep the gate
table for historical comparability, add audited-precision column (TBD by own audit),
and state the joint >90%/>80% goal is met nowhere yet.

New strata signal-machine reports that acoustic lacks (add to sensitivity):
@28/h found — above 8 kHz 34/47, faint-marked 85/106, April 9 58/78, isolated
78/88 with company (`results/strata_heard_june_b2_28.json`; sound-only faint
80/106). Acoustic date-removal/bootstrap (`README.md:70`) does not cover
frequency/amplitude strata.

## 11. Reproducibility statements — [numbers stale]

- `REPRODUCE.md:16,36-54` pins `june_a` (`lines.py` imports *current*
  `../20261212_signal_machine/calls.py` grouping at runtime; snapshot hashes in
  `results/line_inputs.json` protect the archived result, but rerunning `lines.py`
  against later signal-machine code/ears will not reproduce 11,112 or the
  161/549/923/932 recount). New pools need the same treatment per ear, ideally
  with `june_frozen.json`-style hash records (`hear.save` now also stores `core`
  intervals, `hear.py:33,44` — acoustic `lines.py:21-23` ignores `core` and
  recomputes start/end from grown frames; partition inputs change meaning).
- Missing committed artefacts on the signal side that acoustic updates would cite:
  April evaluation JSON for `april_b` (only `table.pkl` + June cuts exist) and the
  PU ablation JSON (§6). Close these before treating either as superseding evidence.
- Run order (`REPRODUCE.md:20-53`) predates final signal steps (train with
  `--library/--avoid/--width`, `hear.py`, `table.py`, `evaluate.py`, `atlas.py`,
  `audit.py`, `june.py freeze/test`, `find_calls.py run --ear ears/april_b.pt
  --keep 24|--score`, `job.py` memory-capped detached runs) and GPU/ONNX needs
  (Perch venv). CPU-only statement (`REPRODUCE.md:3`) applies to the acoustic
  computations, not to regenerating ears/tables.
- `PROPOSAL.md` was empty when this note was first written; it now contains a
  143-line architecture proposal (Stages A–E) that commits more strongly than the
  README to segmentation, a learned fingerprint encoder and a frozen hybrid
  baseline. Proposal-specific updates are collected in §13.

## 12. What still stands — do not retract

- Raw-dictionary pair-excess negative result and its controls (`DISCOVERY.md:11,25`);
  "similarity does not establish source identity" as applied to raw tiles.
- Same-count equal-cut control logic for partition physics (`PARTITION.md:7`) —
  internally valid on `june_a`; transfer unproven (§1), not refuted.
- Marginal-recovery-by-rematching accounting for any fallback (`learnings.md:5`
  acoustic) — the same discipline signal's found/IoU split enforces.
- Per-file quota failure (231 C / 149 T, `README.md:65`) and busy-hour argument —
  corroborated by June rate drift (§4).
- Background equalization negative result on archived pools (`BACKGROUND.md`,
  `DISCOVERY.md:54`) — stands for those pools; do not generalise to ear scores
  (signal's global frozen cut is the counterpoint, §4).
- Typed-recall and IoU ≥ .50 drops (`README.md:69`) as benchmark diagnostics —
  keep, alongside found/typed jointly.
- Acoustic ranker > signal naming on `june_a` IoU (727 vs 652 @10/h padded) —
  a real, unreplicated-on-new-pools result (§6).
- Proposal `PROPOSAL.md:119,133,101,139` already states annotations are incomplete
  and negative mining dangerous, demands controls beyond duration/pitch/density,
  retains an independent route for isolated calls, and hedges precision as
  "Raven-relative" — all corroborated by signal-machine (§§3, 6, 7).

## 13. Proposal-specific updates (`PROPOSAL.md`, Stages A–E and §§2–4)

`PROPOSAL.md` (143 lines) goes beyond the README: it commits to a full architecture
(mermaid, L13-26) with the acoustic segmentation as Stage B, a *learned* fingerprint
encoder as the next major investment (Stage C, L67), automatic family discovery
(Stage D), probabilistic encounter inference (Stage E), and retaining "the current
hybrid detector as the frozen baseline" (L143). Against final signal-machine:

- **Stage A (L30-47) — [needs qualification].** The oscillator equation is a fair
  sketch of the dream renderer, but final ears also use wake-seasoned real contours
  and voice-avoidance in noise training (§Chronology), and decode cell odds into
  contours by best-path linking (`decode.py`). The 87% dolphin figure (L47) carries
  no workload: at every-event threshold recall is 92.5% (1,932/2,089) at
  3,655 events/h, and 83% at the scrambled-10/h cut (`results/dolphins_june_b.json`);
  the 87% is time-and-band matching (`results/dolphin_shapes_june_b.json`). Existence
  transfers; the operating rate matters.
- **Stage B (L51-63) — [conclusion-changing].** "Use the contour demodulation and
  segmentation method I just implemented … already demonstrated measurable
  improvements" presents the `june_a` partition as a settled foundation component.
  Final signal pipeline (`find_calls.py:45-52`) has **no partition step**: group →
  `describe.ride` (whitened, 7 rides) → PU naming on whole contours, with the
  trace-low decoder and "found" metric handling joined trills (§§1–2). Segmentation
  must be demoted to a retest candidate on `june_b2`/`april_b`, not an architectural
  given. (Signal demodulation also differs from acoustic `envelope.py`: §6.)
- **Stage C (L65-81) — [needs incumbent baselines].** A learned fingerprint encoder
  trained on re-renderings of estimated trajectories is a genuinely untested idea —
  but the proposal omits the incumbents it must beat: signal's 32 demodulated
  physical measurements already rank 647 @10/h vs Perch 2.0 embeddings 513–560
  (combined 937 vs 918 found in 3,000), i.e. a learned/foundation representation was
  tested and *underperformed* the physical features (§8). L133's controls (beyond
  duration, pitch, calling density) are necessary but insufficient — add the 32
  demod features, PU score, atlas kinds and scrambled-rate controls. Calling
  rhythm/neighbour relations (L75) are already signal `near` naming features (§7),
  not fingerprint properties. Contrastive synthetic confusers (priority table,
  L128) largely exist in the dream renderer (bubble tones, bursts, steady lines);
  the confuser that actually dominates June false alarms — **human speech during
  deployment/retrieval** (§4) — is in neither the dream distractor set nor the
  proposal's list.
- **Stage D (L83-93) — [partly done already].** Automatic family discovery on
  detected contours exists: signal atlas GMM → 24 kinds on `june_b2`, naming a kind
  labels its members (§9). What remains genuinely open is what the proposal adds:
  clustering *learned fingerprints* (Stage C), an explicit unknown/reject category
  (atlas `kinds()` assigns every clear call to a kind), and cross-species generality.
  Dolphin label-free kinds agree only partly with annotator types (AMI 0.23,
  purity 0.65), so "discovered families = sources" needs that caveat. Fish/pulsed
  sounds (L87) are outside the tonal ear: clicks, pulses, grunts need their own
  dream renderer (`../20261212_signal_machine/README.md:79`).
- **Stage E (L95-101) — [needs retest as stated].** A separate probabilistic
  encounter-inference stage with competing source explanations is not what signal
  built: neighbour evidence is integrated discriminatively into the PU rank score
  (`table.py:setting`, `name.py:matrix`), quantified to help long lists and hurt
  isolated calls (§7). The proposal's retained independent route for isolated
  calls (L101) is exactly the right concern — but as an untested generative model,
  not an established stage. Pre-register the isolated-call cost control.
- **§2 progression table (L107-115) — [numbers stale].** "Signal machine with my
  segmentation 1,005 / hybrid 1,016 at 50/h" mixes ears, rankers and metrics: those
  are `june_a` tracks + acoustic partition ranker (+ archived fallback), IoU only.
  Final signal `june_b2` at 50/h: ear alone 951 IoU (1,003 found), named+company
  961 IoU (**1,013 found**) — comparable magnitude under a different metric, with no
  segmentation or fallback. The table also omits the June exam (93%/97% found at
  11/h, §4), the strongest qualification evidence, which postdates the proposal's
  base commit `5643d74` (PROPOSAL L1).
- **§3 priorities (L125-133) — [gaps].** All-zero-annotation priorities omit the
  experiments signal-machine concludes are now binding: (i) incumbent PU naming
  (built; encoder/kind discovery must beat it, not replace it implicitly);
  (ii) truth fixing — blind audit + expert review of unannotated detections,
  fresh unannotated hours (signal `README.md:83-84` "next" #1–2), versus the
  proposal's optional 20–40 cluster judgments (L131) which are the same idea at
  smaller scale and should be merged with the audit plan; (iii) June/fresh-recording
  frozen qualification and speech trimming (§4); (iv) strata/limits controls
  (>8 kHz, faint, April 9 — §10). The L133 control sentence is good and should be
  extended, not dropped.
- **§4 frozen baseline (L139-143) — [conclusion-changing].** "Retaining the current
  hybrid detector as the frozen baseline" would freeze the weakest ear (`june_a`),
  IoU-only reporting, opening-voice pool and contaminated-noise fallback (§§1–6).
  The baseline to freeze is signal's final pipeline (`find_calls.py` defaults:
  `april_b.pt` + PU `names/april.pkl`, June-frozen cuts in `june_frozen.json`,
  dual IoU/found reporting) — or acoustic-on-`april_b` *only if* the §8/P1 retest
  beats it under both metrics plus an audit. The L139 hedge "14.4% Raven-relative
  precision" is fairer than the README headline but still needs §3's audit context:
  many unmatched are real unannotated calls or deployment speech, not false alarms.

---

## Prioritised update checklist for revising the acoustic review

**P0 — conclusion-changing rewrites**
1. Headline precision sentence + operating table: relabel Raven agreement, add
   incompleteness/audit context with caveats (§3); rewrite gate pass/fail (§10).
2. June qualification, ear-by-ear (§4); add settled/opening-voice exclusion and
   field-log trim; replace 50/h-rate language with score-cut language.
3. Recommendation: demote two-policy + old-detector fallback to "retest" (§5);
   bottleneck statement becomes naming + truth, detection near physical limit (§8).
4. Add "found" metric beside IoU in every ceiling/miss/diagnosis sentence (§2).
5. Proposal (`PROPOSAL.md`): demote Stage-B segmentation from foundation to retest
   candidate; make Stage-C encoder beat incumbents (32 demod features, Perch, PU,
   atlas kinds) and name speech as a confuser class; replace "freeze current hybrid"
   with the signal final pipeline as baseline (§13).

**P1 — recompute on current pools**
5. Regenerate lines/envelopes per ear (`june_b2`, `april_b`, settled pools);
   rerun padded/trough/conservative/equal + fallback net-rematching under IoU
   *and* found; head-to-head acoustic ranker vs PU naming on a common pool.
6. Publish `heard_april_b.json` and the PU ablation JSON on the signal side.
7. Retrain ranker/fallback with PU weighting, no hard-negative mining (§6).

**P1/P2 — new evidence**
8. Blind-audit the acoustic (or superseding) queue, stratified by opening-180 s,
   file, atlas kind; annotate April 14 05:00 bout and fresh random hours (§3, §9).
9. Map acoustic contour clusters ↔ signal 24 kinds; add frequency/faint/April-9/
   isolated strata; injection-test partition vs whole tracks (§8, §10).

**P2 — document hygiene**
10. `README.md` table: add ear labels + `june_b`/`june_b2`/`april_b` rows (IoU+found);
    `DISCOVERY.md` few-shot framing (§8); `PROTOCOL.md:3`/`PARTITION.md:3` June sentences;
    `REPRODUCE.md` per-ear snapshots, hashes, GPU run order (§11);
    `learnings.md` bullets 1, 4, 7, 9 qualified per §§2–6.

## Appendix: file-by-file stale statements

| Acoustic file | Location | Status |
|---|---|---|
| `README.md` | L3 headline 94.2%/93.3% + 14.4% precision | Recall = IoU on `june_a`+fallback [§2]; precision reading superseded [§3] |
| `README.md` | L5 June unsuitable | Ear-specific; `april_b` qualified, acoustic combo not [§4] |
| `README.md` | L9, L49 miss/ceiling counts | `june_a` IoU-only; add found [§§1–2] |
| `README.md` | L25–37 comparison table | Missing `june_b/b2/april_b` rows; metric split needed [§1] |
| `README.md` | L55–65 operating points & gates | Raven agreement ≠ precision; gate pass ≠ joint goal [§§3,10] |
| `README.md` | L69–71 typed/isolated/specificity | Denominators/workload not comparable to signal strata [§§7,10] |
| `README.md` | L77 few-shot/generality | Narrowed by `few.py`, dolphins, Perch, limits [§8] |
| `README.md` | L81 recommendation + untested atlas test | Atlas done on `june_b2`; fallback demoted [§§5,9] |
| `PARTITION.md` | L3, L5, L13 | `june_a` freeze/diagnosis/ceiling [§§1,4] |
| `PROTOCOL.md` | L3 June outside; L21, L24 unlabelled-as-negative | June ear-by-ear [§4]; PU supersedes premise [§6] |
| `DISCOVERY.md` | L31–39 few-example table/conclusion | Different task from signal few-shot ranking [§8] |
| `DISCOVERY.md` | L45–56 company table/conclusion | Archived-pool numbers; three meanings of company [§7] |
| `BACKGROUND.md` | whole | Stands for archived pools [§12] |
| `RESCUE.md` | L3 premise, L5 fallback rule | 215 ceiling superseded; net gain marginal [§5] |
| `REPRODUCE.md` | L3, L16, L36–54 | `june_a` pin, CPU/run-order vs final GPU pipeline [§11] |
| `learnings.md` | bullets 1, 4, 7, 9 | Qualify per §§2, 4, 7, 3 respectively |
| `PROPOSAL.md` | L30–47 Stage A | Wake/avoid omitted; dolphin 87% without workload [§13] |
| `PROPOSAL.md` | L51–63 Stage B segmentation | Settled-component claim; final pipeline has no partition step [§13] |
| `PROPOSAL.md` | L65–81 Stage C encoder | Must beat 32 demod features / Perch / PU incumbents; speech confuser missing [§13] |
| `PROPOSAL.md` | L83–93 Stage D families | Atlas already done on physical features; unknown-category + pulsed/fish limits open [§13] |
| `PROPOSAL.md` | L95–101 Stage E encounters | Generative model untested; discriminative company already quantified [§13] |
| `PROPOSAL.md` | L107–115 progression table | Mixes ears/rankers/metrics; omits `june_b2` found 1,013 and June exam [§13] |
| `PROPOSAL.md` | L125–133 priorities | Omits PU incumbent, truth/audit, fresh qualification, speech trim [§13] |
| `PROPOSAL.md` | L139–143 frozen hybrid baseline | Freeze signal final pipeline instead, pending retest [§13] |

## Sources (signal-machine, relative to this folder)

`../20261212_signal_machine/README.md`, `learnings.md`,
`results/heard_june_a.json`, `results/heard_june_b.json`,
`results/heard_june_b2.json`, `results/june_exam.json`,
`results/june_frozen.json`, `results/june_posthoc.json`,
`results/blind1|blind2|blind3|blind_june/precision.json`,
`results/strata_heard_june_b2_10|28.json`, `results/few_heard_june_b2.json`,
`results/limits.json`, `results/dolphins_june_b.json`,
`results/dolphin_shapes_june_b.json`, `results/atlas_heard_june_b2.tsv`;
code: `decode.py` (`_grow`), `name.py` (`unlabelled`, `settled`, `held_out`),
`describe.py` (`ride`, `NAMES`), `table.py` (`setting`), `evaluate.py`
(`reach`, `found`), `company.py`, `few.py`, `atlas.py`, `limits.py`, `wake.py`,
`train.py`, `hear.py`, `june.py`, `june_audit.py`, `audit.py`, `find_calls.py`;
ear recipes in `artifacts/ears/*.pt`, job records in `artifacts/jobs/`.
