# Handoff: where the dugong work stands

**The next task is in [improvements/marine_sound](../../marine_sound/docs/PLAN.md): one command that trains the naming step without an LLM, first with humpback and Irrawaddy dolphins.** This folder stays as it is. How far the new work is stands in its [PROGRESS.md](../../marine_sound/docs/PROGRESS.md).

State on 28 December 2026, midday. No job is running. Read [PROGRESS.md](PROGRESS.md) and [PLAN.md](PLAN.md) first, [REVIEW.md](REVIEW.md) for the evidence, and the [map](../../../docs/dugong_research_map.md) for files.

## Done

- **All steps of the plan.** Step 7, one page per deployment without listening, is built and tried on all 22 deployments and trips on the drive. Step 8, training the hearing on each new place, is dropped with reasons ([PLAN.md](PLAN.md#step-8-is-not-needed)).
- **Version 3 of the tool is accepted** and is the default of `../20261212_signal_machine/find_calls2.py` (`weights/names_v3.npz`). Version 2 is still there with `--names weights/names_v2.npz`: taught again with today's code it is the same to the last digit, and its acceptance test passes. Only its "dolphin or dugong?" entries are fewer, because the rule for them became stricter.
- **Everything on the drive without dugongs is heard**: 138 recordings, 110 hours, in `artifacts/more/` (`scripts/more_places.py`). One pinger recording is stored twice on the drive and counts once. One humpback recording is a cut-out of another and was taught twice in version 3. `scripts/copies.py` finds such copies. Leave it out next time.
- **Most false dugongs are people talking, then fish** (pictures of random entries, `data/more_places.tsv`).
- **All tables, figures and documents are made with version 3**, and Perlis-Kedah is done: its strict list is empty, the default list has 2.3 entries per hour, as places without dugongs do.
- **The tool measures what sounds beside a line** (`../20261212_signal_machine/beside.py`): `comb` and `beside` of each line, `comb60` of the minute around it. Version 2 ignores them. Kept `heard/` files of version 2 lack them, so a model that needs them makes the tool listen again.

**New since the morning**, all asked for by Abel:

- `--device auto|cpu|cuda|mps`. `mps` is opt-in and was never run on a Mac, only imitated by forbidding 64-bit numbers on an NVIDIA card.
- The Raven tables keep the column `Type` here, so that everything in this folder agrees. `--label-column` changes it. The next tool, in its own folder, uses `Label` (decided by Abel).
- `audio_annotatorv2.html` in `util_many` reads both. It writes new annotations into `Notes`.
- A fresh clone in a new Python environment runs all three versions without network, graphics card, drive or home folder.

Abel wants a report in PROGRESS.md at each milestone. He pushes himself.

## Step 6, version 3: what the trials showed

All at the shortest April list with 90% of chirps and trills found, places judged by models that never heard them:

| | False dugongs in places never heard: all | people talking | Langkawi, Datai | Humpback | Irrawaddy | Added chirps among dolphins: dugong + either | among fish | faint chirps in runs, 12 dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Version 2 | 4,964 | 3,040 | 907 | 693 | 324 | 85 + 8% | 92 + 0% | 56% |
| All places taught, same measurements (F) | 3,241 | 2,113 | 485 | 377 | 266 | 81 + 10% | 89 + 0% | 65% |
| + `comb`, `beside` (G) | 3,026 | 2,000 | 386 | 371 | 269 | 80 + 12% | 89 + 0% | 65% |
| + `comb60` (B) | 2,317 | 1,381 | 286 | 377 | 273 | 75 + 16% | 85 + 1% | 63% |
| B, no company at all (N) | 3,949 | 1,661 | 433 | 1,725 | 130 | 89 + 4% | 87 + 6% | 76% |
| B, calls also taught among fish and people (D) | 4,363 | 2,468 | 1,183 | 442 | 270 | 77 + 15% | 93 + 0% | 65% |
| B, other sounds 10 times as heavy (Q) | 1,259 | 543 | 139 | 333 | 244 | 64 + 19% | **27** + 16% | 66% |
| Both together, balanced (X) | 1,881 | 1,025 | 255 | 366 | 235 | 80 + 12% | 90 + 1% | 65% |
| X, other sounds 3 times as heavy (X3) | 1,241 | 568 | 133 | 345 | 195 | 77 + 15% | 85 + 5% | 70% |
| **X, 6 times, copies doubled (X6e): chosen** | **1,208** | 458 | 108 | 451 | 191 | 81 + 11% | 86 + 5% | 68% |

X6e finds 768 + 216 April marks in 2,623 entries (86% real) and 115 + 60 June marks in 652 entries (65% real, version 2: 693 entries). Runs of chirps at 7 to 10 kHz: 94 + 3%. Scrambled sound: nothing. Among people talking only 57 + 22% of added chirps are listed (version 2: 89%), which I accept: that is the time when the recorder goes in or comes out.

**What follows from it**

- Numbers to remember: 80% of the marked calls have a `comb` below 2 dB and 95% of the chirps lie in minutes with a `comb60` below 1.7. People talking and fish choruses have 2 to 4.
- More places alone help little against voices. The new measurement halves the rest, and `comb60` is the strongest of the three.
- **Heavier other places alone make the model go by company**: dugongs calling during a fish chorus are lost. The check "among fish and people" (`among_dolphins.py`, parts 15 to 21) shows this, the old checks do not.
- Marked calls must also be taught among fish and voices, but only together with heavier other places. Otherwise the choruses come back.
- Teaching the copies one octave up three to four times as strongly (0.15 to 0.2) keeps runs of high chirps at 94% and wins back the half decibel for faint chirps.
- Estimating the unmarked calls without loudness does not help. Judging each sound without any company gives twice as many false entries.
- Irrawaddy dolphins: the date with 178 sounds improves from 57 to about 20 entries when the other date is taught, the reverse hardly works. The final model hears both.
- Quick mode (3 bags instead of 6, 400 sounds per recording instead of 800) gives the same picture in a third of the time.

**The recipe**: `scripts/recipe.py` (`VERSION3`) and `scripts/teach.py` (`GROUPS`, `everywhere`, `never_heard`). The final model as taught, with 6 bags and 800 sounds per recording, gives 1,320 false entries in `data/scorecard.tsv`. Trials ran from a frozen copy in the scratch folder (`v3/run4.py`, `v3/cards.py`, results in `v3/cards4.json`).

## Step 7, every deployment tests itself

`python find_calls2.py report RECORDINGS RESULTS` writes `RESULTS/report.html`. The pages of the three deployments of the dugong site and of Perlis-Kedah are on the drive, next to version 3's results.

**What it rests on**

- **Mistakes per hour are steadier than their share.** Default list: 3.1, 4.0 and 3.3 per hour in the three deployments of the dugong site by Abel's ratings, 0.4 to 3.4 at Langkawi and Datai by models that never heard the place, 2.3 at Perlis-Kedah.
- **The strict list (`clean`) decides.** 0.15 per hour at Langkawi and Datai, 9.6 and 2.7 at the dugong site, 0 at Perlis-Kedah. On dolphin and boat trips it is not strict (18 and 3 per hour), so recordings that belong to dolphins and minutes with people or fish do not count.
- **Which recordings belong to dolphins** (`report.whistled`, `data/dolphin_company.tsv`): those with half as many dolphin-like sounds (`dolphin` and "dolphin or dugong?") as strict entries or more, if there are ten of the first or three of the second. By models that never heard the place or date: of the 45 recordings of the dugong site with three or more strict entries, 44 have at most a third as many, mostly none. All 20 such recordings of dolphins have at least two thirds, mostly 10 to 200 times as many. The 45th is 13 April, 17h. Before, ten dolphins were enough to leave a recording out. That lost the busiest bout of April and gave a pinger trip a "perhaps".
- **The answer** (`report.answer`) counts stretches of about an hour with at least three strict entries (`report.stretches`: files as they are, longer ones cut, short ones in a row joined). None of 83 at places without dugongs, 10 of 98 in June, 34 of 148 in April. Three such stretches make it a yes, if they are also 5% of all. Other thresholds change little (`data/answer_rule.tsv`).
- **Why a share, and why hours**: none of 83 still allows 3.5% by chance, so in a deployment of two months a few would come up without dugongs. And three entries mean something else in a file of 24 hours than in one of 5 minutes. A made-up deployment showed this, all real ones are too short and alike. `answers.py` cuts every deployment into files of other lengths and checks that the answer stays.
- **Minutes with people or fish** (`beside.crowds`): at least ten sounds with a mean `comb` of 2 dB. At the dugong site these are the minutes in which people handled the recorder, and one minute in a thousand besides.
- **How long a deployment must be** (`data/how_long.tsv`): no stretch of 20 hours of the dugong site is without a sign, not even if a quarter of the strict list is dropped. Stretches of 10 hours are, in 13 to 18% of the cases. So a firm no needs 20 hours that count, a sure yes about 30.
- **Would dugongs have been heard** (`selftest.py`): June's marked calls (`weights/known_calls.npz`, 152 calls in 36 sequences, no sound) are added to 24 pieces of five minutes. At the dugong site itself 96% are listed, and Abel's marks gave 93 and 97%, so the test measures the right thing.

**What the 22 deployments and trips gave** (`scripts/answers.py`, `data/answers.tsv`)

- **Yes at the dugong site, and nowhere else.** Recordings with three strict entries: 10 of 98 in June, 22 of 73 and 17 of 76 in April. April was taught with, so only June is a test. By models that never saw the marks of the date, April has 34 of 148.
- **No sign of dugongs**: Langkawi 2021 and 2025, Perlis-Kedah. **No sign, too few hours**: Langkawi 2023, Datai 2024. **Cannot answer**: all 14 boat trips, because of dolphins or because they are too short. No "perhaps" anywhere.
- **Added calls that the ear does not hear**: 1 to 7% anywhere, 3% at the dugong site. So nothing is hidden by the background of other places, and an ear trained on the place itself hears no more (`data/own_ear.tsv`). This is why step 8 is dropped.
- **Added calls that are listed**: 90 to 97% at places without dugongs, 82 to 97% on dolphin trips, 77% on 24 May 2024, where people talk. The strict list holds 51 to 65% at places without dugongs and 66% at the dugong site. The page corrects its expected number of calls for that.
- **Noise alone**: five sounds in 36 hours, all on dolphin trips: faint remnants of very loud whistles.

**What the rebuild from an empty copy showed**

Done twice in a fresh clone without `data/` and `figures/`, with my results on the drive hidden, and with what was heard in all but four of the 138 recordings linked: at commit 9e63381, then with the newest scripts at commit 58616b4. The second kept what the first had heard, taught everything again, and also made the pages of all deployments, the comparison of the two ears and the search for copies. Both times `rebuild.py` ran to its end, and the acceptance test passes:

- **Identical to the last digit**: what is heard, versions 1 and 2, the added calls, and the call lists of the tool's own runs.
- **All 22 deployments and trips get the same answer**, whatever the length of the files. Of the dugong site's recordings 10 of 98 and 34 of 148 speak for dugongs, and none of 83 at places without dugongs, as before.
- **17 of the 29 tables and five of the six figures are the same file**, and so is the bank of June's calls. The other tables, and `compared.json`, rest on version 3 taught again, see the next point. In the calling diary some numbers differ by one to three.
- **Version 3 taught again gives the same results, but is not the same file.** `beside` in `artifacts/more/` had been joined from a first pass that kept spectra in half precision, up to 0.005 dB off. April 770 and 220 marks found instead of 772 and 220, June 115 and 61 as before, 1,362 instead of 1,320 false dugongs in places never heard. 1 to 6% of the entries change sides, all of them borderline. So `versions.py make 3` says "DIFFERENT" after a rebuild, and that is expected. The model in git is the reference.
- **`versions.py accept` now compares with the model that was made in the same folder**, and checks the tool's own tables with the tool's model. In this folder both are the same file.

**The first plan is finished.** What else could follow is in [PLAN.md](PLAN.md#what-helps-next), and it starts with recordings that only he can make.

## Waiting for Abel, nothing depends on it

| What | Where the answer comes from |
|---|---|
| What he makes of Perlis-Kedah | he looks at `best_sounds/` and decides. The recordings give no sign of dugongs. Never teach with this place |
| Are the high chirps of 13 April 17h dugongs or dolphins? | his message. The tool lists about 105 as dugongs with the remark "dolphins?". To the model that never saw that date, 30% of the sounds at 7 to 10 kHz look like dolphins, and 28% at 20h the same evening, where he rated 28 of 31 sounds as clear calls. Elsewhere 0 to 3%, known chirps moved up there 4% (`data/high_sounds.tsv`). So the two hours belong together, whatever they are |

`vetting/june_second_look.*` holds the 18 June sounds he was unsure about, with more around them. It was made before he decided against more rating. Do not ask for it. If he fills it in anyway, `scripts/vetting.py count` shows both results.

## Decided by Abel

- **No new annotation, no rating rounds.** Work with methods that need none. Existing marks and ratings are a fixed check.
- One heard line is one call. A pause of up to half a second does not split a trill. More than one animal can call at once, so lines at unrelated pitches stay apart.
- Dolphins stay in the output as their own type. What could be either is listed as "dolphin or dugong?".
- Sounds marked "Whistle" at the dugong site are dolphins, apart from slips. The other marks there are right.
- Langkawi has no dugongs. At Perlis-Kedah dugongs were never annotated, so missing labels prove nothing.

## How the tool is put together

| Part | Where |
|---|---|
| Joining lines into calls, machine tones | `one_call.py` in the tool's folder, checked by `test_rules.py` |
| Dugong, dolphin, either or neither | `who` in `name.py`. Listed is what reaches the setting as a dugong, or is more likely than not one of the two animals. `calls` in `find_calls2.py` names a call after its most dugong-like line |
| How high the sounds around a sound are, and the remark "dolphins?" | `around.py` in the tool's folder |
| How the naming model is taught | `scripts/recipe.py`, run by `scripts/teach.py run version3` for every date and group of places held out |
| Settings and chance in percent | `scripts/versions.py make 3 store`. Settings are heard lines per hour in April: 10, 28, 40 (`fixes.RATES`, per version). The two chance curves are fitted to the ratings of April and the verdicts of June |
| Measured numbers | `scripts/fixes.py`, with the tool's own sorting and joining |
| Best sounds, listening test | `rate.py`, used through `find_calls2.py best`, `test` and `count` |
| The page about a deployment | `report.py` and `selftest.py`, used through `find_calls2.py report`. What it compares with is made by `scripts/compared.py`, the bank of June's calls by `scripts/known_calls.py`, both with `store` to put them into `weights/`. `scripts/answers.py` makes the pages of all 22 deployments and trips on the drive, those without dugongs with models that never heard them |
| Whether an ear trained on a place's own background hears more there | `scripts/own_ear.py`. It does not |
| What sounds beside a line, and in the minute around it (version 3) | `beside.py` in the tool's folder. `beside_site.py` adds it to the lines of April and June, which were heard before it existed |
| All checks of a version at the same share of marks found | `scripts/scorecard.py` |
| Checks with added calls and scrambled sound | `scripts/added.py` and the four scripts that use it, with helpers from the tool's `selftest.py`. They hear once (`hear`, GPU, kept in `artifacts/added/`) and judge any model in seconds (`report`) |
| Self-check | `example.py` draws the sounds, no recording needed |

Measure the surroundings of a sound on the whole recording, before any minutes are cut. Otherwise the numbers differ from the tool's (the acceptance test caught this once).

Whole recordings of 50 minutes take 8 GB of GPU memory each. Run at most two of them side by side, or three scripts that work on 13-minute pieces. A self-test takes up to 5.5 GB. With `--minutes 5 --batch 1` the whole tool gets by with 1.7 GB. `--minutes 10 --batch 1`, as the manual said until 28 December, takes 2.3 GB and fails on a card of 2 GB. If the card is full, the tool skips a recording and says so, and `rebuild.py` goes on: read `artifacts/logs/` for `FAILED`.

**To teach with a new place without dugongs**, about an hour of computing: add its folder to `MORE` in `more_places.py`, its name to one of the `GROUPS` in `teach.py`, and also to `NO_TRIPS` there unless dolphins were followed. Then run `more_places.py heard 0/1 NAME`, `teach.py run version3`, `fixes.py`, `scorecard.py` and `versions.py make 3`, compare with the tables in `data/`, and store it as a new version, not over version 3.

Tried and not worth repeating: teaching with the ratings (no reliable gain), a rule that each sound must be believable alone (costs recall in April), the calling rate of the whole recording as a hint, joining at the pitch ratio 1.5 or 4 (no peak there, `data/ratios.tsv`), other kinds of models for the naming step (`data/learners.tsv`), dolphins as a class without the taught copies (dugongs among dolphins are lost), unmarked sounds of the dugong site counted partly as dolphins (the busy bout of 13 April 20h drifts to "dolphin").

## Rules from Abel

- No large files and no private data in git: recordings, clips, tables that name recordings, his answers. The `.gitignore` here denies everything not listed. `typical_sounds.png` and `calling_diary.png` are allowed exceptions.
- Files kept out of git must be reproducible: `scripts/rebuild.py` makes all of them except his answers. Add new outputs to it.
- Commit only this work, by explicit path. Do not push.

## Open, only if he asks

84 data files from earlier dugong folders that name recordings are on GitHub, some of them private: his ratings (`20261226_owner_audit/results/panels.tsv`, `changed90.tsv`), his verdicts of 14 April, the April marks (`references.tsv`, twice), detection lists and blind-test keys. `20261226_owner_audit/inputs/owner-20261218.json` holds the raw ratings. Some scripts read these files, so keep the local copies if they leave git.
