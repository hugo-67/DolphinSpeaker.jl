# Progress while you were away

Newest entry first. The steps are those of [PLAN.md](PLAN.md), the evidence is in [REVIEW.md](REVIEW.md).

## 28 December, midday: answers to your questions, and the next task

- **The tables here keep the column `Type`**, as all results so far. The next tool will use `Label`. `--label-column` changes the name, and your annotator reads both.
- **`--device`** chooses the processor or the graphics card. Apple's graphics (`mps`) still need a test on a Mac.
- **A correction: half of the marked Irrawaddy whistles are taken for dugongs** on a trip the tool has never heard, 193 of 392. My "quarter" counted all their sounds. The hearing part hears 91% of them, so only the naming has to learn.
- **Next: one training command without an LLM**, tried on these whistles and on humpback dolphins. It gets its own folder, `improvements/marine_sound`, with its [plan](../../marine_sound/docs/PLAN.md). Progress is reported there from now on.

## 28 December, 09:15: everything is done, and nothing is running

- **The second rebuild passes too.** It used the newest scripts and kept only what the first one had heard. The page gives the same answer for all 22 deployments and trips. 17 of 29 tables and five of six figures are the same file, and no conclusion changes.
- **A fresh copy of the repository works** without a graphics card: the self-check, all 77 rules, and a page made from recordings.
- **22 commits wait for your push**, plus the one with this entry. The largest file is 1.2 MB. There are no recordings and no tables that name recordings among them.

**When you are back**, three things are only yours to decide. Nothing waits for them:

1. **Look at the four pages** on the drive, listed [below](#28-december-0700-one-page-tells-whether-dugongs-called-without-anybody-listening). Are they what you need for a new deployment?
2. **Perlis-Kedah:** its page says "No sign of dugongs". Do you agree?
3. **13 April, 17h:** are the high chirps dugongs or dolphins?

I start nothing new until then.

## 28 December, 08:45: the last two checks

- **The rebuild from an empty copy ran to its end.** The acceptance test passes. 16 of 23 tables and five of six figures come out as the same file. The others rest on version 3, which differs a little when it is taught again, as written below. In the calling diary some numbers change by one to three.
- **A small graphics card needs other settings than the manual said.** `--minutes 10 --batch 1` fails on a card with 2 GB. The manual now says `--minutes 5 --batch 1`. That works with 1.7 GB, also for your busiest recordings. In the 57 recordings with marked calls it finds as many of them as the normal settings, and 1 to 2% of the entries are different ones.
- **A dead end is gone.** If memory ran out for every recording, `report` stopped, and stopped again after you had followed the manual. Now it listens again. It never replaces tables that hold anything.

**Decision:** I run the same rebuild once more with the newest scripts, because the pages of all deployments and the test of the hearing were written after the first one had started.

## 28 December, 08:30: the page passes all tests, and the plan is finished

**All steps of the plan are done.** For any new deployment, `python find_calls2.py report "MY_RECORDINGS" "MY_RESULTS"` writes one page that says whether dugongs called, without anybody listening.

I tried it on all 22 deployments and trips on the drive. Those without dugongs were judged by models that had never heard them:

| Where | What the page says |
|---|---|
| Your site, all three deployments | Dugongs very likely called here |
| Langkawi 2021 and 2025, Perlis-Kedah | No sign of dugongs |
| Langkawi 2023, Datai 2024 | No sign, but ten hours are too few to be sure |
| 14 boat trips, most of them after dolphins | Cannot answer: dolphins in most recordings, or too short |

- **It says yes only at your site**, and never "perhaps" anywhere else.
- **It would have found dugongs elsewhere.** Of June's calls, added to the recordings, it lists 90 to 97% at places without dugongs and 96% at your site.
- **Twenty hours make a firm "no"**, even if a quarter of the calls is lost. For a sure "yes" plan 30.

**There is no step 8.** It would have trained the hearing on the background of each new place. That gains nothing. The tool hears June's calls as well elsewhere as at your site. And of two versions of the hearing part, one trained on April's background and one on June's, each hears the other month as well as its own.

**Two faults of the page found and mended**

- **Long deployments and other file lengths.** All your recordings last about an hour, so no test could show this: in a deployment of two months, a few busy hours could have made a false "yes" by chance. Now it also needs one busy hour in twenty, and it counts hours, whether your files last a minute or a day.
- **Dolphins.** It used to ignore every recording with ten or more dolphin sounds. That lost your busiest bout of April. Now it looks at the share: where dugongs call, hardly anything else sounds like a dolphin. That separates your site from dolphin trips in 64 of 65 recordings. The odd one is 13 April, 17h.

**A hint about 13 April, 17h.** To a model that never saw that date, 30% of its high sounds look like dolphins, but so do 28% of those at 20h the same evening. There you rated 28 of 31 sounds as clear calls. Elsewhere it is 0 to 3%. So the two hours belong together: either the same dugongs called high, or dolphins were there both times.

**Rebuilt from an empty copy.** Everything that is heard, versions 1 and 2, and all call lists come out identical to the last digit. Version 3, taught again, finds the same marks within two and is right as often, but one borderline entry in thirty is another one. The model in git stays the reference.

**One recording counts twice.** Of the 138 recordings without dugongs, one is a cut-out of another, 32 minutes of a humpback trip. It changes no conclusion, and version 3 stays as it is. There is no other copy among all 425 recordings.

**The four pages on the drive are made again**, with the same answers and clearer sentences.

**What would help most now is recordings, not annotation:** the next deployment with at least 20 hours, and more trips with Irrawaddy dolphins. A quarter of their sounds are still taken for dugongs, and there are only 1.3 hours of them. See the [plan](PLAN.md#what-helps-next).

## 28 December, 07:00: one page tells whether dugongs called, without anybody listening

**Please open these four pages in a browser**, on the drive under `data_res/dolphin/marecet/`:

| Page | Its answer | Added dugong calls that the tool lists there |
|---|---|---:|
| `drc/dugong_calls_20261228_v3/D1_080426/report.html` | Dugongs very likely called here | 96% |
| `drc/dugong_calls_20261228_v3/D1_120426/report.html` | Dugongs very likely called here | 97% |
| `drc/dugong_calls_20261228_v3/D1_180626/report.html` | Dugongs very likely called here | 96% |
| `perlis/dugong_calls_20261228_v3/report.html` | No sign of dugongs | 91% |

For any other deployment: `python find_calls2.py report "MY_RECORDINGS" "MY_RESULTS"`, two minutes with the graphics card.

**How it can know that**

- It counts recordings with at least three sounds of the strict list. At places without dugongs there are none among 84, in June 10 of 98, in April 33 of 147.
- It adds the marked calls of June 2026 to your recordings and counts how many it finds. At your own site that gives 96%. Your marks had given 93 and 97%, so the test measures the right thing.
- It finds the minutes in which people talk or fish sing in chorus by itself. At your site these are the minutes when the recorder went in and came out.

**For planning the next deployment:** record at least 20 hours, better 30. At your site no stretch of 20 hours was without a sign of dugongs. Of the stretches of 10 hours, about one in six was.

**Still running:** the same page for all 18 places and trips without dugongs, each judged by a model that never heard it, and the complete rebuild from an empty copy. Langkawi 2021 and 2025 already say "No sign of dugongs", with 93 and 94% of added calls listed.

**Decided on the way:** recordings with ten or more dolphin sounds do not count for the answer, because whistles also get into the strict list. On a dolphin trip the page therefore says that it cannot tell.

## 28 December, 06:40: Perlis-Kedah gives no sign of dugongs, and all documents describe version 3

**Perlis-Kedah with version 3: the strict list is empty.** In 32 hours no sound reaches the setting `clean`. At your site that list has 10 entries per hour in April and 3 in June.

| Perlis-Kedah, 32 hours | Version 2 | Version 3 |
|---|---:|---:|
| Default list | 609 | 103 |
| of these in the first five minutes, when people talk | 298 | 30 |
| of these on 7 June, 23h | 102 | 0 |
| Strict list (`clean`) | 83, of these 72 in the first five minutes | **0** |

- What disappeared is a chorus of fish, and people. I looked at pictures of about 40 random sounds.
- What is left, 2.3 entries per hour, is what the tool also lists at Langkawi, where there are no dugongs.
- The tool is not deaf there: known calls added to those recordings are listed as often as at your site.
- One sound is worth a look: a regular double tone on 8 June at 14:16, ten seconds long. It is the first in `best_sounds/`.

Results: `data_res/dolphin/marecet/perlis/dugong_calls_20261228_v3/`. Version 2's folder is untouched.

**New and useful for every other place:** the number of mistakes per hour hardly changes from place to place, unlike their share. By your ratings it is 3 to 4 per hour at your site, and 0.4 to 3.4 where there are no dugongs. The `clean` list holds only one entry in seven hours at places without dugongs. So a new place can be judged by counting, without listening.

**In June version 3 is better than its 64% suggests.** While people handled the recorder, version 2 listed 107 sounds and version 3 lists 9. The share leaves those minutes out. In all, version 3 has about 260 mistakes in June, version 2 had 320 and version 1 had 460.

**A fault I leave in:** 26 of June's 33 "dolphins" are the hum of a machine on two mornings. It does not touch the dugong counts, and the manual says so.

[Manual](../20261212_signal_machine/USAGE.md), [review](REVIEW.md), [plan](PLAN.md) and the [map](../../../docs/dugong_research_map.md) are up to date, and all tables and figures are made with version 3.

**Next:** rebuilding everything from an empty copy as a test, and step 7: one command by which every deployment tests itself.

## 28 December, 06:20: version 3 is accepted, its documents follow

The tool was taught with all 138 recordings from places and trips without dugongs, and it now measures what sounds beside a line. In places it never heard it lists **1,320 false dugongs instead of 4,965**, at the same share of April's marks found.

| Condition | Version 2 | Version 3 |
|---|---:|---:|
| False dugongs, trips with people talking | 3,041 | **510** |
| Langkawi and Datai | 907 | **136** |
| Humpback dolphins | 693 | **475** |
| Irrawaddy dolphins | 324 | **199** |
| April marks found, default list | 91% of chirps, 91% of trills | 93%, 92% |
| June marks found, default list | 93%, 95% | 93%, 97% |
| Real entries in June, by your verdicts | 66% | 64% |
| Runs of chirps moved up to 7 to 10 kHz, listed as dugongs | 87% | 94% |
| Faint chirps in a run (12 dB) listed | 56% | 71%: the lost half decibel is back |
| Added chirps among whistling dolphins: dugong, "dolphin or dugong?" | 85%, 8% | 81%, 9% |
| Added chirps during fish choruses (new check) | 92% | 84% |
| Scrambled sound | nothing | nothing |
| The tool's own run gives the measured numbers | yes | yes |

**The price:** slightly fewer dugongs among dolphins and fish. While people talk next to the recorder, only about 60% of added calls are still listed (version 2: 89%). I accept that, because it is the time when the recorder goes in or comes out.

**Decided on the way, please object if you disagree**

- Heavier teaching with other places alone would have halved the false entries again, but the tool would then have missed most dugongs that call during a fish chorus. The new check showed it. So your marked calls are also taught in the company of fish and voices.
- "Dolphin or dugong?" is now used only if a sound is more likely than not one of the two. At your site that leaves 96 entries in April instead of 288. Six of the 192 that are gone were marked calls.
- A level tone is called a dolphin only if the tool is at least 80% sure. Otherwise the machine hum of 22 June, which you had rejected, came back as "dolphins".
- The default list takes 28 heard sounds per hour in April (version 2: 26), so that chirps and trills both stay clearly above 90%.
- Version 3 writes into new folders, `dugong_calls_20261228_v3`. Your version 2 results stay as they are.

**Next:** Perlis-Kedah with version 3 (the recordings are being listened to), all tables, the manual, review and plan, and one complete rebuild as a test.

## 28 December, 04:45: all recordings of the drive are heard, and most false dugongs are people

138 recordings from places and trips without dugongs, 110 hours, are ready for teaching version 3. Version 2 on them, mostly material it never heard:

| Where | Hours | Listed as dugongs | What they are |
|---|---:|---:|---|
| Two trips with net alarms (pingers) near dolphins | 8.8 | 3,016 | people talking on the boat |
| Porpoise trips and "no animals" | 2.5 | 161 | people talking |
| Langkawi and Datai | 82.2 | 715 | about 40% people putting the recorder in, most others fish |
| Irrawaddy dolphins | 1.3 | 336 | their whistles |
| Humpback dolphins, eight dates | 15.3 | 580 | whistles, and people talking |

I looked at pictures of random entries. Voices show as stacks of lines 100 to 400 Hz apart. The Langkawi choruses are short grunts of fish, also with closely spaced lines. Dugongs and dolphins make single lines.

**Decided:** the tool gets one more measurement, "what sounds beside the line at the same moment". Teaching with the new recordings alone halved the false entries at Langkawi, but left most voices in, because nothing the tool measured so far describes a voice. No annotation is needed for this. In a first test 57% of the voices and 30 to 37% of the fish are above 95% of your marked calls.

One pinger recording is stored twice (H8 and H9, 24 May 2024, 14:01:43). I count it once.

## 28 December, 04:15: version 2 is finished (step 5)

Dolphins are now listed as a type of their own, sounds that could be either as "dolphin or dugong?", and runs of high calls are back. Your four conditions are met:

| Condition | Result |
|---|---|
| Runs of high chirps listed again, about 80% or more | 87 to 89% as dugongs at 7 to 10 kHz, 95 to 96% together with "dolphin or dugong?" |
| April and June marks found above 90% | April 91% of chirps and 91% of trills, June 93% and 95% |
| False entries in places it never heard near 650 | 536 (27 December: 483, version 1: 9,496) |
| The tool's own run gives the measured numbers | accepted: April 760 chirps and 218 trills, June 115 and 60, the same both ways |

| Also repeated | Result |
|---|---|
| Scrambled sound | nothing listed in 40 tries |
| Dugongs among whistling dolphins | better: 75 to 88% of typical chirps and 87 to 93% of trills listed as dugongs, before about 60 and 80% |
| Loudness | slightly worse: faint chirps must be about half a decibel louder. Trills the same |

**Refreshed in place** on the drive, under `data_res/dolphin/marecet/`: `drc/dugong_calls_20261227_v2/` and `perlis/dugong_calls_20261227_v2/` with its `best_sounds/`. You had not changed anything there.

**Worth knowing**

- At Langkawi, where there are no dugongs, the default list still has about 12 entries per hour in recordings it has mostly never heard (version 1: 155). About 40% of them are people putting the recorder into the water, most others low sounds in the night, probably fish. This is what the next version is for.
- Irrawaddy dolphins are taken for dugongs: 336 of 791 sounds on two trips.
- 13 April, 17h: about 110 sounds, most of them at 7 to 10 kHz, are now listed as dugongs, with the remark "dolphins?". Only your ear can settle it.

**Decided on the way, please object if you disagree**

- A sound is a dugong call if a dugong is at least twice as likely as a dolphin, a dolphin if that is at least five times as likely, and "dolphin or dugong?" in between.
- Only chirps and trills count as dugong calls, in all totals.
- The default list is slightly longer, 26 instead of 24 heard sounds per hour in April. Otherwise trills would have fallen to 88%.

## 28 December, 03:45: the tested fix was not good enough

I built the fix as tested (arm "both") and checked it before putting it into the tool. It does list runs of high chirps again. But three faults showed up that the test had not covered:

| Fault | How it showed |
|---|---|
| The finished model still dropped the high chirps of 13 April, 17h | A model that never saw that date lists 119 sounds there, the finished one 18. The recipe first estimates which unmarked sounds are calls, and that estimate still worked the old way |
| Dugongs among dolphins were called dolphins | Only 40 to 45% of the added calls it heard were listed as dugongs, against 55 to 75% on 27 December |
| Dolphins recorded with a HydroMoth were dropped, not named | Everything from Langkawi was taught as "nothing", also the recording with dolphins |

All three have the same cause: the model judged a sound mostly by its company. The cure needs no annotation. Marked calls are also taught an octave higher and with dolphins around them, and whistles are also taught one at a time.

**New material found on the drive**, never used before: dolphin trips on eight dates, about 14 hours. They are a fresh test.
