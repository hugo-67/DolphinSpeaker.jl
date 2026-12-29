# Dugong detector: plan

27 December 2026, updated on 28 December · Based on the [review](REVIEW.md) · [Progress](PROGRESS.md)

**All steps are done. The tool can now judge a new deployment by itself, and it needed no new annotation.** That was your decision of 27 December. Your marks and ratings stay useful as a fixed check that nothing breaks. No new rating round is planned.

| | Step | State |
|---|---|---|
| 1 | Version 2 of the tool | done |
| 2 | Listen to June | done: 61% real (54 to 67%) |
| 3 | First results | done, [below](#first-results) |
| 4 | Leave out groups of dolphins, without annotation | done |
| 5 | Name dolphins instead of dropping them, and bring back high dugongs | done on 28 December, part of version 2 |
| 6 | Teach with far more of what is not a dugong | done on 28 December, this is version 3 |
| 7 | Every deployment tests itself, without listening | done on 28 December, tried on all 22 deployments and trips on the drive |
| 8 | Train the hearing on the background of each new place | [not needed](#step-8-is-not-needed), decided on 28 December |

What happened when, and what I decided on the way, is in [PROGRESS.md](PROGRESS.md).

## What your verdicts decided

The rule fixed before you listened said: under 65% real, rate 59 more sounds before any more development. The result was 61%. You decided against more rating, because it is too much human work and methods without annotation carry over better to new places. So these checks take the place of ratings. None of them needs anybody's ears:

| Check | What it tells | Version 3 now |
|---|---|---|
| Places and trips without dugongs, by a model that never heard them | how often other animals, people and machines get in | Langkawi and Datai: 2 entries per hour, version 1 had 114. Trips with people talking: 49 per hour, before 627. Humpback dolphins: 1% of the sounds. Irrawaddy dolphins: 25% |
| A place that took no part in any choice, Perlis-Kedah | the same, on fresh material | 2.3 entries per hour. The strict list is empty |
| Recordings with every tone destroyed | how often noise alone gets in | none in 40 tries |
| Known calls added at set levels | how loud a call must be to be listed | better than version 1: of faint chirps in a run (12 dB) 74% are listed, before 64% |
| Known calls added among dolphins, fish and people | what it costs to tell them apart | of typical chirps, 81% are listed among dolphins, 84% among fish, 59% while people talk |
| Runs of known chirps moved up to 7 to 10 kHz | whether dugongs that call high are lost | 94% listed as dugongs |
| The page about a deployment, for all 22 deployments and trips on the drive | whether it says yes where dugongs live, and only there | yes at your site in all three deployments, at no place or trip without dugongs |
| The marks of April and June, as they are | that nothing broke | 93% and 92%, 93% and 97% found |

What they cannot tell is the share of real calls at a new place. Without listening, the honest answer is a range: between June (64%) and April (85%), if there are dugongs.

**The number of mistakes per hour is steadier than their share.** By your ratings it is 3 to 4 per hour at your site in all three deployments. At Langkawi and Datai it is 0.4 to 3.4, at Perlis-Kedah 2.3. So at a new place, take about 3 per hour off the default list. If nothing is left, the list does not show dugongs.

## How to use it now

- **For a new deployment**, start with `find_calls2.py report` and open the page. It says whether dugongs called, whether the tool would have heard them, and which recordings to look at first.
- **For a list to work with directly**, use `--setting clean`. In June it is 87% real and finds 71% of the marked chirps and 60% of the trills.
- **For counting**, give two numbers: `clean` for the calls that are nearly certain, `balanced` for all that are likely.
- **Where dolphins whistle**, look at the type "dolphin or dugong?" yourself. These are the sounds the tool cannot settle.

The [manual](../20261212_signal_machine/USAGE.md) has the commands.

## What helps next

No step of this plan is open. The next task has [its own plan](../../marine_sound/docs/PLAN.md). What helps most besides is recordings, not annotation:

1. **The next deployment at your site or a new one**, at least 20 hours, better 30. It is the only real test left. April chose the settings, June has been looked at, and the places without dugongs chose version 3.
2. **Irrawaddy dolphins.** On a trip the tool has never heard, about a quarter of their sounds, and half of the marked whistles, are listed as dugongs, and there are only 1.3 hours of them on the drive. The 392 whistles already marked there are the first case for the [training command](../../marine_sound/docs/PLAN.md), which is the next task. More trips would show whether it worked.
3. **Any other place without dugongs.** The tool gets better with each one. Teaching it again takes about an hour of computing and nobody's ears.

**Later: single low whistles.** At your site they are about 1% of the list. Neither pitch nor company tells them from trills. Dolphins also make clicks and burst pulses, and those near a whistle could give them away.

**Perlis-Kedah** is not used for teaching. The recordings give [no sign of dugongs](REVIEW.md#perlis-kedah-all-39-recordings). A file with the 59 most dugong-like sounds is ready for you to look at, and you decide what follows.

### Step 8 is not needed

It would have trained the hearing part on sound from each new place. It was to come only if calls had to be much louder there than at your site. They do not:

- **The tool hears as well elsewhere.** Of June's calls, added as loud as they were, it does not hear 3% at your site and 1 to 7% at the other places and trips.
- **Training on a place's own background gains nothing.** At your site I could test it, because two versions of the hearing part exist, one trained on April's background and one on June's. Each hears the other month as well as its own, within 0.2 dB ([table](data/own_ear.tsv)).
- **Where calls are lost, they were heard and then sorted out**, because people talk or dolphins whistle around them. New hearing would not bring them back.

The page measures this for every new deployment. If a place ever hides many more calls than your site does, it says so, and step 8 is worth another look.

## First results

Version 3 on all three deployments, corrected with your ratings of the same month. The minutes when people handled the recorder are left out.

| | Hours | Entries | Probably real (90% range) | Real calls per hour | Seconds of calling per hour |
|---|---:|---:|---:|---:|---:|
| 8 to 11 April | 60.7 | 1,106 | 910 (850 to 960) | 15 | 5.3 |
| 12 to 15 April | 62.6 | 1,642 | 1,390 (1,290 to 1,460) | 22 | 5.5 |
| 18 to 22 June | 82.2 | 714 | 440 (390 to 490) | 5 | 3.7 |

| Real calls per hour | 00h to 06h | 06h to 12h | 12h to 18h | 18h to 24h |
|---|---:|---:|---:|---:|
| 8 to 11 April | 39 | 8 | 8 | 5 |
| 12 to 15 April | 36 | 7 | 12 | 36 |
| 18 to 22 June | 9 | 0.2 | 2 | 10 |

- **Most calls come in a few bursts.** The five busiest recordings of each deployment hold about two thirds of its calls. An average per hour therefore rests on a handful of events.
- **Mornings are quiet in both months.** Between 07h and 12h there were 2 real calls per hour in April and 0.2 in June, against 24 and 7 at other times. The busiest hours were at night. Four or five days are too few to call that a daily rhythm.
- **June has far fewer calls than April, but only a third less calling.** The number of calls per hour is about 30% of April's, the seconds of calling about 70%, because a larger share of June's calls are trills.
- **13 April 17h counts with about 70 calls.** They are chirps at 7 to 10 kHz. If you decide they are dolphins, April has 70 calls less, and the afternoon of 12 to 15 April 7 per hour instead of 12.
- **The June number depends on your doubts.** 440 counts each unsure sound as half a call. If none is a call it is about 340, if all are about 540.

Full table: [first_results.tsv](data/first_results.tsv). Raven tables: `/media/spin/anas2/data_res/dolphin/marecet/drc/dugong_calls_20261228_v3/`.

![Calling diary](figures/calling_diary.png)

## Decided by you on 27 December

- **Trills.** One heard line is one call. A pause of up to half a second does not split it. Lines at unrelated pitches at the same time are different animals.
- **Whistles.** Sounds marked "Whistle" at your site are dolphins, apart from slips. Your recordings will contain dolphins.
- **Places.** Langkawi has no dugongs. At Perlis-Kedah dugongs were never annotated, so nobody can say. It is neither used for teaching nor counted as false alarms.
- **Annotation.** No more rating rounds.

## What to stop

- Splitting trills, shorter windows, two versions at once, larger networks, phase tests.
- New rankings judged on April's or June's marks. The marks cannot tell good lists apart any more.
- Drawing boxes or rating sounds as part of the plan.

## Working rules

1. **One scoreboard.** Every version reports the checks above.
2. **April and June are for checking that nothing broke**, not for proving that something is better.
3. **Every round ends in the tool or in a written "no".**
4. **Plain names in reports**, so that you can read them without a key.

## What could prove this plan wrong

- A new place has a sound that none of the others had. The tool says so if that sound repeats, but not if it is rare.
- A new place has many more mistakes per hour than the places seen so far. Then comparing with them misleads, and only looking at the best sounds helps.
- The rule behind the page's answer was chosen with all known places in view. Only a new deployment can confirm it.
