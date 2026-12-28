# Find dugong calls in your recordings

Give it a folder of recordings. It gives back one Raven table per recording with the chirps and trills it found, and a chance in percent for each. Dolphins are listed, too, as a type of their own. Nothing leaves your computer.

This is version 3, from 28 December 2026. Version 2 still works: add `--names weights/names_v2.npz` to `run`. For version 1 replace `find_calls2.py` by `find_calls.py`. [What changed](#what-changed)

## Set up, once

You need Python 3.10 or newer. Open a terminal in this folder and run:

```bash
pip install -r requirements.txt
python find_calls2.py check
```

`check` draws twenty calls with the computer, looks for them, and should end with `OK. Everything works.` An NVIDIA graphics card is used if there is one. A 50-minute recording then takes about 6 seconds. Without one it takes about 8 minutes. `--device cpu` or `--device cuda` chooses for you.

**On a Mac** the tool uses the processor. Apple's graphics chips are prepared but nobody has tested them yet. To try, run `python find_calls2.py check --device mps`. If that ends with `OK`, run one real recording with `--device mps --minutes 10` and once with `--device cpu`, into two results folders. Use `mps` only if both lists are nearly the same.

## Find calls

```bash
python find_calls2.py run "MY_RECORDINGS" "MY_RESULTS"
```

`MY_RECORDINGS` is a folder, searched with its subfolders, or a single `.wav` or `.flac` file. Recordings from different recorders can be mixed: everything is converted to 48 kHz first. Any sampling rate from 44.1 kHz up gives the same list. At 32 kHz about 6% of the calls are lost, and 16 kHz is too low. Keep the quotes if a name contains spaces.

`MY_RESULTS` then holds:

| File | What it is |
|---|---|
| `NAME.Table.1.selections.txt` | Raven table for `NAME.wav` or `NAME.flac` |
| `calls.csv` | all calls from all recordings in one list |
| `summary.csv` | per recording: chirps, trills, how many of them are probably real, seconds of calling, dolphins, sounds that could be either, minutes in which people talk or fish sing in chorus, and a remark such as "one repeating sound?" |
| `heard/` | what the detector heard. Keep it: it makes the next run fast |

You can stop and start again at any time. Finished recordings are not repeated. Use a new results folder for each set of recordings.

### The four types

| Type | Meaning | Counted as a dugong call |
|---|---|---|
| `chirp`, `trill` | a dugong call. Has a chance in percent | yes |
| `dolphin` | a dolphin is at least five times as likely as a dugong | no |
| `dolphin or dugong?` | one of the two, but the tool cannot tell which. Please look at these yourself | no |

### Choose how careful it should be

```bash
python find_calls2.py run "MY_RECORDINGS" "MY_RESULTS" --setting clean
```

| Setting | When to use it | Marked calls found in June | Listed per hour in June | Really calls: April / June |
|---|---|---|---:|---|
| `clean` | a short list to work with directly, and to see whether a new place has dugongs at all | 71% of chirps, 60% of trills | 3 | 98% / 87% |
| `balanced` (default) | normal use | 93% of chirps, 97% of trills | 9 | 85% / 64% |
| `complete` | missing a call is worse than checking extra ones | 94% of chirps, 97% of trills | 10 | not measured |

"Really calls" is by Abel's ear, and a sound he was unsure about counts half. `--chance 70` lists everything with a chance of at least 70% instead. Trying another setting on the same results takes seconds.

### What the chance means

It is the average of two months that Abel judged by ear. The same score meant more in April than in June: of the sounds with 80%, about 92% were real in April and about 68% in June. So use it to sort, and expect a new deployment to lie somewhere between the two. It also assumes that there are dugongs. Where there are none, every entry is a mistake, whatever its chance says.

For a count without any listening, give two numbers: `clean` for the calls that are nearly certain, `balanced` for all that are likely.

## One page about the whole deployment

```bash
python find_calls2.py report "MY_RECORDINGS" "MY_RESULTS"
```

Then open `MY_RESULTS/report.html` in a browser. Nobody has to listen. The page answers:

| Question | How the tool finds out |
|---|---|
| Did dugongs call here? | It counts the recordings with at least three sounds of the `clean` list. At places without dugongs there was none, at the dugong site one in ten in June and one in five in April |
| Would it have heard them? | It adds the marked calls of June 2026 to two hours of your recordings, spread over the whole deployment, as loud above the background as then, and fainter. Then it counts how many it lists |
| What does noise alone give? | It destroys every tone in the same pieces and listens again |
| What else is there? | Minutes in which people talk or fish sing in chorus, dolphins, and which recordings to look at first |
| What do the best sounds look like? | Pictures of the twelve most dugong-like ones |

It takes about two minutes with a graphics card and half an hour without. If the recordings have not been listened to yet, that is done first. What the test heard is kept in `selftest.npz`, so the page can be made again in seconds.

Its first line is one of these answers:

| The page says | When |
|---|---|
| Dugongs very likely called here | at least three recordings, and at least one in twenty, hold three or more sounds of the `clean` list each |
| Perhaps | there are fewer, but still more than at places without dugongs. Look at the pictures |
| No sign of dugongs | no more than at places without dugongs, in at least 20 hours that count |
| No sign of dugongs, but too few hours to be sure | the same, in 5 to 20 hours |
| Cannot answer | dolphins in most recordings, or less than 5 hours |

A recording means about an hour here. Longer files are cut into hours, short ones in a row are taken together. So it does not matter how long your files are.

I tried it on 22 deployments and trips. It says "very likely" for all three at the dugong site and for no place without dugongs ([results](../20261227_progress_review/REVIEW.md#a-page-about-each-deployment-without-listening)). A sound that none of these places had can still look like a dugong, and so can the low whistles of Irrawaddy dolphins. So look at the pictures before you believe a yes.

**Record at least 20 hours, better 30.** Calls come in bursts. At the dugong site no stretch of 20 hours was without a sign of dugongs, but about one in six stretches of 10 hours was. With fewer than 20 hours the page says that a no is not certain. Hours with many dolphins, and minutes with people or fish, do not count.

To compare by hand:

| Entries per hour | `clean` | `balanced` |
|---|---:|---:|
| Two places without dugongs, Langkawi and Datai, 82 hours. The tested model had never heard them | 0.15 | 2 |
| Dugong site, June 2026 | 3 | 9 |
| Dugong site, April 2026 | 10 | 22 |

### Listen to the best sounds

```bash
python find_calls2.py best "MY_RECORDINGS" "MY_RESULTS"
```

This puts the sounds most like a dugong into one file, best first, with a Raven table that names the recording, the type and the time of each. At most six come from one recording. Add `--without NAME` to leave a recording out, for example the one in which people put the recorder into the water.

## Optional: measure the share of real calls by ear, in about 20 minutes

```bash
python find_calls2.py test "MY_RECORDINGS" "MY_RESULTS"
```

This draws 52 random sounds from the list and 7 moments where nothing was heard. They come mixed in one sound file of about seven minutes with a Raven table, in `MY_RESULTS/listening_test/`. Write `chirp`, `trill`, `no` or `?` in the Notes column, save, and then:

```bash
python find_calls2.py count "MY_RESULTS"
```

It prints the share of real calls with its uncertainty. Do not open the key in that folder before you are done. If you saved the table under another name, add its path at the end.

## Look at the result in Raven

1. Open the recording.
2. Choose *File > Open Selection Table* and pick the matching `.Table.1.selections.txt`.
3. Use a Hann window of 1024 samples with a hop of 256 at 48 kHz. For faint or steep chirps switch to 512, for trills to 2048. Faint calls are often clear in only one of them.

The `Notes` column is empty for your own remarks.

The column `Type` holds `chirp`, `trill`, `dolphin` or `dolphin or dugong?`. Another name: add `--label-column Label` to `run`, `report` or `best`. With `--label-column Notes` the type goes into `Notes`, and there is no empty column. On a results folder that you already have, `run` writes the tables again in seconds, so save tables with remarks of your own somewhere else first.

`audio_annotatorv2.html` (repository `util_many`) reads these tables, too. It writes your own new annotations into `Notes`, not into `Type`. So read `Notes` in what it exports, and `Type` in what comes straight from the tool.

## How calls are counted

- **One heard line is one call.** Harmonics belong to their call.
- **A pause of up to half a second does not split a trill**, because snaps often mask part of it.
- **Two lines at different pitches at the same time are two animals.**

`seconds_of_calling` in `summary.csv` does not depend on these rules. Use it when you compare calling activity.

## What to expect

- **People talking are mostly recognised.** On trips where people talk near the recorder the default list holds about 50 false entries per hour, version 2 had 280. Leave those minutes out all the same. About four in ten dugong calls are missed while somebody talks.
- **Fish choruses, too.** They sound like stacks of closely spaced lines, dugongs make single ones. Of dugong calls added to a chorus, 84% of the chirps and 93% of the trills are still listed.
- **Read the warning at the end of a run.** It names recordings in which almost everything was listed only because similar sounds are near it. That was typical of people talking, machine tones and grunting fish.
- **Humpback dolphins are recognised.** On eight trips that the tool had never heard, 1% of the sounds were taken for dugongs and 4% listed as `dolphin or dugong?`.
- **Irrawaddy dolphins only partly.** They whistle low, as dugongs do. On a trip it had never heard, the tool takes about a quarter of their sounds, and half of their clear whistles, for dugong calls.
- **A steady machine tone can be listed as `dolphin`.** In June that happened on two mornings. Look at the pitch: whistles move, machines hardly do.
- **High calls.** Runs of dugong chirps at 7 to 10 kHz are listed as dugongs, 94% of them in a test. Higher up, about four in ten become `dolphin or dugong?`. When a recording has many high calls within ten minutes and the tool takes them for dugongs, it writes "dolphins?" into `summary.csv`. Please look at those yourself.
- **Single low whistles still get in.** Whistles at 2 to 3 kHz without company look like trills. At the dugong site they make up about 1% of the list.
- **Dugongs calling among dolphins are mostly kept.** In a test with added calls, 64 to 84% of typical chirps and 80 to 88% of typical trills were listed as dugongs while dolphins whistled around them, and most others as `dolphin or dugong?`.
- **Weak single calls are often left out**, even when they were heard. In a run of calls they are kept.
- **Only tonal calls.** It does not find clicks, pulses, barks or grunts.
- It has been tested on one site.

## Long runs

For many hours of sound, use the runner. It keeps going after you close the terminal, limits memory, and writes errors to `docs/error.log`. It needs Linux with systemd.

```bash
python job.py start my_run --memory 16 -- python find_calls2.py run "MY_RECORDINGS" "MY_RESULTS"
python job.py list
```

## If something goes wrong

| What you see | What to do |
|---|---|
| `CUDA out of memory` | add `--minutes 5 --batch 1` to the same command. It then needs under 2 GB of graphics memory instead of 8 GB. It finds as many of the marked calls, and 1 to 2% of the entries are different ones |
| the computer runs out of memory | add `--minutes 10` |
| a recording says `FAILED` | it is skipped and the rest goes on. Usually the file is empty or damaged |
| `weights/... is damaged` | run the `git checkout` command it prints |
| `NOT OK` from `check` | install the package versions noted in `requirements.txt` |
| results look odd on a stereo file | the first channel is used. Choose another with `--channel 2` |

## What changed

| | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| One call listed twice | about one entry in nine | joined into one entry | the same |
| Almost level machine tones | listed as trills | left out | the same |
| Dolphins | listed as chirps with a high score | named `dolphin`, or `dolphin or dugong?` if it cannot tell | the second only if one of the two is more likely than anything else |
| Learned what is not a dugong from | what nobody had marked | also 12 recordings from Langkawi and two dolphin trips | also 138 recordings from 18 places and trips |
| Voices of people, grunts of fish | often listed | often listed | recognised by the stack of lines they make |
| How sure is it | a raw score | a chance in percent | the same |
| Entries per hour at Langkawi and Datai, where there are no dugongs | 114 | 13 | 2 |
| June list | 923 entries, 60% real | 735 entries, 66% real | 720 entries, 64% real |
| Of these, while people handled the recorder. Not counted in the share | 157 | 107 | 9 |
| Faint chirps in a run, 12 dB above the background | 64% listed | 59% | 74% |
| Self-check | needs a recording that is not in git | draws its own calls | the same |

If you use results of version 2 again, version 3 listens to the recordings once more, because it needs a measurement that version 2 did not keep.

The hearing itself is the same. [How each step was measured](../20261227_progress_review/REVIEW.md)

## What is in `weights/`

| File | What it is |
|---|---|
| `ear_april.pt` | **the detector.** Trained on synthetic calls mixed into April background sound. No annotation was used |
| `names_v3.npz` | **decides which voices are dugongs** in version 3, chirp or trill, and the chance. Learned from 1,041 annotated April calls and 110 hours from places and trips without dugongs. No annotation of the latter was used |
| `known_calls.npz` | pitch and loudness of 152 marked calls of June 2026, for the test in the report. No sound, and no names of recordings |
| `compared.json` | what version 3 lists at the dugong site and at places without dugongs, for the report |
| `names_v2.npz` | the same as `names_v3.npz` for version 2, learned from the April calls, 12 recordings made at Langkawi, and two meetings with dolphins |
| `names_april.npz` | the same for version 1, learned from April only |
| `ear_june.pt` | the detector trained on June background sound. It gave the April results and the dolphin test in README.md |
| `contours_april.npz`, `contours_june.npz` | call shapes heard without labels, mixed into the synthetic calls. Needed only to train again |
| `SHA256SUMS` | checksums, verified by `check` |

How it works and where it is weak: [README.md](README.md). To train an ear on background sound from another place, see [`train.py`](train.py). No annotation is needed for that step.
