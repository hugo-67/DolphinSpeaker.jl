# marine-sound: user manual

`marine-sound` finds dugong calls and dolphin whistles in underwater recordings. It writes tables that you can open in Raven Pro. You type commands into a *terminal* (Windows: "PowerShell". Mac: "Terminal").

## 1. What it can do, and what it cannot

It finds dugong *chirps* (short calls) and *trills* (longer calls), and dolphin whistles. It can name two dolphins: humpback dolphin and Irrawaddy dolphin. It does this with a *model* (a file of learned rules), here version 4, `weights/names_v4.npz`.

Measured on trips and dates that the model had not learned from:

| What | Result |
|---|---|
| Irrawaddy whistles marked by people, listed as dugongs | 34% |
| Humpback whistles marked by people, not heard at all | one third |
| Dugong calls marked in June 2026, found at the default setting | chirps 94%, trills 96% |
| Listed calls that are real, default setting | April 2026: 85%. June 2026: 64% |

- **Look at the spectrograms before you believe a result**, above all where Irrawaddy dolphins live.
- It knows only these two dolphins. Another species gets one of their names, or `dolphin`.
- It cannot find clicks, barks or buzzes.
- It looks only at sound between 0.56 and 14 kHz.
- It cannot tell how far away dugongs can be heard, or whether there were silent dugongs.

## 2. Install

**Computers.** Windows, Linux, or a Mac with an Apple chip. **Macs with Intel processors cannot be used**, because a needed package (PyTorch) has no version for them. Windows computers with ARM processors cannot be used either.

**Step 1: install uv.** `uv` is a free program that fetches Python and the packages for you. Use the official installer ([instructions](https://docs.astral.sh/uv/getting-started/installation/)).

Windows (PowerShell):
```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
Mac or Linux:
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Then close the terminal and open a new one.

**Step 2: get the folder `marine_sound`.** Copy the whole folder from the owner, or from GitHub (repository DolphinSpeaker.jl, folder `improvements/marine_sound`). Check that the file `weights/names_v4.npz` is in it. If it is not, you have an old copy.

**Step 3: test.** Go into the folder and run `check`. Use your own folder path:

```
cd "C:\Tools\marine_sound"
uv run marine-sound check
```

The first command downloads Python and the packages. This needs internet. On Linux it is about 3 GB to download and 5 GB on disk. On Windows and Mac it is much smaller. `check` draws 20 artificial calls and looks for them. It ends with `OK. Everything works.`

**Where to run commands.** Run them inside the folder. Or run them from anywhere with `--project`:

```
uv run --project "C:\Tools\marine_sound" marine-sound check
```

**Speed.** On Linux an NVIDIA graphics card is used if there is one. On Windows the tool uses the processor, not the graphics card. It is slower but works. On a Mac, `--device mps` uses the Apple graphics chip. It is prepared but has never been tested.

## 3. Your first run

Start with a small folder of recordings. You give two folders: where the recordings are, and where the results go. Put paths in quotes. Do not end a path with `\`.

```
uv run marine-sound run "D:\Surveys\2027 January\recordings" "D:\Surveys\2027 January\results"
uv run marine-sound report "D:\Surveys\2027 January\recordings" "D:\Surveys\2027 January\results"
```

Mac or Linux:
```
uv run marine-sound run "/home/me/survey 2027/recordings" "/home/me/survey 2027/results"
```

Then open `report.html` in the results folder with your web browser.

- **Recordings are never changed.** Keep the results folder *outside* the recordings folder. Otherwise files that the tool makes are read as recordings on the next run.
- **Files:** `.wav` and `.flac`, in the folder and all its subfolders. You can also give one file instead of a folder.
- **Sample rate:** any. Sound is converted to 48 kHz. To cover the whole 0.56 to 14 kHz range, the recording needs at least 28 kHz.
- **Channel:** the first one. For another, add `--channel 2`.
- The tool keeps what it heard in `results/heard`. Running again is then fast. If you stop a run (Ctrl+C), type the same command again. It goes on where it stopped.
- If you replace a recording with another file of the same name, add `--again`.

## 4. The results

| File in the results folder | What it is |
|---|---|
| `<recording name>.Table.1.selections.txt` | Raven table, one per recording, in the same subfolders as the recordings |
| `calls.csv` | all listed sounds of all recordings |
| `summary.csv` | one line per recording |
| `heard/` | what was heard. Keep it |
| `report.html`, `selftest.npz` | made by `report` |
| `best_sounds/` | made by `best` |
| `traces.csv`, `shapes.csv` | made by `export`, or by `run --export` |

A new run overwrites the tables. To keep two settings side by side, use two results folders.

**Raven Pro.** Open the recording, then use Raven's command to open a selection table and choose the file with the same name.

**Labels**

| Label | Meaning |
|---|---|
| `chirp`, `trill` | a dugong call |
| `humpback dolphin`, `Irrawaddy dolphin` | a whistle of this dolphin |
| `dolphin` | a dolphin, but it cannot tell which |
| `dolphin or dugong?` | it cannot decide. Look yourself |

**Chance (%)** is how likely the sound is a dugong call. It is based on people's judgements of sounds from April and June 2026. It assumes that there are dugongs at your place. It exists only for `chirp` and `trill`. For other labels it is empty.

**Raven table columns:** `Selection`, `View`, `Channel`, `Begin Time (s)`, `End Time (s)`, `Low Freq (Hz)`, `High Freq (Hz)`, `Begin File`, `Label`, `Chance (%)`, `Notes` (empty, for you). The boxes are 0.01 s and 150 Hz wider than the sound on each side. `--label-column NAME` changes the name of the `Label` column.

**calls.csv**

| Column | Meaning |
|---|---|
| `file` | recording |
| `start_s`, `end_s` | time in seconds from the start of the file |
| `low_hz`, `high_hz` | lowest and highest pitch in Hz |
| `type` | the label |
| `chance` | percent, only for chirps and trills |
| `score` | the number behind the chance. Higher means more like a dugong |
| `lines` | how many heard pitch lines were joined into this call |

**summary.csv**

| Column | Meaning |
|---|---|
| `file`, `hours` | recording and its length |
| `chirps`, `trills` | number listed |
| `calls_per_hour` | dugong calls per hour |
| `real_calls_expected` | the chances added up: how many listed calls are probably real |
| `seconds_of_calling` | seconds with at least one dugong call |
| `dolphins` | all dolphin sounds, named or not |
| `Irrawaddy_dolphins`, `humpback_dolphins` | of these, the named ones |
| `dolphin_or_dugong` | number of undecided sounds |
| `minutes_with_people_or_fish` | minutes with people talking or fish singing together |
| `check` | remarks, see below |

| Remark in `check` | What it means, and what to do |
|---|---|
| `one repeating sound?` | 10 or more dugong calls, but almost all are believed only because similar sounds are near. Talk, boats, fish or animals can do this. Listen |
| `dolphins?` | many calls above 7 kHz. Dolphins whistle there too. Look |
| `people or fish?` | at least 3 minutes with people or fish. Trust the list less |
| `could not be read` | the file is damaged or empty, or the channel does not exist |

## 5. Settings

| Command | Use it when | Like a chance of about |
|---|---|---|
| `--setting clean` | you want few mistakes, for example to show that dugongs were there. It misses many calls | 82% |
| `--setting balanced` | normal use. This is the default | 37% |
| `--setting complete` | you do not want to miss calls, and will check the list yourself | 18% |
| `--chance 60` | you want your own limit, in percent. It replaces `--setting` | |

A change of setting takes seconds, because `heard` is reused. At `clean` fewer dolphin sounds are listed too.

A sound is listed as a dugong only if that is at least twice as likely as a dolphin. This holds for every setting. So in a recording with dolphins, or with people at the recorder, `complete` or a low `--chance` may add nothing.

To get an idea: in June 2026 the tool was given known dugong calls, as loud as the real ones. It listed 96% at the default and 63% at `clean`.

## 6. The report page

`report` answers: **were there dugongs, would the tool have heard them, and what else is there?** It has its own settings, so `--setting` and `--chance` do not apply. Nobody has listened for this page.

It needs at least one recording of about a minute (55 s) or longer. If `results` already holds tables from `run`, the report does not listen again. After you add recordings, run `run` first. If you used `--channel`, give it to `report` too.

**The answer box** at the top:

| Answer | Meaning |
|---|---|
| Dugongs very likely called here | at least 3 stretches of about an hour (and at least 5% of them) each hold 3 or more near-certain calls |
| Perhaps | some near-certain calls, too few to be sure. Look at the pictures |
| No sign of dugongs | at least 20 usable hours without a sign |
| No sign, but too few hours | 5 to 20 usable hours. Calls come in bursts |
| Cannot answer | under 5 hours, or dolphins whistle in most of the time |

Stretches with many dolphin-like sounds are not counted. If it adds that the tool hears badly here, an empty list proves little.

The rest of the page:

- **How many calls:** your place next to places without dugongs and two dugong sites.
- **When:** calls by day and hour. It appears only if file names contain date and time, such as `20270115_083000`, and there is enough data.
- **Would the tool have heard dugongs here?** Known June calls are added to your sound, at full loudness and fainter. The lines show the share found. It also says what is listed when all tones are destroyed (noise alone).
- **What else is heard:** people, fish, dolphins, undecided sounds.
- **Recordings to look at first**, **The most dugong-like sounds** (pictures), and **What this page cannot tell**.

## 7. `best`: a quick listen at a new place

After `run`:

```
uv run marine-sound best "RECORDINGS" "RESULTS"
```

It puts up to 59 of the most dugong-like sounds (at most 6 per recording) into `best_sounds/best_sounds.flac`, best first, with 3 seconds before and after each. A Raven table with the same name shows where each sound came from (`Recording`, `Time there (s)`). It takes `chirp`, `trill` and `dolphin or dugong?`.

Leave out recordings with words in their name, for example the one in which the recorder was put into the water:

```
uv run marine-sound best "RECORDINGS" "RESULTS" --without 20270115_0800
```

## 8. `export`: the trace of every call

The tables of `run` hold a box for each call. But the tool follows each sound as a line and knows its pitch every 5 ms. `export` writes these lines into tables that R, Excel or Python can open.

After `run`:

```
uv run marine-sound export "RESULTS"
```

Or let `run` do it at the end:

```
uv run marine-sound run "RECORDINGS" "RESULTS" --export
```

`export` needs only the results folder, not the recordings. Nothing is listened to again, so it takes seconds. If you ran with `--chance`, `--names` or `--channel`, give the same here. The tool finds out by itself whether it was `clean`, `balanced` or `complete`. It checks that it gets the same calls as in `calls.csv`, and stops if not. `calls.csv` stays as it is. A new export replaces the last one, so export again after a new `run`.

**`shapes.csv`: one row for each call.** Start here, for example to compare calls.

| Column | Meaning |
|---|---|
| `call` | number of the call, the same as the row in `calls.csv` (the first call is 1) |
| `file`, `selection` | recording, and the number of the call in its Raven table |
| `type`, `chance`, `score`, `start_s`, `end_s` | as in `calls.csv` |
| `length_s` | length in seconds |
| `start_hz`, `end_hz` | pitch at the start and at the end |
| `lowest_hz`, `highest_hz`, `middle_hz` | lowest, highest and median pitch |
| `highest_at` | where the highest pitch is: 0 at the start, 0.5 in the middle, 1 at the end |
| `bends` | how often the pitch turns from up to down or back, by at least 100 Hz. An arch has 1 |
| `steepest_rise_khz_s`, `steepest_fall_khz_s` | fastest rise and fall over 27 ms, in kHz per second |
| `loudness_db` | mean loudness along the line, in dB above the noise at that pitch |
| `second_harmonic_db` | loudness of the second harmonic against the call. Below about -20 there is hardly one |
| `lines` | how many lines were joined into this call |

**`traces.csv`: one row for each point of a line.** This is a long file: 82 hours of the dugong site gave 94,000 rows.

| Column | Meaning |
|---|---|
| `call`, `file`, `type` | as above |
| `line` | number of the line within the call. Most calls have one |
| `harmonic` | 1 if the line is a harmonic of the call, else 0 |
| `time_s` | time in seconds from the start of the recording |
| `pitch_hz` | pitch in Hz, in steps of 47 Hz |

To draw one call in R:

```r
t <- read.csv("RESULTS/traces.csv")
one <- subset(t, call == 5 & harmonic == 0)
plot(one$time_s, one$pitch_hz, type = "l", xlab = "s", ylab = "Hz")
```

The same in Python (needs pandas and matplotlib):

```python
import pandas as pd
t = pd.read_csv("RESULTS/traces.csv")
t[(t.call == 5) & (t.harmonic == 0)].plot("time_s", "pitch_hz")
```

**Before you measure with it**

- **Lengths are too long by about 30 ms, at most 60.** That was measured with 20 calls drawn by the computer. For a chirp of 0.1 s this is a lot. Compare calls with each other rather than with other tools.
- Ends of faint calls can be missing, and a line can jump at a loud snap. Look at a few calls in Raven first.
- In `shapes.csv` the lines are slightly smoothed. So the lowest and highest pitch can differ a little from `calls.csv`.
- A trill with gaps can be listed as several calls.
- Loudness is measured against the noise. It says nothing about how loud the animal was or how far away.
- Traces of sounds that were heard but not listed are not exported. They are in `RESULTS/heard`.

**The files in `RESULTS/heard`** hold everything that was heard, listed or not, one file for each recording. In Python:

```python
import numpy as np
z = np.load("RESULTS/heard/20270115_083000.ch1.npz")
time, pitch = z["frame"] * 256 / 48000, z["freq"]          # seconds, Hz
traces = [(time[a:b], pitch[a:b]) for a, b in zip(z["at"][:-1], z["at"][1:])]
```

| Entry | Meaning |
|---|---|
| `frame`, `freq`, `at` | the points of all lines, and where each line begins |
| `start`, `end`, `low`, `high` | the box of each line, in seconds and Hz |
| `x` | 32 measurements of each line, partly as logarithms |
| `beside`, `near` | what sounds beside it, and similar sounds nearby |

They do not hold the names, the score or which lines form one call, because those depend on the naming model and the setting. There are two scores in the tool: how surely there is a tone (part of `x`), and how much it is like a dugong (`score` in `calls.csv`).

## 9. Teaching a new place, trip or species

**The important rule:** teaching needs, for **every source** listed in `sources.toml`, either its recordings or what was already heard of them in `local/training`, plus the marks (`local/marks`) and judgements (`local/ratings`). `local/` is private and is not on GitHub. If you only have the GitHub folder, `train` stops with `... Is the drive connected?`, or, if the drive is there, with `no Raven table fits marks`. In the second case it has first listened to a source for some minutes. You can still use `run`, `report`, `best` and `export`. To teach, ask the owner for the `local` folder (or the drive).

### Make marks

In Raven, draw a box around each call and type what it is. The tool reads the first of these columns that has any text: `Label`, `Types of sound`, `Notes`, `Note`. Save the table as a text file. Keep Raven's columns `Begin Time (s)`, `End Time (s)`, `Low Freq (Hz)`, `High Freq (Hz)` and `Begin File`. Then make a folder in `local/marks` with the name of the trip, and copy the tables into it.

The list `[words]` in `sources.toml` says what texts mean. For example `chirp` and `trill` are dugong calls, `whistle` or `sweep` is a whistle of the dolphin that was followed, `boat` is ignored. A text with `?` or `possible` teaches nothing. A text that fits nowhere is left out. `train` prints how it understood each text. Read that.

### Add a source to `sources.toml`

Set `drive` near the top to the folder that holds the recordings, or give full paths. Use `/` in paths, also on Windows (`D:/Surveys/trip`). Add at the end.

A new trip with a dolphin it already knows:

```toml
[[source]]
name = "Irrawaddy 2027-01-15"
recordings = "D:/Surveys/irrawaddy_20270115"
species = "Irrawaddy dolphin"
unmarked = "not dugong"
marks = "local/marks/Irrawaddy 2027-01-15/*.txt"
group = "5"
```

A new species (add a second entry like this for the second trip, with another `group`):

```toml
[[source]]
name = "Bottlenose 2027-02-03"
recordings = "D:/Surveys/bottlenose_20270203"
species = "bottlenose dolphin"
unmarked = "not dugong"
marks = "local/marks/Bottlenose 2027-02-03/*.txt"
group = "6"
```

| Entry | Meaning |
|---|---|
| `name` | any name, different from the others, without `/ \ : * ? " < > \|` |
| `species` | the animal that was followed. Spell known ones exactly. Leave the line out if none |
| `unmarked` | what a sound without a mark may be. `"not dugong"` where no dugongs are. `"unknown"` only where dugongs live and are marked, with `species = "dugong"` |
| `marks` | your Raven tables. Leave out if nothing is marked |
| `group` | trips and recorders of the same days share one. The tests leave out one group at a time, so **each species needs marks in at least two groups** |
| `channel`, `files`, `without`, `column` | optional, see the top of `sources.toml` |

- A new species needs marks from at least two trips on different days.
- The word lists are made for dolphins (names ending in "dolphin"). For another animal, type the full species name as the text of the mark.
- **Never add a place where nobody knows whether dugongs live there.**

### Teach

```
uv run marine-sound train --trial
```

`--trial` teaches and tests but stores nothing. Without it, a model that passes is stored. It takes about 10 minutes on a 16-core computer, plus the time to listen to new recordings. Hearing all sources from nothing takes about an hour. Results are in `local/models/NAME` (NAME is the date and time, or `--name`).

**The checks.** Every place, trip and date is judged by a model that never learned from it. Each check asks whether the new model is as good as the one in use, allowing for chance: found calls, false dugongs, whistle names, and so on. A table `checks.tsv` shows `passed` as `yes` or `NO`.

- **All pass:** the model is stored as `weights/names_v5.npz` (the next number). All commands use it from then on. Nothing is ever replaced.
- **One fails:** `NOT STORED` and a list of failed checks. The model in use stays. Check your marks, groups and `unmarked`. A new species may get at most 5% of its marked whistles the name of another dolphin.

**Try a model that was not stored:**

```
uv run marine-sound run "RECORDINGS" "RESULTS" --names local/models/NAME/names.npz
```

**Go back** to an earlier model: add `--names weights/names_v3.npz` (or `names_v4.npz`). Version 3 does not name dolphin species, so it has no species columns. A relative path like this works only if you are inside the tool's folder.

**After you stored a new model**, run this once. It takes about half an hour and needs the same data:

```
uv run trials/spread.py
```

It measures how much the checks vary by chance. The next training needs these numbers.

## 10. When something goes wrong

| Message | What to do |
|---|---|
| `no .wav or .flac recordings in ...` | check the path and the quotes |
| `FAILED, LibsndfileError: ... Format not recognised` | the file is damaged or not audio. The others go on |
| `FAILED, ... no readable sound` | the file is empty or was cut off while recording |
| `... has 1 channel(s), channel 2 was asked for` | use the right `--channel` |
| `there is no calls.csv` / `nothing that was heard is kept` | run `run` first, with the same `--channel` |
| `all recordings are shorter than a minute` | too short for `report`. The tables of `run` are fine |
| `nothing is listed in ...` | `best` found nothing to copy |
| `... was not made with ...` | `export` needs the same `--names`, `--setting` or `--chance` as the run |
| `--device cuda: PyTorch finds no such device` | leave out `--device` |
| `not possible on the graphics card ...` | nothing to do. It goes on using the processor |
| `weights/... is damaged` | copy that file again |
| `NOT OK` from `check` | run it with `uv run`, inside the unchanged folder |
| `... Is the drive connected?` | `train` cannot find a source's recordings, see section 9 |
| `no Raven table fits marks` / `is no Raven table` / `has no column` | check the `marks` path and save the table as text with its headers |
| `say in unmarked ...` / `group is missing` / `belongs to 0 groups` | fix the entry in `sources.toml` |
| `... is there already. Choose another --name` | pick a new `--name` |

- **Interrupted run:** type the same command again.
- **Error log:** `local/error.log` in the tool's folder records files that could not be listened to. Send it with your question.
- **Never run `git clean -x` in this folder.** It deletes `local/`, and not all of it can be made again.

## 11. All commands and options

`uv run marine-sound --help` and `uv run marine-sound run --help` show this too.

| Command | Does |
|---|---|
| `check` | tests the installation |
| `run RECORDINGS RESULTS` | tables of calls |
| `report RECORDINGS RESULTS` | the report page |
| `best RECORDINGS RESULTS` | most dugong-like sounds in one file |
| `export RESULTS` | the trace of every call, and measurements of its shape |
| `train` | teaches a new model |

| Option | For | Meaning |
|---|---|---|
| `--setting clean\|balanced\|complete` | run, export | how strict |
| `--chance N` | run, export | own limit in percent |
| `--again` | run | listen again |
| `--export` | run | also write `traces.csv` and `shapes.csv` |
| `--channel N` | run, report, best, export | which channel, default 1 |
| `--label-column NAME` | run, report, best | name of the `Label` column |
| `--without NAME ...` | best | leave out recordings |
| `--names FILE` | run, report, export | another naming model |
| `--ear FILE` | run, report, train | another hearing model (the part that finds sounds) |
| `--minutes N` | run, report | how many minutes to work on at once. Normally not needed |
| `--device auto\|cpu\|cuda\|mps` | check, run, report, train | where to compute |
| `--trial` | train | never store |
| `--name NAME` | train | name of the folder in `local/models` |
| `--sources FILE` | train | another list of sources |
