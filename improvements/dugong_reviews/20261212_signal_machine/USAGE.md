# Find dugong calls in your recordings

Give it a folder of recordings. It gives back one Raven table per recording with every chirp and trill it found. Nothing leaves your computer.

## Set up, once

You need Python 3.10 or newer. Open a terminal in this folder and run:

```bash
pip install -r requirements.txt
python find_calls.py check
```

`check` runs a 32-second example and should end with `OK. Everything works.` An NVIDIA graphics card is used if there is one. A 50-minute recording then takes about 5 seconds. Without one it takes about 8 minutes.

## Find calls

```bash
python find_calls.py run  MY_RECORDINGS  MY_RESULTS
```

`MY_RECORDINGS` is a folder, searched with its subfolders, or a single `.wav` or `.flac` file. Any sample rate works. The calls lie between about 0.6 and 14 kHz, so use recordings made at 32 kHz or more.

`MY_RESULTS` then holds:

| File | What it is |
|---|---|
| `NAME.Table.1.selections.txt` | Raven table for `NAME.wav` or `NAME.flac` |
| `calls.csv` | all calls from all recordings in one list |
| `summary.csv` | chirps, trills and calls per hour for each recording |
| `heard/` | what the detector heard. Keep it: it makes the next run fast |

You can stop and start again at any time. Finished recordings are not repeated.

### Choose how careful it should be

```bash
python find_calls.py run  MY_RECORDINGS  MY_RESULTS  --setting clean
```

| Setting | When to use it | June test: calls found | Detections per hour |
|---|---|---|---:|
| `clean` | a short list that is almost all calls | 68% of chirps, 60% of trills | 3 |
| `balanced` (default) | normal use | 93% of chirps, 97% of trills | 11 |
| `complete` | missing a call is worse than checking extra ones | 95% of chirps, 98% of trills | 23 |

June was recorded two months after the calls the detector learned its names from. Changing the setting on the same results takes seconds, because it does not listen again. The `Score` column ranks the calls: sort by it and check the lowest ones first.

## Look at the result in Raven

1. Open the recording.
2. Choose *File > Open Selection Table* and pick the matching `.Table.1.selections.txt`.
3. Use a Hann window of 1024 samples with a hop of 256 at 48 kHz. For faint or steep chirps switch to 512, for trills to 2048. Faint calls are often clear in only one of them.

The `Notes` column is empty for your own remarks.

## What to expect

- **People are voices too.** Talking and handling noise while the recorder goes in or comes out of the water gives false calls. Skip those minutes, or delete them in the table.
- **One call can appear twice.** A strong harmonic at twice the frequency may be listed as its own call, and a chirp crossed by a loud click may be split in two. Merging them is planned.
- **A few faint calls are missed**, mostly weak chirps and calls above 8 kHz.
- **Only tonal calls.** It does not find clicks, pulses, barks or grunts.
- **Other tonal animals** such as dolphins are heard too, and their whistles can end up in the list. It has been tested on one site.

## Long runs

For many hours of sound, use the runner. It keeps going after you close the terminal, limits memory, and writes errors to `docs/error.log`. It needs Linux with systemd.

```bash
python job.py start my_run --memory 16 -- python find_calls.py run MY_RECORDINGS MY_RESULTS
python job.py list
```

## If something goes wrong

| What you see | What to do |
|---|---|
| `CUDA out of memory` | add `--minutes 10 --batch 1`. This needs under 2 GB. A few borderline calls may differ |
| the computer runs out of memory | add `--minutes 10` |
| a recording says `FAILED` | it is skipped and the rest goes on. Usually the file is empty or damaged |
| `weights/... is damaged` | run the `git checkout` command it prints |
| `NOT OK` from `check` | install the package versions noted in `requirements.txt` |
| results look odd on a stereo file | the first channel is used. Choose another with `--channel 2` |

## What is in `weights/`

| File | What it is |
|---|---|
| `ear_april.pt` | **the detector.** Trained on synthetic calls mixed into April background sound. No annotation was used |
| `names_april.npz` | **decides which voices are dugongs**, and chirp or trill. Learned from 1,041 annotated April calls |
| `ear_june.pt` | the same detector trained on June background sound. It gave the April results and the dolphin test |
| `contours_april.npz`, `contours_june.npz` | call shapes heard without labels, mixed into the synthetic calls. Needed only to train again |
| `SHA256SUMS` | checksums, verified by `check` |

How it works, how well, and where it is weak: [README.md](README.md). To train an ear on background sound from another place, see [`train.py`](train.py). No annotation is needed for that step.
