# What could be a real breakthrough, without more recordings or annotation?

29 December 2026, after the trial with vision transformers. **None of these ideas has been tested.** What is known and what is a guess is marked.

**Why not simply a better network?** The trial showed that networks are not what holds us back ([notebook](vit_trial.ipynb), section 15). A breakthrough has to come from information that is already in the recordings and not used yet.

| | Idea | Best for | Order |
|---|---|---|---|
| 1 | Make faint sounds from loud ones | precision in June | **first** |
| 2 | Judge whole bouts, not single calls | faint calls | third |
| 3 | Teach the whole tool with artificial recordings | new places, new recorders | second, the largest |
| 4 | Count without knowing which calls are real | "when and how much do they call?" | any time, small |

## 1. Make faint sounds from loud ones

**The problem.** June's unmarked sounds are so faint that the owner was unsure about a third of them. So nobody can teach or test a model on them.

**The idea.** For loud sounds we know the truth. Make them as faint as those of June, and we have thousands of faint examples with a known truth, without anyone listening. Use them to teach, and before that to measure **how good any method can get at this loudness**.

**What speaks for it.** Known: 319 of 1,245 measured marked calls are 12 dB or more above the noise, most others 6 to 12 dB (`../../trials/model_card_loud.py`). Known: `marine_sound.selftest` already adds June's calls fainter and fainter, but only to see whether they are heard and listed. New would be the wrong sounds, made fainter in the same way.

**First test**
1. Real side: marked April calls of 12 dB and more. Wrong side: loud sounds that are surely no calls, from places without dugongs, and April sounds that the owner judged "no call".
2. Lay both over the same background of the dugong site, in steps of 3 dB down to June's level. Both in the same water, otherwise a model learns the water. Do it with sound, not with pictures.
3. Let our hearing part hear them, and ask version 4 and a model that was taught with such sounds: real or wrong? Held out by date. June teaches nothing.
4. The result is a curve: how well can they be told apart at each loudness?

**Stop if** the best method is close to today's level at June's loudness (AUC about 0.66, precision about 65%). Then June cannot be made better by any model, and that is a finding, too. **Go on if** it is clearly higher, and test on the 52 verdicts of June.

**Risks.** A weakened sound may differ from one that is far away: high pitches fade more, echoes are added. There may be too few loud wrong sounds of the site itself.

## 2. Judge whole bouts, not single calls

**The idea.** Chirps come in regular runs. Ten faint chirps, none of them convincing, can together be sure. Lay the pieces of sound at the expected times and pitches on top of each other, and judge the run.

**What speaks for it.** Known: about every 0.5 s in the bout of 11 April and 0.7 s on 14 April, and 60% of the unmarked sounds near the top of the list had a similar one within 10 s, by chance it would be 6% (`../../../dugong_reviews/20261212_signal_machine/DEVELOPMENT.md`, section 3). Calculated: adding up ten equal calls brings up to 10 dB, less if they vary.

**What speaks against it.** Version 4 already counts neighbours. Earlier attempts to use them more gained little (`20261213_contour_identity`, `20261212_acoustic_company`). None of them added up the sound itself, as far as I know.

**First test.** Take loud runs of April, make them fainter as in no. 1, and see at which loudness a run is still found by single calls, and by adding up. **Stop if** adding up gains less than 3 dB.

**Risk.** Chirps change from one to the next, then little is gained. Shrimp and machines can be regular, too.

## 3. Teach the whole tool with artificial recordings

**The idea.** The hearing part learned from artificial calls in real sea noise. Teach naming in the same way: real shapes of calls and whistles, at any loudness, in the water of any place and recorder, next to voices, fish, snaps and dolphins. One network could then go from sound to name.

**What speaks for it.** Known: artificial calls were the largest step of the whole project. Among April's best 1,233 sounds were 384 marked calls before and 700 after (`../../../../docs/dugong_research_map.md`). Known from this trial: with swapped water the photo ViT recognises 84% instead of 36% of the dugong calls in other water. And it would repair two known faults of the hearing part: very loud sounds, and whistles above 14 kHz.

**First test.** Repeat the training `swapped` of `tune.py` with real sound instead of pictures, with loudness drawn at random from 6 to 40 dB. Then the swap test and all questions of `evaluate.py`. **Stop if** dugong calls in other water stay below the 95% of our 34 measurements.

**Risk.** Large. It will probably not help June by itself, because it does not say what the wrong sounds of the site are.

## 4. Count without knowing which calls are real

**The idea.** If the number of mistakes per hour is always the same, then real calls = listed calls minus expected mistakes. For questions about when and how much dugongs call, 65% precision matters much less then.

**What speaks for it.** Known: version 4 makes 3.1 mistakes per hour at the dugong site in April and in June, at 86 and 65% precision. At places without dugongs it is 1.3.

**First test.** Without listening: mistakes per hour by day and by hour of April, from the owner's verdicts, with intervals. **Stop if** they change more than twofold from day to day.

**Risk.** Two months are thin evidence. The rate may depend on boats, weather and the time of day. It gives numbers, not single calls. Proposal 11 of `../../proposals/20261229_next_moves.md` goes in the same direction.

## Rules that this trial taught

- **Write down what you expect, and when you will stop, and commit it before opening results.**
- **Test every new model with dugong calls in other water** (`moved` in `crops.py`, `new_water` in `evaluate.py`). Dates that were left out are not enough, because all calls come from one site.
- Repeat a surprising result with other random numbers before believing it.
