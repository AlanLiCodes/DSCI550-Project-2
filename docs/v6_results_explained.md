# What our v6 run found, in plain English

This explains the `outputs/v6` run on Alan's Mac (finished Dec 4, 2026; took 44 minutes).

## The task in one line

Each test window is 15 minutes of underwater sound. We guess what share of its energy comes from a ship the organisers added: 0 means no added ship, 1 means it is all ship. The score is **1 minus the typical error**, so 1.0 is perfect and higher is better.

## How we can grade ourselves without answers

Zindi never tells us the right answers. So we make practice windows where we *do* know the answer: we take a real background recording and add a real ship recording at a volume we choose.

We set aside 5,000 of these practice windows, built from days and ships the models never trained on. Grading the models on them is our **held-out score**.

## Which model did best

| Model | What it does, simply | Held-out score |
|---|---|---|
| **Per-cell CNN** | A small neural network that guesses the ship share in every minute and frequency band, then adds them up | **0.853** |
| CNN + gradient boosting, averaged | The two models' guesses averaged together | 0.846 |
| Random forest | Many decision trees on 82 summary numbers per window | 0.827 |
| Gradient boosting | Decision trees built one after another, each fixing the last | 0.826 |
| Ridge | One weighted formula (straight-line model) | 0.823 |
| Constant | Always guess the same number | 0.766 |
| Excess-energy baseline | Treats the quietest minutes as background, the rest as ship | 0.574 |

**Takeaways**

- The CNN is clearly best. Its guesses are off by about 0.10 on a typical window. The score counts big misses extra, which is why it is 0.853 and not 0.90.
- Averaging the CNN with another model made it *worse*, so we submit the CNN alone.
- The textbook baseline does worse than always guessing the same number. Ocean noise changes so much within 15 minutes that "the quietest minutes" are not a reliable background.

## Where the CNN does well and badly

**By station:** every station scores between 0.83 and 0.87, so no station is a problem. Bird Island is the weakest (0.834). Riy Banks shows 0.93, but that is from only 9 windows, so ignore it.

**By ship type:** tugs, cargo ships, fishing boats, tankers and the rest all score between 0.85 and 0.89. No type is much harder than the others.

**By how loud the added ship is:** the model plays it safe and pulls its guesses toward the middle.

| True ship share | Practice windows | What the CNN does |
|---|---|---|
| 0 (no ship added) | 1,043 | Guesses about 0.09: too high |
| 0 to 0.1 | 1,664 | 0.05 too high |
| 0.1 to 0.3 | 917 | About right |
| 0.3 to 0.5 | 555 | 0.10 too low |
| 0.5 to 0.7 | 593 | 0.16 too low |
| 0.7 to 0.9 | 228 | 0.20 too low |

So it over-guesses quiet or missing ships and under-guesses loud ones. This is normal for a model that is unsure, because a middle guess limits how badly it can miss.

## Compared with our best leaderboard submission (0.7835)

This run follows the same recipe as the submission that scored 0.7835, with one difference: that file's final model trained on 40,000 practice windows, and this run used 25,000, the default in the README command.

| | This run | The 0.7835 submission |
|---|---|---|
| Average guess | 0.169 | 0.159 |
| Middle guess (median) | 0.107 | 0.101 |
| Windows guessed above 0.2 | 32% | 31% |

The two sets of guesses agree closely: a correlation of 0.945, and they differ by 0.03 per window on average. This run guesses a little higher on 60% of windows. Its leaderboard score should be near 0.78, but we can't know until it is submitted.

**Why our own score (0.853) is higher than the leaderboard (about 0.78):** our practice windows are built with our own recipe, and the organisers built the real test windows with theirs, which we only partly know. Our practice windows are easier than the real ones. Closing that gap matters more than changing the model.

**Why the slides say 0.872 and this run says 0.853:** the slides' number came from training on 40,000 practice windows. To get closer to that, add `--n-train 35000` to the run command (it will take longer).

## Small notes

- **Neighbouring days:** the model's errors on back-to-back days are slightly linked here (correlations from −0.19 to 0.15). That is more than the earlier run behind Yi Sheng's answer about the one-day buffer (0.02 and −0.03), so she should know the newer numbers if asked.
- **Memory figure:** `run_summary.json` says the run peaked at about 2.16 million "MB". That is a units bug on Mac; the real figure is about 2.1 GB.

## Words used above

- **Practice window (mixture):** a real background recording with a real ship recording added at a known volume, so we know the right answer.
- **Held-out:** graded only on practice windows from days and ships the model never trained on.
- **Score:** 1 minus the root-mean-square error, the competition's metric. RMSE is an average error that punishes big misses more than small ones.
- **CNN:** convolutional neural network, a model that looks for patterns across neighbouring minutes and frequency bands.
