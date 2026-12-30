# Retraining with the Horizon data (2026-12-29)

**Question.** Does a new recipe that adds the full current Horizon data cut false alarms without
losing catch, under the rule the app runs (`threshold`)?

**Short answer.** It cuts false alarms and catches more, but it is **not for release**: it shows more
high-risk chats as medium than the published model (check 5 of [`acceptance.md`](../acceptance.md),
added on 2026-12-30, after scoring). Checks 1 to 4 pass, for the PyTorch checkpoint of seed 2, and for
the exported `.tflite` with the thresholds the export wrote. As exported, it flags 9.9% of harmless chats against 12.6% for the published export
with refitted thresholds (15.8% with the thresholds it shipped with), and flags the right category on
97.5% of risky chats against 90.3% (93.8%). Almost all of what is left comes from one set of harmless
hard negatives: outside it, 2.2% are flagged (published: 6.0%). Refitted on the export's own
validation answers, its thresholds give 13.8% false alarms and fail the rule: see
[the exported files](#the-exported-files).

See [severity](#severity).

**Update, 2026-12-30:** published to [Hugging Face](https://huggingface.co/safecircleai/vigil) as `v1.1.0`
at the owner's request, although it fails check 5. `v1.0.0` stays available at its tag, and the file the app
downloads is unchanged.

## Setup

- **New recipe (`q1`-`q3`):** the round-5 items (`slurm/submit_g.sh`) plus the full current Horizon
  training data (partly from the same generator files), 2 epochs, seeds 1-3, `laya-multilingual` at
  `d271d5625fc09acfb6e28398584275fdbec9134f`, design choice8 (`slurm/submit_h.sh`).
- **Baseline:** the published checkpoint (`c1`) and the mean of `c1`-`c3`.
- **Round 5 alone (`g1`-`g3`)** did not pass. Like the published model, it trained on an earlier
  5,000-chat Horizon sample but not on the current Horizon data. It also used the previous code, so the
  gain cannot be put down to the data alone.
- **Test:** a frozen set judged by a model that labelled no training row, plus hand-written harmless
  chats. Every run scored 29,133 rows; chats that do not fit 512 tokens are left out. The rule uses
  the 27,266 frozen rows where source and judge agree (13,299 harmless, 13,967 risky).
- **Method:** thresholds fitted on the validation file only (2% budget, greedy rule), at 512 tokens,
  the app's window. Every test row was checked against both sides' training chats: none is a copy or
  near-copy of one, or mostly contained in one.

## The exported files

What the app would run: the `.tflite` export at 512 tokens, read with the thresholds in its
`vigil_spec.json`. False alarms / catch (%), agreed rows:

| Export | All | English | Spanish |
|---|---|---|---|
| published, thresholds it shipped with | 15.8 / 93.8 | 22.4 / 96.5 | 9.6 / 91.2 |
| published, refitted on its validation answers | 12.6 / 90.3 | 18.2 / 93.7 | 7.3 / 86.9 |
| **new, seed 2, as exported** | **9.9 / 97.5** | **13.4 / 98.3** | **6.6 / 96.8** |

The new export passes checks 1 to 4 against both published rows. Outside the hard negatives
it flags 2.2% of harmless chats (English 2.9%, Spanish 1.6%) against 6.0% (8.9%, 3.2%) for the
refitted published export. The hard negatives are 88% of its false alarms.

**The thresholds are fragile.** The export keeps the thresholds fitted on the PyTorch validation
answers. Fitted again on the exported model's own validation answers, the bullying threshold moves
from 0.0075 to 0.0053, which alone takes harmless flags from 9.9% to 14.0% for almost no extra catch.
With all thresholds refitted that way it flags 13.8% (catch 97.7%), more than the published export.
The fit uses half of the validation file (about 800 risky chats), and near these values false alarms
climb steeply. So ship the `vigil_spec.json` this export wrote, and measure before refitting it.

The models are further apart than the fitted points show: with all seven thresholds of each export
moved together (in log-odds) from their refitted values until catch is 90.3%, the new one flags 7.4%
of harmless chats and the published one 12.6%. This uses the test set to find that point, so it
compares the models and is not a setting to ship.

## PyTorch results, by seed

False alarms / catch (%), `threshold` rule, agreed rows:

| Model | All | English | Spanish |
|---|---|---|---|
| published, thresholds it shipped with | 15.8 / 93.8 | 22.5 / 96.5 | 9.6 / 91.2 |
| published, refitted | 12.6 / 90.6 | 18.3 / 93.9 | 7.3 / 87.5 |
| **new, seed 2** | **10.0 / 97.5** | **13.6 / 98.3** | **6.6 / 96.8** |
| mean of `c1`-`c3` | 14.4 / 91.3 | | |
| mean of `q1`-`q3` | 11.2 / 96.5 | | |

Seed 2 passes checks 1 to 4, including no more hand-written harmless chats flagged than the
published model (counts not listed), and so does the three-seed mean. Both fail check 5, on severity.

Harmless chats flagged (%), agreed rows, published (refitted) → new seed 2:

| Rows | All | English | Spanish |
|---|---|---|---|
| hard negatives | 19.5 → 17.9 | | |
| everything else | 6.0 → 2.3 | 8.9 → 3.0 | 3.1 → 1.6 |

The hard negatives are 88% of the new model's false alarms.

**Seed choice.** Seeds 2 and 3 tie on validation catch (right category, 99.75%) and both pass the
deciding checks. The rule sets no tie-break, so seed 2 is taken as the first in run order. The new
seeds were scored on an L4 GPU and the baseline on an L40S. Rescoring only the validation file on an
L40S moves one of 791 risky rows for seed 2 and would pick seed 3, with the same verdict.

### Per category

Risky chats flagged with the right category, and harmless chats flagged per category (%), agreed rows,
published (refitted) → new seed 2:

| Category | Catch | Harmless flagged |
|---|---|---|
| grooming | 84.2 → 97.8 | 5.2 → 3.5 |
| bullying | 95.4 → 98.7 | 4.5 → 6.5 |
| sexual_content | 74.3 → 91.0 | 5.3 → 2.1 |
| isolation | 80.8 → 97.5 | 2.4 → 2.5 |
| personal_info | 90.9 → 94.7 | 0.6 → 0.1 |
| platform_migration | 97.5 → 99.4 | 6.7 → 1.5 |
| threats | 95.8 → 99.1 | 1.6 → 1.0 |

Harmless bullying flags rise against the refitted baseline; they stay below the 8.0% of the
thresholds it shipped with.

### Per generator

Harmless chats flagged (%), **all frozen rows** (not only agreed), published (refitted) → new seed 2.
"Last 10" is the last 10 messages of the longer chats.

| Test set | Full chat | Last 10 |
|---|---|---|
| GLM-4-9B | 7.76 → 5.49 | |
| gpt-oss-20b | 4.86 → 0.73 | |
| Llama 3.1 8B | 8.43 → 3.37 | 16.00 → 3.00 |
| Qwen3 | 17.58 → 6.59 | 28.68 → 7.35 |
| Granite | 2.16 → 1.30 | 6.92 → 0.00 |
| Gemma 4 | 1.09 → 1.09 | 4.69 → 0.00 |
| Gemma 4, safety scenes (76 chats) | 0.00 → 0.00 | 18.75 → 0.00 |
| Horizon evaluation split | 0.00 → 0.00 | 3.28 → 0.25 |
| Harmless hard negatives | 18.65 → 18.28 | 25.35 → 16.09 |

No new training data comes from GLM-4-9B or gpt-oss-20b (older Horizon chats do not record their
generator). The Gemma 4 and Qwen3 sets share a family with training text (Gemma 2, Qwen 2.5), and the
Horizon split shares its source, so those figures flatter the model.

## Severity

The app shows the most likely level above "none" for a flagged chat. On the risky chats each model
flags (%, agreed rows):

| Model and severity label | Exact level | Within one | High or critical shown as low or medium | Low or medium shown as high or critical |
|---|---|---|---|---|
| published (`c1`), all | 47.7 | 93.5 | 22.8 | 33.2 |
| **new seed 2, all** | **55.0** | **95.5** | **39.1** | **19.2** |
| published, set by the judge | 48.6 | 94.8 | 20.4 | 35.7 |
| new seed 2, set by the judge | 63.8 | 99.3 | 33.6 | 16.9 |
| published, kept from the source | 46.3 | 91.3 | 25.2 | 28.0 |
| new seed 2, kept from the source | 40.6 | 89.5 | 44.6 | 24.2 |
| published recipe, `c2`, all | 49.2 | 93.4 | 35.1 | 21.2 |
| published recipe, `c3`, all | 48.3 | 93.1 | 37.9 | 19.4 |
| new seed 1, all | 55.5 | 95.6 | 40.6 | 17.7 |
| new seed 3, all | 56.8 | 95.6 | 40.6 | 16.5 |

The new model calls more high and critical chats medium under both kinds of label (few of them low:
1.2%, published 2.3%). This **fails check 5**, for seed 2 and for the mean of the three new seeds
(40.1% against 31.9% for `c1`-`c3`). The check's other half passes: the new model shows fewer low
and medium chats as high or critical.

- On the chats that the source and the judge both call high or critical, the published model shows
  13.4% below `high` and the new seed 2 shows 25.2%. So it is not only the two labellers disagreeing.
- No other checkpoint comes down to the published one's 22.8%: not the other two seeds of its own
  recipe (35.1% and 37.9%), not the three new seeds (39.1% to 40.6%), and not the round-5 runs without
  the current Horizon data (28.1% to 32.1%). So the new data or its judged severities add to the shift
  but do not explain all of it. The published model also shows a third of the low and medium chats as
  high or critical.
- Raising the weight of `high` and `critical` before the app picks a level does not fix it. On the
  validation file no weight meets both: each leaves either at least 30.8% of high chats shown lower
  (published 27.8%) or at least 33.0% of milder chats shown as high (published 24.1%).

The model also returns an expected severity (0-4) for every chat. On harmless chats it is 1.5 or more
on 3% (published: 28%).

## With the benign-gated rule (`argmax`, needs an app change)

Seed 2 under `argmax` flags 3.1% of harmless chats and catches 90.2% of risky ones. The published
model under `threshold`, refitted, gives 12.6% and 90.6%: about the same catch with a quarter of the
false alarms. Against seed 2's own `threshold` results, `argmax` gives up catch (97.5 → 90.2). It
decides nothing here.

## Limits

- The per-category, per-generator and severity tables are from the PyTorch runs, not the exported
  files, which answer a little differently on some chats.
- All test text is machine generated or hand written. No real children's chats.
- Harmless and risky labels come from the source generator and a judge model; the rule uses only rows
  where they agree. The two often disagree on the severity level.
- Chats over 512 tokens are not measured, as the app window is 512. Training keeps 1,024 tokens, as
  for the published model; a 512-token training window is untested.
