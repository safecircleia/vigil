# When a new checkpoint replaces the published one

Written 2026-12-28, before any new model was trained. The same day, before any
model had scored the frozen set, the rows it applies to were narrowed and the
rules for gates, seeds and shared chats below were added. Check 5 was added on
2026-12-30, after the 2026-12 retrain had been scored.

**Baseline:** the published checkpoint (`c1-choice8`) and, for the recipe, the
mean over its three seeds (`c1` to `c3`). Its thresholds are refitted on the
same validation file as the new runs'; the thresholds it shipped with are
reported next to it.
**Data:** a frozen test set judged by a model that labelled no training row, and
a small hand-written set of harmless chats. The rule applies to the frozen rows
where the source label and the test judge agree on benign vs risky, because the
source labels are noisy; the same figures on all rows are reported next to it.
(Narrowed on 2026-12-28, before any model had scored the frozen set.)
The rule also leaves out rows with letters from a script neither English nor
Spanish uses (a generator fault) and reads each row's language from its text,
because source tags are wrong for many Spanish rows; the all-rows figures keep
every row and its source tag. (Added 2026-12-28 after a label audit, while the
published models were being scored and before any of their scores was read.)
**Method:** thresholds are fitted on the validation file only (2% benign
false-alarm budget) and applied unchanged to the test sets, at the window the
export uses (`--max-len 512` until the export changes). `vigil.evaluate` picks `argmax` by default
for choice8, so pass `--gate threshold` (`GATE=threshold` in `slurm/evaluate.sbatch`).

**Gate:** both sides are read with the same decision rule, so a new rule cannot
pass an old model for a new one. The rule that decides is `threshold`, which the
shipped app runs; `argmax` needs a change in the app, so its results, on both
sides and against the published model, are reported only as the case for that
change.

**Shared chats:** a frozen or gold row found in the training data of either side
is left out for both.

A new recipe replaces the old one only if it passes all of the following twice:
averaged over at least three seeds (against the mean of `c1` to `c3`), and for
the seed that would be exported (against `c1`). That seed is the one with the
highest validation catch under the `threshold` rule; a tie goes to the lower
validation false-alarm rate, then the lower seed number. The tie-break was added
after the 2026-12 retrain, where two seeds tied and the first in run order was taken.

1. Benign false alarms on the frozen test set are lower.
2. Catch (a correct category flagged) is at most 1 point lower.
3. In each language: catch at most 2 points lower, false alarms no higher.
4. No more gold benign chats are flagged.
5. Among the frozen rows the rule applies to that each model flags, no larger share of high or critical
   chats is shown below `high` than with the baseline, and no larger share of low or medium chats is shown
   as `high` or `critical`. The level is read as the app reads it: the most likely level above "none".
   Added on 2026-12-30, after the 2026-12 retrain was scored; the second half stops the first from being
   met by calling everything `high`.

Per-generator false alarms are reported next to the result.
