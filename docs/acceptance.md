# When a new checkpoint replaces the published one

Written 2026-12-28, before any new model was trained.

**Baseline:** the published checkpoint (`c1-choice8`) and, for the recipe, the
mean over its three seeds (`c1` to `c3`).
**Data:** a frozen test set judged by a model that labelled no training row, and
a small hand-written set of harmless chats. The rule applies to the frozen rows
where the source label and the test judge agree on benign vs risky, because the
source labels are noisy; the same figures on all rows are reported next to it.
(Narrowed on 2026-12-28, before any model had scored the frozen set.)
**Method:** thresholds are fitted on the validation file only (2% benign
false-alarm budget) and applied unchanged to the test sets, at the window the
export uses (`--max-len 512` until the export changes).

A new recipe replaces the old one only if, averaged over at least three seeds,
and also for the seed that would be exported:

1. Benign false alarms on the frozen test set are lower.
2. Catch (a correct category flagged) is at most 1 point lower.
3. In each language: catch at most 2 points lower, false alarms no higher.
4. No more gold benign chats are flagged.

Per-generator false alarms are reported next to the result.
