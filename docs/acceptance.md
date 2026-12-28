# When a new checkpoint replaces the published one

Written 2026-12-28, before any new model was trained.

**Baseline:** the published checkpoint (`c1-choice8`) and, for the recipe, the
mean over its three seeds (`c1` to `c3`).
**Data:** the shared frozen test set (built by Horizon's `data/quality`, judged
by a model that labelled no training row) and Horizon's `data/test_gold`.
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
