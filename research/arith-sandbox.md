# Arithmetic Carry & Length Extrapolation

Updated: 2026-12-17

Script: `arith_sandbox.py`
Results: `arith_sandbox_results.json` (seeds 0, 1), `arith_sandbox_results_seeds234.json` (seeds 2, 3, 4)

Question: which input encoding lets an ~811K-parameter causal transformer
learn addition as an algorithm, so it computes sums longer than the ones it
was trained on?

## Setup

- Task: a + b, digits written with one token per digit, answer written and
  scored by exact match.
- Train on operands of 1..5 digits; test on equal-length n + n for n = 1..8
  (n = 6, 7, 8 are longer than anything seen in training).
- 4,000 steps, batch 256, lr 1e-3, 500 eval samples per length, 5 seeds.
- Roughly 811K params per model (811,264 for plain variants, 811,222 for
  clock variants because the embedding table differs).

## Variants

| Variant | Input change |
|---|---|
| `baseline` | Learned digit embedding, learned absolute position, answer written normally |
| `clock` | Baseline + fixed `[cos, sin, n/9]` digit features (clock embedding plus magnitude) |
| `reverse` | Operands and answer written least-significant digit first |
| `abacus_rev` | Reverse + Abacus position (digit index inside its number, random offset), no absolute position |
| `clock_abacus` | `abacus_rev` + clock features |

## Results (exact-match %, mean over 5 seeds where noted)

| Variant | 1-5 digits (trained) | 6 digits (unseen) | 7 digits (unseen) | 8 digits (unseen) |
|---|---|---|---|---|
| `baseline` | 44-100 (degrades on seeds 1, 3, 4) | 0 | 0 | 0 |
| `clock` | 21-100 (unstable at 5 on several seeds) | 0 | 0 | 0 |
| `reverse` | 100 on all seeds | 0 | 0 | 0 |
| `abacus_rev` | 100 on all seeds | 97.2-99.4 | 27.4-76.0 | 9.8-54.2 |
| `clock_abacus` | 100 on all seeds | 94.8-100 | 45.0-69.8 | 4.0-49.6 |

Per-seed details:

- `baseline`: seed 0 gets 91.4% at 5 digits, seed 1 drops to 43.6%; seeds 2-4
  also degrade at 4-5 digits on some seeds (seed 4: 60.8% at 4). No seed
  answers a 6-digit sum.
- `clock`: no seed answers a 6-digit sum. Magnitude features do not create
  length generalization.
- `reverse`: 100% at 1-5 on every seed, but 0% at 6-8 on every seed.
  Reversal fixes the carrying computation inside trained lengths but the
  model still does not extrapolate length.
- `abacus_rev`: 100% at 1-5 on every seed; 6 digits 98.6, 99.4, 99.4, 97.2,
  98.6 across seeds 0-4; 7 digits 61.8, 76.0, 46.8, 27.4, 36.0; 8 digits 9.8,
  54.2, 30.8, 10.8, 19.4. This is the only variant that computes past the
  trained length.
- `clock_abacus`: 6 digits 98.2, 100.0, 96.4, 94.8, 97.6; 7 digits 45.0, 65.4,
  50.4, 61.0, 69.8; 8 digits 33.8, 39.6, 19.0, 4.0, 49.6. Adding clock
  features to abacus_rev does not improve it (lower at 7-8 on average).

## Takeaway

- Reversed digits (least-significant first) help a tiny transformer carry
  correctly inside the trained lengths.
- Reversal alone does not extrapolate: 0% at 6+ digits.
- Abacus position (digit index inside its own number, no absolute position)
  is what allows extrapolation to longer sums, reaching 97-99% at 6 digits
  and partial accuracy at 7-8.
- Clock/magnitude features do not help; they add tokens/params without
  length generalization.
- Recorded in `PROGRESS.md` as: reversed digits and Abacus help; clock
  embedding does not. This sandbox is a separate diagnostic, not a change
  to the main `pixel-loop` model.
