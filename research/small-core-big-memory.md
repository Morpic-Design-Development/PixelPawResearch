# Small Core, Big Memory, and Reasoning

Updated: 2026-12-19

Can a sub-100M Thai model approach much larger models on practical tasks if
factual storage and exact calculation are offloaded outside the weights?

No published evidence supports a tiny model matching a 100B+ model on open-ended
world sense or arbitrary phrasing. Published results (RETRO, Atlas, LMLM,
Toolformer, DeepSeek-R1 distillation) do support a narrower, testable claim:

> A compact reasoning core (`pixel-50m`) paired with exact `[MEM]` retrieval,
> deterministic tools, and structured `<thought>` steps can match far larger
> closed-book models on axes where facts and arithmetic do not have to live in
> the parameters — while running in under 1 GB of RAM.

This note reports three controlled experiments on `pixel-50m` (step 24,003 base)
that test each part of that system.

---

## 1. Does pretraining with `[MEM]` beat plain pretraining?

**Question:** If we continue pretraining `pixel-50m` with retrieved `[MEM] ... [/MEM]`
spans in context (zero loss on the memory tokens), does the core get better at
reading relevant memory and ignoring distractors than plain text pretraining?

**Setup (`proxy_memory_train.py`, `proxy_memory_eval.py`):**
- Both arms start from the identical `pixel-50m` step-24,003 state and train on
  the exact same 60,096 unseen blocks (50.0M loss-bearing text tokens, 1,878
  steps).
- **Arm A (control):** 832 plain text tokens per block.
- **Arm B (memory):** `[MEM]` 180-token span `[/MEM]` + the same 832 text tokens.
  Half of the blocks use a near-continuation span from the same document (5.35%
  shared 4-grams) so memory is genuinely useful; half use an unrelated Thai
  Wikipedia piece so the model must also learn when to ignore `[MEM]`.
- Decision bar set in advance: Arm B wins only if 3-block confuser accuracy
  rises by **>= 5 points** over Arm A without losing distractor robustness or
  more than 2% in held-out bits/byte.

**Results (300-item Thai knowledge cloze, 5-way choice = 20% chance):**

| Measure | Base (step 24,003) | Arm A (plain) | Arm B (`[MEM]` pretrain) |
|---|---:|---:|---:|
| Closed book (no `[MEM]`) | 49.3% | 47.3% | 47.3% |
| Open book (1 `[MEM]` block) | **98.7%** | **98.7%** | 98.0% |
| Editability (fact altered in `[MEM]`, model follows) | **99.3%** | 98.7% | **99.7%** |
| Confuser (3 `[MEM]` blocks, 2 hold distractors) | 68.0% | 66.3% | **68.0%** |
| Unrelated distractor `[MEM]` block | 46.7% | 46.0% | **47.0%** |
| Held-out Thai Wiki (bits/byte) | 0.5640 | **0.5623** | 0.5700 |

**Verdict:** Arm B does **not** clear the +5 point bar (+1.7 points on 3-block
confuser is within one standard error of 2.7 points, while costing 1.4% in
bits/byte and ~25% extra compute per step). Notably, `pixel-50m` **already**
reads a single `[MEM]` block at 98.7% and follows edited facts at 99.3% out of
the box (up from 35.7% -> 85.0% on the 11.41M model). Pretraining stays plain;
multi-block fact selection belongs in targeted SFT.

---

## 2. Decoding rules for `<thought>` and calculator tool hooks

Training `pixel-50m` on synthetic logic, comparison, and explanation traces with
atomic `<thought>` / `</thought>` tokens (`trackb_50m_reason2`) produced working
step-by-step traces on familiar phrasing, but exposed three runtime decoding
traps when evaluated on 40 unseen Thai age and clock problems (`calc_eval.py`):

1. **Sampling inside `<thought>` scrambles problem setup:** with standard chat
   sampling (`temperature = 0.35`, `repetition_penalty = 1.12`, 3-gram ban),
   the model corrupted numbers copied from the prompt and scored only **6 / 40**
   even with a calculator hook. Switching to **greedy decoding (`temp = 0`, no
   penalties) inside `<thought>` and on the first answer line** raised accuracy
   immediately to **24 / 40**.
2. **Digit tokens must be exempt from repetition penalties:** because BPE never
   merges ASCII digits, `repetition_penalty` and `no_repeat_ngram` penalized
   legitimate repeated digits across prompt and answer (`10 ขวบ` -> `10+3`).
   Exempting ASCII digits (`0-9`) and `:` everywhere fixed number copying.
3. **Separate thought budget (`THOUGHT_BUDGET = 200`):** multi-step reasoning
   traces have p99 length 130-142 tokens (max 183). Counting thought tokens
   against a small `max_new_tokens` cap truncates replies mid-thought; giving
   `<thought>` its own budget and gating `<thought>` only onto math/logic prompts
   (`prompt_allows_thought`) keeps everyday greetings fast and direct.

With those three decoding fixes in the Rust `paw-infer` runtime:
- **Calculator hook off:** 3 / 40 on unseen Thai age & clock word problems.
- **Calculator hook on** (completes expressions ending in `=` inside `<thought>`):
  **24 / 40** with zero extra training. Remaining errors are reading Thai
  number words (`สามสิบห้า`) or mapping relational words (`แก่กว่า`), not arithmetic.

---

## 3. Teaching the 50M core column arithmetic alone (calculator off)

To test how much arithmetic the 50M weights can carry without any external
calculator, `trackb_50m_arith` was fine-tuned for 3,000 steps (25% pretrain
replay) on `reasoning_mix_v3.txt` (19,025 conversations including 10,000
verified place-by-place Thai carry/borrow traces for 1-4 digit `+`, `-`, `x`,
and price word problems):

```text
<thought>8+222 ตั้งหลักจากหลักหน่วย: หน่วย 8+2=10 เขียน 0 ทด 1 | สิบ 0+2+1=3 | ร้อย 0+2=2 | ได้ 230</thought>
230 ครับ
```

| Evaluation (calculator hook OFF) | `reason2` (before) | `arith` (column SFT) |
|---|---:|---:|
| 40 unseen 1-4 digit problems (seed 42 / seed 7) | 0 / 40 | **29 / 40** (both seeds) |
| Breakdown: add / sub / mul / word (10 each) | 0 / 0 / 0 / 0 | **9 / 5 / 6 / 9** |
| Oral-exam pen problem (`4 x 12` baht, unseen) | 70 (wrong) | **48 (correct)** |
| 40 unseen age & clock word problems | 3 / 40 | 6 / 40 |
| Chat format probe (/10) | 9 / 10 | **9 / 10** |
| Held-out Thai Wiki (bits/byte) | **0.5853** | 0.6047 (+3.3% worse) |

**What this proves:**
- Explicit place-by-place scratchpad traces teach a 46.9M transformer genuine
  1-4 digit addition and word-problem execution (9/10 each) without tools,
  echoing the [Arithmetic Carry & Length Extrapolation](./arith-sandbox.md) carry findings in
  natural Thai chat.
- However, single-digit multiplication-plus-carry slips (`9*9+7`, borrows across
  zero), failure on unseen 5-digit operands, and a **3.3% tax on general
  language modeling (`0.5853 -> 0.6047` bpb)** confirm the architectural rule:
  **keep language and problem setup in the 50M core, and route exact calculation
  to a tool.**
