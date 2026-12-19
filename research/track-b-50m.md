# Scaling PixelPaw to 50M Parameters

Updated: 2026-12-19

Phase 3 tested whether external retrieval memory could turn the 11.41M-parameter
`pixel-loop` model into an all-round Thai assistant without adding parameters
(see [External Retrieval Memory at 11.4M](./retrieval-memory.md)). Memory solved needle
recall (98-100% out to 100K tokens) and open-book factual cloze (85.0-89.7%),
but it did not fix open-ended conversation or instruction following (0.5-1.5 / 15
on the hand-scored oral exam).

Track B tests the next step: grow PixelPaw from scratch to **46.94M parameters**
(`pixel-50m`) with a **16,384-token byte-level BPE** vocabulary and a **~990M-token**
Thai corpus on the same single RTX 3050 (6 GB VRAM), keeping total inference RAM
well under 1 GB.

## Architecture comparison: 11.41M vs 50M

| Property | Phase 1-3 (`pixel-loop`) | Track B (`pixel-50m`) |
|---|---|---|
| Parameters | 11,411,328 | **46,936,576** |
| Layers | 6 blocks (looped middle -> 14 effective) | **12 blocks** (`n_loops = 1`) |
| Width / heads | `n_embd = 384`, `n_head = 6` | **`n_embd = 512`, `n_head = 8`** |
| Context window | 512 tokens | **1,024 tokens** (+ external `[MEM]` retrieval) |
| Base vocabulary | 2,048 byte-level BPE | **16,384 byte-level BPE** (+ atomic `<thought>` tags in SFT) |
| Weight size | 45.6 MB (fp32) / 22.8 MB (fp16) | **187.7 MB (fp32) / 93.9 MB (fp16)** |

## Tokenizer and 1B-token Thai corpus

- **16K byte-level BPE (`bpe_merges_16k.json`):** 256 raw byte tokens, 6 chat
  control tokens (`<|pad|>`, `<|bos|>`, `<|eos|>`, `<|user|>`, `<|assistant|>`,
  `<|end|>`), and 16,122 merges trained from scratch on a 100 MB balanced corpus
  sample. ASCII digits (`0-9`) and newlines are never merged across token
  boundaries so arithmetic operands stay digit-aligned. Python and Rust
  tokenizers are verified for exact token-ID parity.
- **Atomic reasoning tags:** reasoning SFT checkpoints add two atomic tokens,
  `<thought>` (ID `16384`) and `</thought>` (ID `16385`), preventing the model
  from misspelling closing tags across multiple BPE pieces.
- **Corpus mix (`989,976,030` training tokens + 10% validation):** interleaved by
  character budget from FineWeb-2 `tha_Thai` (75%) and curated WangchanLION
  Thai sources (25%, all NC/ND licenses excluded).
- **Eval-overlap guard:** any document containing three consecutive
  whitespace-separated phrases (>= 50 characters) from held-out evaluation sets
  is dropped before tokenization. Tokenization runs in parallel through the Rust
  `pixelpaw-memory` CLI into a flat `uint16` memory-mapped store.

## Pretraining curve on a single RTX 3050 (6 GB)

Schedule: micro-batch 8 x gradient accumulation 4 = **32,768 tokens/step**
(30,212 steps for one shuffled pass over non-overlapping 1,024-token blocks),
AdamW (`lr = 6e-4`, 8% warmup, cosine decay, weight decay 0.05, grad clip 1.0).
Peak GPU memory: **5,117 MiB** allocated on a 6,144 MiB RTX 3050 (~9,500-16,000
tokens/s).

| Milestone | Train loss | Val loss | Held-out Thai Wiki (bits/byte) |
|---|---:|---:|---:|
| 11.41M old baseline (1.34M tok) | - | - | 1.4285 |
| 11.41M Phase 2 best (`pixel_latest`) | - | - | 0.7104 |
| `pixel-50m` step 500 | 6.6909 | 6.5509 | - |
| `pixel-50m` step 5,000 | 3.7722 | 3.8659 | - |
| `pixel-50m` step 12,500 | 3.3630 | 3.3374 | - |
| `pixel-50m` step 19,500 | 3.4772 | 3.2215 | - |
| `pixel-50m` step 24,003 (79% pass) | - | 3.1579 | **0.5640** |

At 79% of its first pass (786M tokens seen), `pixel-50m` lowers held-out
Thai Wikipedia cross-entropy from **0.7104** to **0.5640 bits/byte** - a 20.6%
reduction in bits per byte over the best 11.41M checkpoint.

## Early SFT and oral exam progression

Before finishing the remaining 21% of pretraining, intermediate checkpoints from
step 24,003 were tested on supervised chat and `<thought>` reasoning mixes (with
25% pretrain replay to prevent catastrophic forgetting):

| Checkpoint | Held-out bits/byte | Chat format (/10) | Oral exam (/15) | Notes |
|---|---:|---:|---:|---|
| 11.41M serving baseline | 0.7104 | 9-10/10 | 1.5-2.0 / 15 | Collapses into greeting/apology templates |
| 11.41M + Phase 3 memory SFT | 0.6974 | 8-9/10 | 0.5 / 15 | Needle templates leak into open chat |
| `pixel-50m` thought-SFT (step 1500) | 0.5750 | 7-10/10 | **7.0 / 15** | Passes the `>= 4/15` Track B size gate |
| `pixel-50m` reasoning SFT (`reason2`) | 0.5853 | **9/10** | **7.5 / 15** | Handles direct instructions, basic comparisons, and everyday Thai chat |
| `pixel-50m` column-arithmetic SFT (`arith`) | 0.6047 | **9/10** | - | Solves `4 x 12 = 48` pen word problem and 29/40 1-4 digit arithmetic standalone |

## Takeaway and next steps

1. **Parameters fixed what external memory could not:** moving from 11.41M to
   46.94M parameters with a 16K Thai-aware BPE lifted the oral exam from
   **1.5-2.0 / 15** to **7.5 / 15** and lowered held-out language loss to
   **0.5640 bits/byte**.
2. **Still within the 1 GB runtime target:** at ~94 MB in fp16 (~188 MB in fp32),
   `pixel-50m` serves comfortably on CPU or a consumer GPU alongside the 211 MiB
   knowledge index.
3. **Next:** complete the final 21% of the 30,212-step pretraining schedule,
   pair the core with tool-assisted arithmetic and multi-block `[MEM]` SFT
   (see [Small Core, Big Memory, and Reasoning](./small-core-big-memory.md)), and
   evaluate whether 125M is needed after the full-pretrain SFT gate.
