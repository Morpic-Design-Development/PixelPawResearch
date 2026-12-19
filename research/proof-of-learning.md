# Data Efficiency & Retention Protocol at 11.4M

> **Status note (2026-12-17):** Sections about `InfiniPaw-10M` and delta-rule
> compressive memory describe a **closed track**. Phase 3 tested delta-rule
> memory with trained weights and found it carries no retrievable fact; the
> random-weight prototype is not a result. Current retrieval work is the
> exact-retrieval stack in `retrieval-memory.md`.

Goal: prove that the **11,411,328-parameter** `pixel-loop` model (vocab 2048,
shared BPE merges) can learn new
skills fast from diverse data **without increasing parameters**, under low
RAM/VRAM. All experiment runs reuse the same tokenizer file so comparisons
differ only in data and compute.

Scope (updated 2026-12-16): this protocol is a research step, not the product
goal. The product goal is an all-round Thai chatbot with image input later
(see `DEVELOPMENT.md` section 3). "Without increasing parameters" is a
hypothesis: model size is decided again after phase 3, from a memory-on vs
memory-off measurement on chat and the oral exam.

Framing: parameters are not a hard disk for storing knowledge. The 11.41M
parameters are a small processor - learned procedures for thinking,
compressing, retrieving, and using memory. Raw knowledge lives outside the
weights (training corpus, episodic landmark index, token archive); scaling
knowledge means scaling that external memory and the skill to use it, not
adding parameters.

## Fixed constraints

| Constraint | Rule |
|---|---|
| Parameters | 11,411,328 always (`pixel-loop`, vocab 2048). No wider/deeper preset in these experiments. |
| RAM | Token store is a compact uint32 array encoded in 1M-char chunks (no Python int list for the whole corpus). Batch 24 x seq 512 on RTX 3050 6GB. |
| Context | Current `PixelLM` trains/serves at seq 512. The 10M-token target is the separate `InfiniPaw-10M` prototype (local 2048 window + delta-rule compressive memory + landmark index, ~11.4M). It is a later integration phase; it must be re-proven with trained weights, not the random-weight demo. |

## Data

| Set | Source | Size |
|---|---|---|
| `pretrain_thai_wiki.txt` | Thai Wikipedia full article bodies, 20,000 articles | 189 MB, ~31.8M tokens (estimated from a 1M-char sample: 445,447 tokens) |
| `heldout_thai_wiki.txt` | 500 articles excluded from training before shuffling | 4.4 MB, never trained on |
| Old baseline corpus | `nemotron_thai_knowledge_mix.txt` | 6.5 MB, ~1.34M tokens, trained ~20 epochs (memorization regime) |

Nested subsets for data-efficiency runs come from the head of the shuffled
corpus: 2k / 8k / 20k articles.

## The four claims and how each is proven

### 1. Data Efficiency - little data, much learning
- **Experiment:** identical config/loops/tokenizer, nested unique-data subsets
  (2k ≈ 3.2M, 8k ≈ 12.7M, 20k ≈ 31.8M tokens) at a fixed step budget.
- **Metric:** held-out bits-per-byte, which is comparable across tokenizers.
- **Pass:** bits-per-byte improves monotonically with unique tokens, and the
  full-data run beats the old-model baseline (1.4285 bits/byte) by ≥15%
  (≤1.22) within ≤2 epochs.

### 2. Learning Speed - little time, fast improvement
- **Experiment:** interim checkpoints every 250 steps during the full run.
- **Metric:** held-out bits-per-byte vs step (and wall-clock from file times).
- **Pass:** bits-per-byte ≤1.25 reached within the first epoch (≤1300 steps).

### 3. Generalization - answer questions never seen
- **Experiments:** (a) held-out wiki loss on articles excluded from training;
  (b) public exams (acc_norm plus letter-only generation accuracy);
  (c) after SFT, the unseen-number/logic cases in the chat probe.
- **Pass:** held-out improvement plus exam generation accuracy above the old
  model's 0%, with chat-probe unseen cases improving after SFT. Note the
  pretrain-only checkpoint cannot chat in format yet - chat generalization is
  judged after the SFT phase.

### 4. Knowledge Retention - learn new without forgetting
- **Experiment:** run the full probe battery (held-out loss, exam limit-30
  acc_norm + generation, chat probe) on the pretrain checkpoint, then repeat
  the identical battery after SFT on chat data (`--resume`).
- **Pass:** held-out bits-per-byte degrades <10% relative and exam scores drop
  ≤3 points after SFT, while chat probe score rises.

## 10M-context phase (separate, after the above) - CLOSED TRACK

**Closed:** the `InfiniPaw-10M` / delta-rule memory track was tested with
trained weights in Phase 3 and closed (no retrievable fact carried). This
section is kept as a historical plan only; see `retrieval-memory.md` for the
retained exact-retrieval stack.

Integrate trained weights into `InfiniPaw-10M` blocks (same parameter count;
`mem_gate` adds 36 parameters), train with chunked streaming at chunk 2048,
then needle-in-haystack recall at 10k / 100k / 1M / 10M tokens with trained
weights, reporting peak VRAM/RAM. The existing prototype demo uses random
weights and synthetic tokens - it proves mechanics, not learned recall.

Memory budget at 10M tokens (the original design point, must hold with
trained weights): landmark index ≈3.6 MiB VRAM (4,883 chunks x 384-dim FP16
signatures) plus ≈0.6 MB of associative-memory state, and the token archive
≈19 MiB CPU RAM (10M tokens stored as int16, valid because vocab ≪ 32767).
Python/object overhead and the constant model weights are excluded from
these increments and must be reported separately when measured.

Why this separation matters: a standard transformer keeps a KV cache entry
per token per layer - for this model (6 blocks x 2 (K,V) x 384 dims x FP16)
that is 9,216 bytes/token, i.e. ~92 GB at 10M tokens regardless of the small
parameter count. The InfiniPaw design replaces that linear cache with
constant-size delta-rule state (~0.6 MB) plus the landmark/archive tiers
above, roughly three orders of magnitude less incremental memory.

Prototype mechanics (random weights only): gated landmark retrieval measured
~2.1 ms/query over 4,883 landmarks; weighted rehearsal scheduling measured
0.26 ms per 32-chunk round; a bounded hot-chunk cache overlays the mmap token
archive. These are mechanics measurements, not trained recall results.

## Compute budget (measured)

- Step time ≈1.1–1.3 s/step (batch 24, seq 512, RTX 3050; 30-step bench:
  41.2 s including 2 evals and checkpoint save).
- Full-corpus tokenization ≈6 min. Two epochs ≈2600 steps ≈55–65 min.
- Interim checkpoint every 250 steps preserves the learning curve.

## Results log

| Run | Unique tokens | Steps | Held-out bits/byte | ThaiExam | XCOPA | Belebele | ARC | Gen. acc | Chat probe |
|---|---|---|---|---|---|---|---|---|---|
| Old baseline | 1.34M | 2200 | **1.4285** | 21.0 | 60.0 | 31.0 | 22.0 | 0.0 | 99/100 template (see caveat) |
| E-L full pretrain (2600 steps, best step 2500) | 32.5M | 2600 | **0.6881** | 20.0 | 50.0 | 26.7 | 26.7 | 0.0 | 1/10 (pretrain only, no chat format yet) |
| E-L + SFT (1200 steps, lr 3e-4, unified chat) | 32.5M | 2600+1200 | 1.0632 | 13.3 | 46.7 | 30.0 | 20.0 | 0.0 | 10/10 |
| E-L + SFT + greeting-fix (600 steps, lr 8e-5, replay 20%) | 32.5M | 2600+1200+600 | **0.7570** | - | - | - | - | - | 10/10 (+ context-aware greetings) |
| E-L + broad HF mix (1500 steps, lr 5e-5, replay 20%) | 32.5M | 2600+1200+600+1500 | **0.7248** | 13.3 | 43.3 | 23.3 | 30.0 | 0.0 | 10/10 |
| E-L + fact-fix (700 steps, lr 5e-5, factual QA x4 + replay 20%) | 32.5M | …+700 | **0.7201** | - | - | - | - | - | 10/10 |
| E-L + exam-fix (800 steps, lr 5e-5, exam letter SFT + replay 20%) | 32.5M | …+800 | **0.7164** | 19.0 | 57.0 | 30.0 | 31.0 | 9/2/19/26 | 10/10 |
| E-L + bulk v3 (1000 steps, step-750 ckpt, lr 5e-5, replay 20%) | 32.5M | …+1000 | **0.7109** | 20.0 | 59.0 | 30.0 | 29.0 | 20/0/23/29 | 8/10 |
| E-L + two-choice (700 steps, step-500 ckpt, balanced A/B MC + replay 20%) | 32.5M | …+700 | **0.7100** | 20.0 | 57.0 | 31.0 | 31.0 | 24/48/26/33 | 8/10 |
| twochoice + letterfix (900 steps, lr 5e-5, position-shuffled MC + replay 20%) | 32.5M | …+900 | 0.7067 | 18.0 | 54.0 | 32.0 | 32.0 | 21/45/18/21 | 8/10 |
| twochoice + letterfix step-250 interim (early stop) | 32.5M | …+250 | 0.7115 | 18.0 | 56.0 | 32.0 | 31.0 | 21/53/28/29 | 6/10 |
| twochoice + openchat (600 steps, lr 5e-5, task-following Thai + replay 20%) | 32.5M | …+600 | 0.7174 | 16.0 | 55.0 | 28.0 | 28.0 | - | 5/10 (open probe A5/15 B3/12) |
| E-L pretrain + balanced one-shot SFT (1500 steps, lr 8e-5, replay 25%, best-val ckpt) | 32.5M | 2500+1275 | **0.7005** | 17.0 | 59.0 | 32.0 | 34.0 | - | 3/10 (open probe A2/15 B2/12) |
| balanced + twochoice closing (700 steps, lr 5e-5, replay 20%, step-525 ckpt) | 32.5M | …+700 | **0.6986** | 16.0 | 57.0 | 32.0 | 30.0 | - | 6/10 (open probe A3/15 B2/12) |
| twochoice + soft patch (300 steps, lr 2e-5, replay 30%, openchat+verified arithmetic) | 32.5M | …+300 | 0.7104 | 19.0 | 58.0 | 29.0 | 31.0 | - | 9/10 (open probe A4/15 B1/12; interims chat 10/10) |
| E-L + exam-coach supplement (500 steps, targeted tasks + replay 20%) | 32.5M | …+500 | 0.7085 | - | - | - | - | - | 9/10 (practice exam 1/50, baseline 2/50) |
| V2 fresh pretrain (3929 steps, 48.28M tok FineWeb-2 Thai + SmolLM English, 1 epoch) | 48.28M | 3929 | wiki 0.8545 / en 1.5346 | - | - | - | - | - | - (pretrain only) |
| V2 + SFT closing (1200 steps, lr 2e-4, replay 20%) | 48.28M | 3929+1200 | wiki 0.7971 / en 1.6636 | 17.0 | 58.0 | 26.0 | 34.0 | 20/0/24/25 | 2/10 |
| V2 epoch-2 pretrain (+3929 steps resume, dropout 0) | 48.28M | 3929+3929 | wiki 0.7915 / en 1.4246 | - | - | - | - | - | - (pretrain only) |
| V2 ep2 + SFT round 2 (1200 steps, lr 1e-4, replay 20%) | 48.28M | …+1200 | wiki 0.7507 / en 1.4830 | 19.0 | 63.0 | 30.0 | 34.0 | 20/0/29/20 | 4/10 |
| V2 epoch-3 pretrain (+3929 steps resume, dropout 0, lr 5e-4) | 48.28M | …+3929 | wiki 0.7743 / en 1.3870 | - | - | - | - | - | - (pretrain only) |
| V2 ep3 + SFT round 3 (1200 steps, lr 1e-4, replay 20%) | 48.28M | …+1200 | wiki 0.7428 / en 1.4469 | 20.0 | 62.0 | 33.0 | 34.0 | 21/0/20/24 | 5/10 |
| V2 ep3 + Thai-extra pretrain (1752 steps, 21.5M new Thai tokens, dropout 0, lr 5e-4) | +21.5M | …+1752 | wiki 0.7695 / en 1.6018 | - | - | - | - | - | - (pretrain only) |
| V2 thaiplus + SFT round 4 (1200 steps, lr 1e-4, replay 20%) | +21.5M | …+1200 | wiki 0.7374 / en 1.5933 | 21.0 | 57.0 | 30.0 | 37.0 | 23/0/27/22 | 4/10 |

Caveat: the old 99/100 chat score uses keyword+format checks on prompts
similar to training templates; it is not evidence of general conversation.

### E-L learning curve (held-out bits-per-byte, 40 batches, same protocol)

| Step | 0 (old baseline) | 250 | 500 | 1000 | 1500 | 2500 (final) |
|---|---|---|---|---|---|---|
| bits/byte | 1.4285 | 1.1015 | 0.9481 | 0.8068 | 0.7372 | **0.6881** |

Verdict so far: Data Efficiency **pass** vs baseline (−51.8%, target ≤1.22);
Learning Speed **pass** (≤1.25 already at step 250, ≈4 min of loop time);
Generalization **partial** - unseen-article language modeling improves
strongly, but exam accuracy is still at chance (20/50/26.7/26.7 at limit 30)
and generation is 0% before SFT; Retention was tested in the SFT phase below
and failed its predeclared <10% bound before replay was added.

### SFT tradeoff (retention fails as predeclared, chat succeeds)

| Checkpoint | Held-out bits/byte | vs pretrain | Chat probe |
|---|---|---|---|
| Pretrain only | 0.6881 | - | 1/10 |
| SFT step 250 | 0.9425 | +37% (worse) | 5/10 |
| SFT step 500 | 1.0149 | +47% (worse) | 7/10 |
| SFT step 1175 (final) | 1.0632 | +55% (worse) | 10/10 |

Retention **fail** against the predeclared <10% degradation bound: SFT on
6,613 narrow conversations (val_loss 0.03, i.e. memorized) overwrote much of
the pretrain language modeling, even though the result still beats the old
baseline (1.0632 < 1.4285) and chat answers - including unseen numbers/names
in math and logic probes - are coherent. Exams stay at chance with 0%
generation accuracy both before and after SFT. Next mitigation experiment:
lower LR with rehearsal - mix plain-Wikipedia LM batches into SFT so the
pretrain skill is rehearsed while chat format is learned.

Replay result: fine-tuning the step-500 SFT checkpoint for 600 steps at
lr 8e-5 with 20% Wikipedia LM replay batches (plus 3,100 new context-aware
greeting conversations) recovered held-out bits/byte from 1.0149 to
**0.7570** - only +10.0% worse than the pretrain-only 0.6881, versus +47%
at the SFT step-500 point - while keeping the standard chat probe at 10/10
and answering repeated greetings contextually ("สวัสดีอีกรอบ! อยากกลับไปคุย
เรื่องเมื่อกี้ต่อ หรือเริ่มเรื่องใหม่ดีครับ?"). Replay became the basis for the next round.

Broad-mix result: continuing with 22,301 broad Thai+English conversations
(15,176 from Hugging Face, deduplicated against the previous corpora) for
1500 steps at lr 5e-5 with 20% replay *improved* held-out bits/byte to
**0.7248** (checkpoint curve: step 500 → 0.7334, step 1000 → 0.7251) -
only +5.3% worse than pretrain-only, inside the predeclared <10% retention
bound. Standard chat probe stays 10/10 and repeated greetings remain
context-aware. Exams, however, are still at chance (13.3/43.3/23.3/30.0 at
limit 30) with 0% generation accuracy: broad chat SFT taught conversation,
not exam answering. The broad-mix round followed this checkpoint.

Fact-fix result: 700 steps at lr 5e-5 with 20% replay on a mix weighted
toward factual QA (capitals/provinces/general facts, plus a no-repeat-trigram
guard in generation) kept held-out at 0.7201 and chat at 10/10, broke the
province-list repetition loop, and answers the Thailand-capital question
correctly in both short and full phrasings through the Studio server.
Paraphrase fragility remains (e.g. Japan's capital and some province-region
questions still miss), so factual generalization is improved, not solved.
The fact-fix round followed this checkpoint.

Exam-format result: fine-tuning on letter-only multiple-choice data built
from **train splits only** (ThaiExam train, ARC train, OpenBookQA train,
plus synthetic capital/province/arithmetic MC) lifted generation accuracy
from 0% everywhere to ThaiExam 9%, XCOPA 2%, Belebele 19%, ARC-Easy 26%
(limit 100, letter-only replies parsed strictly). acc_norm barely moved
(19/57/30/31), held-out improved slightly to 0.7164, and chat stayed 10/10,
so the letter format was learned without damaging retention or chat.
Thai prompts still often fail the strict letter parse (52–92 of 100
unparsed) versus 0 unparsed on English ARC - Thai letter-format data is
the next bottleneck. The exam-format round followed this checkpoint.

Bulk-data result: adding 20,458 fresh conversations (MedMCQA/SWAG train
MC, no_robots, ThaiSum, Thai QA converted to MC, echo/clarification
synthetic) and training 1000 steps with replay fixed the Thai letter
format completely (0 unparsed on ThaiExam and Belebele; generation
20%/23%), ARC generation rose to 29%, and held-out improved to 0.7109.
XCOPA generation remains 0% because the model answers "C" to ~98% of its
two-choice items (letters A/B only) - a letter-position bias, not a format
failure. Chat probe dipped to 8/10 (within sampling variation of the
probe). The step-750 checkpoint was kept for the two-choice round.

Two-choice result: balanced A/B-only training data (SWAG/MedMCQA train
converted to 2 choices, synthetic facts/arithmetic) lifted generation
accuracy to ThaiExam 24%, XCOPA 48%, Belebele 26%, ARC 33% with 0 unparsed
everywhere, at unchanged acc_norm and held-out 0.7100. Caveat: generation
letters collapse per prompt style (XCOPA answers A in 91/100, ARC answers
B in 99/100), so part of the gain is answer-position priors rather than
reasoning - acc_norm (57% XCOPA, 31% ARC) is the more honest signal.
V2-lineage verdict: a fresh mixed Thai+English pretrain (48.28M tokens,
1 epoch) reached Thai-web held-out 0.7566 and English 1.5346 bits/byte
(v1-lineage English: 2.3492), but Thai Wikipedia held-out stayed worse
(0.8545 vs 0.6881) from language dilution, and one SFT closing round did
not recover chat (2/10) or XCOPA generation (0%, letter-C bias returned).
Not adopted; development returned to the twochoice lineage. A second epoch on
the v2 corpus improved every held-out by ~7% (wiki 0.7915, en 1.4246) and a
second SFT round at lr 1e-4 improved chat to 4/10 with the best acc_norm
yet (19/63/30/34), but Thai-wiki held-out (0.7507), chat (4/10) and XCOPA
generation (0%, letter bias returns) still trail the v1 lineage, so the
v2 line was not adopted either. A third epoch saturated (~2–3% held-out
gain); adding 21.5M tokenised new Thai documents improved Thai held-outs
slightly (pretrain wiki 0.7695, Thai-web 0.6778, new Thai 0.6724) at cost of
English (1.6018). The fourth SFT round gave wiki 0.7374 and acc_norm
21/57/30/37, but chat fell to 4/10 and XCOPA generation stayed 0%, so the
thaiplus line was not adopted. After four losing SFT rounds the v2 line was
abandoned: development returns to the twochoice lineage as the main base.

Letter-bias decision (user): abandoned as a primary target - generation
letter priors are a small-model format artifact; acc_norm stays the honest
exam metric. Development pivots to open-ended chat, where the serving
model answers generic greeting fallbacks instead of doing the task
(story/explain/poem/summarize/translate/draft prompts; oral baseline
2.0/15). A programmatic task-following Thai dataset was built for this.

Letter-bias round: position-shuffled MC SFT on the twochoice base did not
remove the generation letter prior - it moved (ThaiExam D 97%, Belebele
D 96% at final step) and generation accuracy fell (21/45/18/21). The
step-250 interim had genuinely spread letters (Belebele B33/D32/C35,
XCOPA A64/B36) with the same generation total (131/400) as twochoice, but
chat regressed to 6/10 and ThaiExam acc_norm dropped, so no letterfix
checkpoint was promoted. Root cause found: typhoon-ai/thai_exam `onet`
train split contains only 5 rows, so earlier "exam SFT" was effectively
English-only; the letterfix mix added ~2,900 synthetic Thai MC items
(causal, passage, word arithmetic) plus shuffled ARC/OBQA/COPA train.

Open-chat round: programmatic task-following SFT (stories, simple
explanations, poems, summaries, translations, drafts, empathy, opinions)
on the twochoice base improved the open-task probe from baseline
A2/15+B1/12 to A5/15+B3/12, but standard chat fell 8/10 → 5/10 (math
counting drift, story bleed into generic prompts), held-out worsened to
0.7174 and acc_norm sum fell 139 → 127. Interims (250/500) were no
better (A4/B3, chat 4–5). Not adopted; the patch-one-break-another pattern on this base is documented
across letterfix and openchat.

Balanced one-shot verdict: training all skills together from the E-L
pretrain base gave the best held-out (0.7005) and acc_norm sum (142) of any
SFT checkpoint, but standard chat collapsed to 3/10 and open-task probe
stayed at baseline (A2/B2; interims similar). The sequential curriculum
that produced twochoice evidently installs chat format in a way one mixed
round does not. Not adopted. Candidate hybrid: close the balanced base
with the original twochoice_mix round (700 steps, lr 5e-5) that produced
the serving model's format.

Hybrid verdict: closing the balanced base with the original twochoice
round restored chat only to 6/10 (step-500 interim: 5/10, open A4/B4) -
below the ≥8/10 promotion bar. Held-out improved to the best SFT value
yet (0.6986) and acc_norm held at 135–137, but chat format from the
sequential curriculum was not recovered in one closing round. Not
adopted; development stayed on the twochoice base.

Soft-patch verdict: the gentle round (lr 2e-5, 300 steps, replay 30%) is
the first patch that did not break existing skills - chat 9–10/10 (serving
8/10; chatprobe samples at temperature 0.2, ±1 run noise), held-out
unchanged (0.7104 vs 0.7100), acc_norm sum 137 vs 139, open probe A
improved 2→4–5/15 while unseen set B stayed at baseline (1/12). Selected as the serving checkpoint
(user decision, 2026-12-14), replacing the twochoice serving checkpoint.
