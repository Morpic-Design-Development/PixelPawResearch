# External Retrieval Memory at 11.4M

Updated: 2026-12-17

Goal: make the trained 11.41M `pixel-loop` model use external memory, then
compare memory-on against memory-off to decide the model-size question.

Status: **closed for 11.41M; stack carried forward to Track B 50M**. Memory
works for retrieval, does not help chat at 11.41M. The retrieval stack is kept
for the 46.94M `pixel-50m` model, where single-block open-book accuracy reaches
98.7% and editability reaches 99.3% (see [Scaling PixelPaw to 50M Parameters](./track-b-50m.md)
and [Small Core, Big Memory, and Reasoning](./small-core-big-memory.md)).

## Two kinds of memory

| Kind | What it holds | Helps | Measured by |
|---|---|---|---|
| Stream memory | Earlier chunks of the same conversation or document | Long chats, long documents | Needle at 1K / 10K / 100K / 1M tokens back |
| Knowledge memory | Index over the 32.5M-token Thai Wikipedia pretrain corpus | Factual questions | Knowledge cloze, answers present in the corpus |

Neither kind teaches instruction following (summarize, translate, draft,
explain), so the gate separated the two outcomes.

## Components kept

| Piece | Method | Notes |
|---|---|---|
| `[MEM]` format | Retrieved piece shown as `[MEM]\n ... \n[/MEM]\n` before the local window | Taught with retrieval SFT |
| Bigram retriever | 128-token pieces; picks the piece sharing the most token bigrams with the last 32 tokens | One piece per query |
| BM25 retriever | Token + token-bigram terms, IDF from pieces of the same context | One-piece equals bigram within noise |
| Knowledge index (U3) | 253,604 pieces of 128 tokens over 32.5M tokens, 211 MiB, built in 20 s | Best piece (+64 following tokens) goes in `[MEM]` before the prompt |
| Evaluation harness | Needle, knowledge cloze, confuser, oral exam | Same sets for every checkpoint |

The stack does not depend on model size and stays available for Track B.

## Experiment results

### Delta-rule stream memory (U1/U2): failed, closed

- Port loaded the serving 11.41M checkpoint exactly (fusion `local + tanh(gate) * memory`,
  gate 0, 84 extra gate params, 14 attention calls, 1.33 MiB state per stream
  in fp32).
- U2 training (1000 steps): needle accuracy with
  memory on vs off was identical (98/72/72/10/12/4 vs 98/72/72/12/14/4).
- Answer NLL 1.717 with memory vs 1.716 without; gates opened (mean |tanh|
  0.21), so the path was live but carried no retrievable fact. Likely cause
  (inferred): 64 x 64 linear memory per head is overwritten by ~1,500 tokens
  of text. Matches Hugging Face's "A failed experiment: Infini-Attention"
  (2024-08-14).
- Held-out bits/byte improved to 0.6889 (from 0.7104) from Wikipedia
  streaming, not from memory. In-window needle at 256 tokens fell 92 -> 72.

### Exact retrieval, no training

- `--retrieval`: keep earlier tokens as 128-token pieces; retrieves the needle
  piece 98-100% at 1K-16K tokens.
- Model answers 62-78% (vs 8-18% memory-off): the loss is in reading a pasted
  piece, not in finding it.

### Retrieval SFT (`mem_sft1`, from the serving checkpoint, 800 steps)

| Model | 448 | 1K | 4K | 16K | 32K | 100K | Knowledge | Held-out bpb | Chat (runs) |
|---|---|---|---|---|---|---|---|---|---|
| Serving checkpoint, retrieval + tags | 60 | 70 | 78 | 64 | 64 | 60 | 37.0 | 0.7104 | 10, 10, 9 |
| `mem_sft1` step 400 | 100 | 98 | 100 | 100 | 100 | 98 | 35.0 | 0.7011 | 10, 9, 9, 8 |
| `mem_sft1` step 800 | 100 | 98 | 100 | 100 | - | - | 36.0 | 0.6965 | 7, 7, 7, 7 |

- Step 400 is the pick; step 800 lost chat in every run.
- Same step-400 weights with retrieval off: 14% at 1K -> gain comes from
  retrieval, not needle leakage into the window.
- Eval names and keys never appeared in training; questions repeated stored
  key words word for word, so paraphrases were still untested.

### Paraphrase and confuser test (60 items, +/-6.5 pts)

Four facts ~8K tokens back: target, same name with another key, same key with
another name, unrelated. Candidates: 4 planted codes + 6 random (chance 10%).

| `mem_sft1` step 400 | exact | partial | name only |
|---|---|---|---|
| Retriever picks target piece | 85.0 | 73.3 | 36.7 |
| Answer, bigram retrieval | 91.7 | 80.0 | 45.0 |
| Answer, oracle piece | 98.3 | 100 | 100 |
| Answer, target + same-name fact in view | 48.3 | 51.7 | 45.0 |

- With target and same-name fact both in view the model is at a coin flip,
  even for exact wording. Cause (inferred): both phrases end in
  `ของคุณ<name>คือ`, so the model matches on the last few tokens.
- Training never showed two facts about one person in the same piece.
- Bigram retriever limit: 37% when only the name is shared.

### Hard-negative SFT (`mem_sft2_hardneg`, `mem_sft3_hardneg`)

`mem_sft2_hardneg`: from `mem_sft1` step 400, 400 steps, cluster fraction 0.4.
Clusters show 2-3 facts about one person in one `[MEM]` piece and ask about
one of them at a random wording level.

| Confuser column (target + same-name fact in view) | exact | partial | name only |
|---|---|---|---|
| `mem_sft1` step 400 | 48.3 | 51.7 | 45.0 |
| `mem_sft2_hardneg` step 200 | 55.0 | 63.3 | 53.3 |
| `mem_sft2_hardneg` step 400 | 65.0 | 76.7 | 58.3 |

`mem_sft2_hardneg` step 400 keeps needle 98-100% (448 to 16K), knowledge
35.7%, held-out 0.6974 bpb, chat 8, 9, 9 / 10.

`mem_sft3_hardneg` continues from there with cluster fraction 0.6:

| Confuser column | exact | partial | name only | Chat (3 runs) |
|---|---|---|---|---|
| `mem_sft3_hardneg` step 200 | 71.7 | 78.3 | 56.7 | 8, 8, 8 |
| `mem_sft3_hardneg` step 400 | 76.7 | 75.0 | 46.7 | 7, 7, 7 |

- Plateau at 72-78% for exact/partial; name-only stays at a coin flip
  (47-58%). More training on own key phrases does not move it. Inferred:
  capacity limit of the 11.41M model, counted as evidence for model size.
- Chat drops to 7/10 at step 400 (below the 8/10 gate). Candidates to keep:
  `mem_sft2_hardneg` step 400 or `mem_sft3_hardneg` step 200.

### Retriever comparison (`mem_sft2_hardneg` step 400, paraphrase test; BM25 top-k)

| Retriever | Piece found: exact / partial / name | Answer: exact / partial / name |
|---|---|---|
| bigram, 1 x 128 | 87 / 75 / 38 | 93 / 78 / 42 |
| BM25, 1 x 128 | 85 / 77 / 42 | 92 / 78 / 47 |
| BM25, top-3 x 64 | 93 / 83 / 62 | 58 / 50 / 45 |
| BM25, top-2 x 96 | 95 / 87 / 62 | 68 / 53 / 48 |

- One-piece BM25 equals bigram within noise.
- Top-k finds the target far more often (name only 38 -> 62) but answers
  drop: extra pieces bring same-name facts into view (the discrimination
  plateau), and the model never trained on several `[MEM]` blocks.
- The limit is choosing among facts, not finding them.

### U3 knowledge store (2026-12-17)

Token-bigram index over 32.5M tokens: 253,604 pieces of 128 tokens, 211 MiB.
Model `mem_sft2_hardneg` step 400:

| Knowledge cloze (300 items, chance 20%) | Accuracy | Retrieved text holds answer |
|---|---|---|
| Memory off | 35.7 | - |
| Knowledge index on | 85.0 | 96.7 |
| Knowledge index on, serving checkpoint (no memory SFT) | 89.7 | 96.7 |

Open-book test over the indexed corpus: measures finding and reading the
source, not stored knowledge. Reading the knowledge store needs no memory
SFT.

### Oral exam (2026-12-17, hand-scored /15)

| Model | Score /15 | Points |
|---|---|---|
| Serving checkpoint, memory off | 1.5 | stress advice 0.5, ask for missing text 1 |
| `mem_sft2_hardneg` step 400, memory off | 0.5 | orange-cat story without the owner 0.5 |
| `mem_sft2_hardneg` step 400, knowledge memory on | 0 | - |

- Needle training leaks into chat ("เลขที่บ้านของประเทศไทยคือ 947", digit
  runs "4444..."). The 10-question chat probe (8-9/10) did not catch it.
- Knowledge memory makes chat worse: a Wikipedia piece before a request to
  write a poem or translate pulls the reply off task, and the model never saw
  `[MEM]` inside a chat during training.

## Gate verdict (2026-12-17)

- Memory works: needle at 100K answered 98% (target >=80%); knowledge cloze
  +49 points (target +20).
- Memory does not help chat: oral exam 0-1.5/15 (target >=5/15).
- Per the gate rule this returned the project to the model-size decision.
- Owner decision: Track B, grow PixelPaw and train from scratch. Track C
  (open 0.5-1.5B + LoRA + this retrieval stack) kept only as comparison.

## Follow-up

- Best memory-SFT checkpoints were not promoted to serving.
- The retrieval stack (bigram/BM25 retriever, `[MEM]` format, knowledge
  index) is kept for reuse after the next pretraining run.
