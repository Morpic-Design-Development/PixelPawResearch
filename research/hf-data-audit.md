# Instruction Dataset Quality Audit

Scope: data quality only. No training, no GPU, no tokenizer re-encoding.

## Method and sample sizes

- File: `pixelpaw-core/data/hf_conversations.txt` - 22,810,841 bytes, 9,252,574 characters, 15,176 conversations (`\n===CONV===\n` separated; 15,175 separators).
- Cross-reference: `pixelpaw-core/data/hf_conversations_report.json` (per-source pool/kept counts and licenses).
- All statistics below are **full-file cheap string scans: n = 15,176 conversations, 16,175 user turns, 16,175 assistant turns**. No per-row tokenizer counts were rerun (0 conversations re-encoded), because every required measure is character/regex based; token-length <=448 filtering was taken as given from the build.
- Turns parsed with `<|user|>` / `<|assistant|>` / `<|end|>` markers. Structural check passes: 0 conversations missing a user turn, 0 missing an assistant turn, 0 empty user turns, 0 empty assistant turns, 0 system turns.
- Percentiles use linear interpolation on sorted values.
- Language heuristic (per conversation, user+assistant text concatenated): `thai_ratio = Thai-block chars (U+0E00–U+0E7F) / (Thai-block chars + Latin letters A–Z/a–z)`. Digit/punctuation/emoji characters are ignored by the denominator. Classes: **Thai** ratio >= 0.70, **English** ratio <= 0.10, **Mixed** in between, **Other/empty** when neither Thai nor Latin characters occur.

## 1. Language split

Measured per conversation (n = 15,176):

| Class | Count | Share |
|---|---:|---:|
| Thai (ratio >= 0.70) | 12,144 | 80.02% |
| English (ratio <= 0.10) | 2,543 | 16.76% |
| Mixed (0.10 < ratio < 0.70) | 486 | 3.20% |
| Other/empty | 3 | 0.02% |

Sensitivity check with looser thresholds (Thai = ratio >= 0.50): Thai 12,408 (81.75%), English 2,543 (16.76%), Mixed 222 (1.46%), Other 3. The headline split - roughly **80% Thai / 17% English / 3% mixed** - is robust to threshold choice.

Thai-ratio histogram (bucket start = ratio; counts of conversations):

| Bucket | 0.0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n | 2,543 | 40 | 56 | 60 | 66 | 112 | 152 | 297 | 738 | 11,109 |

Reading: the distribution is strongly bimodal. 11,109 conversations (73.2%) are almost pure Thai-script; the middle buckets (0.1–0.7) hold only 486 conversations total. "Mixed" is mostly Thai text carrying English proper nouns/terms (ratio 0.5–0.7: 264 conversations), not balanced code-switching.

Turn-side view (all turns of a conversation joined): user text Thai 11,942 / English 2,575 / Mixed 640 / Other 19; assistant text Thai 12,154 / English 2,698 / Mixed 285 / Other 39.

Method limits:

- Ratio is script-based, not semantic. English proper nouns inside a Thai answer (e.g. an answer that is only "Lesley Gore") count as English; Thai text full of English loanwords/technical terms drifts into Mixed.
- Code, JSON, math and URL answers are classified by incidental Latin letters, so a handful of "mismatch" flags in §4 are false positives of this kind.
- Very short texts (e.g. one-word answers) have unstable ratios. A real language ID (e.g. fastText) would shift individual labels, but given the bimodal histogram it would not change the 80/17 headline materially.

## 2. Length distribution and turn structure

Per-turn character lengths after stripping whitespace (user turns n = 16,175; assistant turns n = 16,175):

| Stat | User turn | Assistant turn |
|---|---:|---:|
| min | 1 | 1 |
| p50 | 84 | 321 |
| p90 | 414 | 796 |
| p99 | 654 | 961 |
| max | 700 | 1,000 |
| mean | 150.3 | 370.4 |

Per-conversation totals: user text p50 88 / p90 437 / p99 657 chars; assistant text p50 357.5 / p90 805.5 / p99 964 chars; whole raw conversation block p50 595 / p90 966 / p99 1,094 chars.

Notes:

- The maxima land exactly on round bounds (user 700, assistant 1,000 chars) but only 2 turns sit exactly at each bound, so these read as build-time length filters, not truncation pile-ups. The assistant p99 (961) sitting close to the 1,000 cap does mean the top ~1% of answers are very long relative to the median.
- Both distributions have long tails: p75 user = 176 chars vs p90 = 414 chars - a slice of long-input prompts (e.g. "summarise this: <long passage>") pulls the tail. Median assistant answer (321 chars) is ~3.8x the median prompt (84 chars): this is an answer-heavy corpus.
- Turns per conversation (identical counts for user and assistant sides): 1 turn 14,375 (**94.72% single-turn**), 2 turns 645, 3 turns 126, 4 turns 22, 5 turns 4, 6 turns 4. Multi-turn (>= 2) = 801 conversations (**5.28%**).

Implication for a 512-token context model: char lengths look compatible with the stated <=448-token filter, but conversational ability will rest almost entirely on single-turn exchanges unless the 801 multi-turn conversations are protected/oversampled in the mix (§6).

## 3. Duplication

Normalized prompt = first user turn, whitespace collapsed, lowercased (n = 15,176):

| Measure | Value |
|---|---:|
| Unique normalized first prompts | 14,717 |
| Duplicate groups (prompt seen > 1x) | 297 |
| Redundant copies (beyond first occurrence) | 459 (3.02% of file) |
| Conversations inside a duplicate group | 756 (4.98%) |

Top duplicated prompts:

| Count | Prompt |
|---:|---|
| 45 | สวัสดี |
| 37 | hi |
| 10 | summarise this: Permissions: This work is protected by copyright… |
| 10 | Hello |
| 10 | คุณกำลังทำอะไรอยู่ |
| 7 | who are you |
| 7 | summarise this: The only exceptions are two instances ending in -ηράκλειοϲ… |
| 5 | hi there |
| 5 | ทดสอบ |
| 5 | สวัสดีครับ/ค่ะ |

Cross-checks: considering **all** user turns (16,175), there are 15,661 unique normalized prompts in 327 duplicate groups. Whole-conversation normalized duplicates are far rarer: 15,058 unique of 15,176, i.e. 117 groups / **118 redundant copies (0.78%)**. First assistant turns: 14,816 unique, 243 duplicate groups, 360 redundant copies.

Important nuance: prompt-only dedup would remove real answer diversity. The 45 copies of "สวัสดี" carry 43 distinct answers (unique in first 120 chars); the 37 copies of "hi" carry 12 distinct answers. A "(summarise this: …)" template family accounts for 61 first-prompts with only 41 unique texts (20 redundant copies inside one exact-duplicate text, count 10).

## 4. Quality red flags

Counts are over all 15,176 conversations unless marked "turns" (denominator 16,175 for user+assistant turns of that side; assistant-turn denominator 16,175).

| Flag | Count | Share | Notes / examples |
|---|---:|---:|---|
| URL in any turn (`https?://` or `www.`) | 101 convs, 152 turns | 0.67% of convs | e.g. `url: https://www.britannica.com/biography/Albert-Einstein` inside context scaffolding |
| Markdown code fence (\`\`\`) | 92 convs, 95 turns | 0.61% of convs | Rare; mostly harmless volume-wise |
| Assistant reply < 10 chars | 346 turns, 340 convs | 2.24% of convs | e.g. ของแท้, คิวบา, สีขาว, 50 คน, ไม่ - many are legitimate closed-question answers |
| Assistant reply < 20 chars / < 50 chars | 746 / 1,668 turns | 4.61% / 10.31% of asst turns | Short-answer slice is much larger than the <10 slice |
| "As an AI language model" anywhere in assistant turn | 391 turns, 374 convs | 2.46% of convs | 287 turns open with the phrase |
| Sorry-style opening ("Sorry…", "I'm sorry…") | 116 turns, 111 convs | 0.73% of convs | Refusal/apology boilerplate family |
| Thai prompt (>=0.70 Thai, >=5 Thai chars) -> English answer (<=0.10 Thai, >=10 Latin) | 100 convs | 0.66% of convs | Strict def.; soft def (>=0.50 vs <0.50): 232 convs. Examples include false positives: proper-noun answers ("Lesley Gore", "Mary J. Blige") and JSON function-call answers |
| English prompt (<=0.10 Thai, >=10 Latin) -> Thai answer (>=0.70 Thai, >=5 Thai chars) | 32 convs | 0.21% of convs | Soft def.: 193 convs. Example: English scenario-card prompt answered with Thai field values |
| Raw scaffold leak `BEGININPUT`/`BEGINCONTEXT`/`BEGININSTRUCT` | 49 convs | 0.32% of convs | Source-template markers left in text |
| Markdown headings / list items in any turn | 52 / 946 turns | 0.32% / 5.85% of turns | Lists are normal in answers; not flagged as defects |

Boilerplate is the largest single-template family found: "As an AI language model" appears in 374 conversations (2.46%), opening 287 assistant turns - for an 11.41M-parameter model this teaches a high-frequency refusal preamble out of proportion to its usefulness. URL and code-fence content is negligible in volume (<1% each) and mainly wastes tokens; it does not need aggressive removal. No empty or structurally broken conversations were found (see Method).

## 5. Per-source sanity

From `hf_conversations_report.json` (kept shares of 15,176):

| Source | Pool | Kept | Share | Keep rate | License note |
|---|---:|---:|---:|---:|---|
| wangchanx_seedfree120k_th | 15,000 | 5,000 | **32.95%** | 33.33% | MIT |
| sailor2_sft_th | 12,000 | 4,000 | **26.36%** | 33.33% | **license unspecified on card** |
| suraponn_thai_sft | 6,000 | 2,000 | 13.18% | 33.33% | Apache-2.0 |
| wangchanthaiinstruct_th | 1,138 | 1,138 | 7.50% | 100% | CC-BY-SA-4.0 |
| wildchat_en | 4,500 | 1,500 | 9.88% | 33.33% | ODC-BY |
| aya_en | 2,101 | 800 | 5.27% | 38.08% | Apache-2.0 |
| aya_th | 505 | 505 | 3.33% | 100% | Apache-2.0 |
| ultrachat_en | 233 | 233 | 1.54% | 100% | MIT |

Findings:

- **Dominance:** wangchanx_seedfree120k_th alone is 32.95% of the file; the top two sources (both Thai) are 59.31%. Intended-language totals: Thai-intended sources 12,643 (83.31%) vs English-intended 2,533 (16.69%).
- **Aggregate cross-check passes:** measured language split (Thai 12,144 / English 2,543 / Mixed 486) sits within ~500 conversations of the intended split, and the measured-vs-intended English counts are nearly identical (2,543 vs 2,533). The Mixed bucket (486) almost exactly accounts for the Thai shortfall (12,643 intended vs 12,144 measured pure-Thai). In aggregate the file's language composition matches the report.
- **File order is shuffled - per-conversation source is unrecoverable from the file.** Slicing the file at the report-order cumulative boundaries gives every hypothetical "source block" a measured Thai share of 79.0–81.1%, including the supposed ultrachat_en block (81.1% Thai) and aya_en block (80.0% Thai), which are English-only datasets. Eight independent blocks landing in a 2-point band is not chance: conversations were shuffled/interleaved after concatenation. The text file carries no source tag.
- **License exposure cannot be carved out surgically:** sailor2_sft_th (4,000 conversations, 26.36%, second-largest source) has "license unspecified on card", and because of the shuffle those conversations cannot be identified or removed from this file alone.
- **Quota-shaped keep rates:** four sources kept exactly 33.33% of pool (5,000/15,000; 4,000/12,000; 2,000/6,000; 1,500/4,500) - consistent with quota sampling in the builder rather than a pure token-length filter. The three 100% sources are the small pools (1,138 / 505 / 233).

## 6. Recommendation for the next mix

Decision needed first: target Thai/English balance. The current file is ~80/17; whether that is the intent determines whether to add English or trim Thai. The concrete steps below assume the goal is a Thai-first but genuinely bilingual chat model.

1. **Rebuild with a source tag per conversation (most important).** Preserve `source` + license per row through the shuffle. Without tags, no per-source cap, reweighting, or license-based exclusion (notably the unspecified-license 26.36% sailor2 slice) is possible from the text file. Cap any single source at <= 25% of the mix in the rebuild (currently wangchanx = 32.95%).
2. **Clean, but prefer rewriting over dropping for boilerplate.** A conservative drop-set - assistant < 10 chars (340 convs) ∪ "As an AI language model" (374) ∪ scaffold leak (49) ∪ strict language mismatch (132) ∪ whole-conversation duplicate extras (118) - unions to **1,010 conversations (6.65%)**, leaving 14,166. Caveat measured on this file: dropping all "As an AI language model" conversations disproportionately removes English (kept set would fall to Thai 11,777 / English 2,039 / Mixed 347, i.e. English share drops 16.76% -> 14.39%). Strip/rewrite the opening sentence instead of dropping those 374 where the remainder is usable; backfill English from the aya_en / wildchat_en / ultrachat_en pools (combined pool 6,834 before filtering vs 2,533 currently kept).
3. **Deduplicate by whole conversation, cap repeated prompts.** Remove the 118 whole-conversation duplicate extras. Do not prompt-only dedup the 459 redundant first-prompts wholesale (the 45× "สวัสดี" set alone has 43 distinct answers); instead cap any single normalized prompt at 3–5 copies (cap 5 saves 91 conversations, cap 3 saves 116, measured). Investigate the "summarise this:" template family (61 prompts, 41 unique) before reuse.
4. **Light-touch markup handling.** Strip URLs (101 convs) or drop them; code fences (92 convs) can stay at this volume but earn nothing for a 2,048-vocab chat BPE unless code chat is a target. Strip the `BEGININPUT/BEGINCONTEXT/BEGININSTRUCT…` scaffold markers (49 convs) rather than dropping the content.
5. **Short answers:** drop assistant replies < 10 chars (340 convs) except where the prompt is a closed question with a legitimately one-word answer (examples above show many are). At < 50 chars the slice is 1,668 assistant turns (10.31%) - do not bulk-delete that band; it likely carries QA-style supervision.
6. **Reweight language with concrete additions** (base = current measured Thai+Mixed 12,630 and English 2,543; before other cleaning):
   - Target 20% English: add ~615 English conversations (need 3,158 English).
   - Target 25% English: add ~1,667 (need 4,210).
   - Target 30% English: add ~2,870 (need 5,413).
   Adding English is preferable to trimming Thai, since the English pool (6,834) has headroom above the current 2,533 kept. If instead the product target really is ~80/20 Thai-first, the current mix is already within ~3 points of it and only steps 1–4 are needed.
7. **Protect multi-turn data.** Only 801 conversations (5.28%) are multi-turn. Keep all of them intact through cleaning (flag-drops should not silently remove multi-turn rows), and source more multi-turn data if multi-turn chat at 512 tokens is a product requirement; do not fake it by duplicating the 801 (memorization risk at 11.41M params).
8. **Length tail:** no action needed beyond the existing token filter, but note assistant p99 = 961 chars vs median 321 - if training truncates at 512 tokens, the long tail (summarisation-style rows) will dominate loss on few examples. Consider capping assistant length in the rebuild or downsampling the >900-char slice.

Bottom line: the file is structurally clean and its aggregate language counts match the build report, but it is Thai-heavy (80/17), single-turn-dominated (94.7%), boilerplate-tainted in 2.5% of rows, and - because it was shuffled without source tags - impossible to reweight or license-filter per source from the text alone. Rebuild with tags, rewrite the AI-boilerplate openings, dedup whole conversations, then add English to the chosen target share.
