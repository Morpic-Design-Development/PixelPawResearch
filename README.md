# PixelPaw LLM

![PixelPaw Animated Banner](./PixelPaw_Banne.gif)

**PixelPaw LLM** is an experimental AI project currently in development. The goal is an AI with its own character that asks questions back, helps people draw out and refine their thinking, and offers a perspective when asked instead of simply producing answers on command. We leave the thinking to you when you want to work it out yourself.

## Two Tracks in Development

Two separate model tracks are active at the same time:

- **Larger model track:** developing a bigger model for stronger thinking, conversation, and knowledge.
- **Smaller model track:** starting from the current extremely small model at around 47M parameters, we keep trying to make it even smaller while making it a better thinking partner.

Both tracks serve the same goal: an AI that helps people think more clearly, not just respond faster. They are developed and trained separately.

## Links

- **Website:** https://pixelpaw.space/
- **Product:** https://pixelpaw.space/product/
- **Research Portal:** https://pixelpaw.space/research/
- **Live Chat Demo:** https://chat.pixelpaw.space/

## Current Model (`pixel-50m`)

The current public web demo runs the tiny Track B model. It has 46.94M parameters (`pixel-50m`, up from the earlier 11.41M `pixel-loop` v1) and is an experiment toward a more thoughtful assistant that also runs on limited hardware (< 1 GB RAM, trained from scratch on a single 6 GB consumer GPU).

| Metric | Value |
|---|---|
| Parameters | 46.94M (`pixel-50m`, up from 11.41M `pixel-loop` v1) |
| Architecture | Decoder-only Transformer · 12 layers · RoPE · RMSNorm · SwiGLU |
| Tokenizer | 16,384 byte-level BPE (unmerged ASCII digits) + atomic `<thought>` tags |
| Pretraining Corpus | ~990M Thai tokens (FineWeb-2 `tha_Thai` + curated WangchanLION) |
| Context Window | 1,024 native · 100K+ via `[MEM]` exact retrieval (98.7% open-book cloze) |
| Language Modeling | `0.5640` held-out Thai Wikipedia bits/byte (down from `0.7104` at 11.41M) |
| Open-Ended Evaluation | `7.5 / 15` hand-scored Thai chat evaluation (up from `1.5-2.0 / 15` at 11.41M) |

## Published Research

| Article | Focus | Lang |
|---|---|---|
| [Scaling PixelPaw to 50M Parameters](./research/track-b-50m.md) | 46.9M Thai Transformer, 16K BPE, 990M-token corpus, and pretraining/evaluation curve | EN |
| [Small Core, Big Memory, and Reasoning](./research/small-core-big-memory.md) | Lookup-core proxy experiment, `<thought>` decoding rules, and calculator tool vs. column arithmetic | EN |
| [External Retrieval Memory at 11.4M](./research/retrieval-memory.md) | 100K-token `[MEM]` recall, 32.5M-token knowledge index, and why the core had to grow | EN |
| [ผลทดสอบการสนทนาปลายเปิด (Open-Ended Chat Evaluation)](./research/oral-exam-scorecard.md) | 15-question multi-turn Thai Instruction Following scorecard: 11.41M baseline vs. 50M | TH |
| [Multi-Turn Chat Transcripts & Failure Modes](./research/chat-examples.md) | Verbatim Thai chat exchanges showing template fallbacks on 11.4M and 50M improvements | EN |
| [Arithmetic Carry & Length Extrapolation](./research/arith-sandbox.md) | Why reversed digits and Abacus positional encodings enable length extrapolation in an 811K Transformer | EN |
| [Instruction Dataset Quality Audit](./research/hf-data-audit.md) | Language split, turn length, duplication, and boilerplate audit across 15,176 conversations | EN |
| [Data Efficiency & Retention Protocol at 11.4M](./research/proof-of-learning.md) | Data efficiency, learning speed, and pretrain-replay retention on a single 6 GB GPU | EN |

## License

The research notes and documentation in this repository are licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](./LICENSE). Please credit **PixelPaw / Morpic Design Development** when sharing or adapting these materials. Model weights and private source code are not covered by this license.
