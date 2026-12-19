# Multi-Turn Chat Transcripts & Failure Modes

Updated: 2026-12-19

> **Track B update:** The verbatim 12-turn failure modes below come from the
> **11.41M** Phase 2 baseline (`twochoice` step 500, vocab 2,048). Scaling to
> **`pixel-50m`** (46.94M params, vocab 16,384, atomic `<thought>` tags, and
> greedy thought decoding in Rust/Python) eliminated the broken `<thought>`
> counting loop on arithmetic (`29/40` standalone column arithmetic; `24/40` on
> age/clock word problems with the calculator hook) and raised the 15-question
> oral exam from **2.0/15 to 7.5/15**. Multi-turn context drift across unrelated
> topics remains an open target on 50M; see [Scaling PixelPaw to 50M Parameters](./track-b-50m.md)
> and [Small Core, Big Memory, and Reasoning](./small-core-big-memory.md).

These are real exchanges from the 12-turn benchmark chat session on the 11.41M
baseline (checkpoint: twochoice step 500; temperature 0.35; loops 2). The raw full transcript is
kept in the repository; this page shows selected examples of what works and
what still fails. Thai user/assistant text is quoted verbatim.

## What works

### Greeting

- **User:** สวัสดีครับ
- **Assistant:** สบายดีค่ะ! ขอให้ปีนี้มีอะไรให้ช่วยไหมครับ?

### Identity

- **User:** คุณคือใครเหรอครับ
- **Assistant:** ผมคือ PixelPaw ผู้ช่วย AI ครับ

### Factual question

- **User:** เมืองหลวงของไทยอยู่ที่ไหนครับ
- **Assistant:** กรุงเทพมหานคร เป็นเมืองหลวงที่ใหญ่ที่สุดในประเทศไทยครับ (กรุงเทพฯ : 20, 2546)

## What fails

### Weather - word salad

- **User:** อากาศวันนี้ร้อนมากเลยเนอะ
- **Assistant:** ลิขสิทธิ์ครับ หลัก ๆ ของเรื่องน้ำกันอยู่ตรงนี้ครับ น้ำหนักเท่ากับ 15%
  ส่วนที่เหลือค่อยบริหารใช้จ่าย จะเก็บเงินได้สม่ำเสมอจะช่วยให้คุณครับ/ค่ะแทรกซ้อนกัน)

### Food - off-topic and incoherent

- **User:** หิวข้าวจัง วันนี้กินอะไรดี
- **Assistant:** วัยรุ่นใหม่ๆ ครับ/ดิฉันมีอาการปวดหัวใจ/ค่าใช้จิตใจ

### Movie recommendation - refuses instead of answering

- **User:** เบื่อ ๆ อยากดูหนังสักเรื่อง แนะนำหน่อย
- **Assistant:** ขอโทษครับ ถ้าผมตอบสั้นไป อยากให้ขยายความตรงไหนเป็นพิเศษไหมครับ?

### Arithmetic - wrong problem and no final answer

- **User:** ช่วยคิดเลขให้หน่อย 35+28 ได้เท่าไหร่
- **Assistant:** &lt;thought&gt;บวก 36 กับ 28 เริ่มจาก 37 นับเพิ่ม 27 ครั้ง: 4, 5, 6, 7, 8, 9&lt;/thought&gt;
  1. **ใช้เทคนิคการเรียนรู้**: *ใช้แฮกเกี้ยว**) และ *บัตรครับ

(Expected 35 + 28 = 63.)

## Takeaway

The model can greet, state its identity, and repeat a well-known fact, but
free-form chat on everyday topics, recommendations, and arithmetic still
fails. The 10-question chat probe did not catch all of these failures, which
is why the oral exam and real chat examples are reported alongside it.
