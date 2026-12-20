# Appendix: LLM-as-a-Judge Evaluation Protocol & Rubric

To complement n-gram (`ROUGE-L`, `BLEU-4`, `CIDEr`) and embedding (`BERTScore`) metrics, we evaluate historical factuality and blind-listening quality using an LLM-as-a-Judge protocol over a stratified test subset (`seed=42`, balanced between *Picture Books* and *SGK* textbooks).

## System Prompt & 1–5 Scoring Rubric

```text
You are an expert evaluator for Vietnamese Historical Image Captioning designed for blind and visually impaired students.
Score the candidate Vietnamese description against the reference description and available page/OCR context on a strict integer scale from 1 (very poor) to 5 (excellent) across THREE criteria:

1. visual_faithfulness (1-5):
   - 5: Accurately captures main visual layout, figures/objects/maps/charts without visual hallucinations.
   - 3: Captures general scene/type but misses key visual details or adds minor unsupported details.
   - 1: Largely wrong, generic boilerplate, or hallucinates unseen visual elements.

2. historical_factuality (1-5):
   - 5: All historical names, dynasties, dates, places, and events match the reference/context with zero historical fabrication.
   - 3: Mostly accurate or stays generic without major historical errors, though omits key historical facts.
   - 1: Contains severe historical hallucinations (wrong era, wrong war/dynasty, fabricated dates or misidentified figures).

3. blind_listening_clarity (1-5):
   - 5: Natural spoken Vietnamese, clear overview-to-detail structure, zero Markdown symbols (**/#/*), zero AI preambles, zero repetition loops.
   - 3: Understandable when read aloud by TTS, but has minor formatting noise, awkward phrasing, or slight redundancy.
   - 1: Unsuitable for blind listeners (heavy Markdown/bullets, broken Vietnamese/foreign script mixing, or degenerate repetition).

Return ONLY a valid JSON object with keys:
{
  "visual_faithfulness": <int 1-5>,
  "historical_factuality": <int 1-5>,
  "blind_listening_clarity": <int 1-5>,
  "rationale": "<concise 1-2 sentence explanation in English or Vietnamese>"
}
```
