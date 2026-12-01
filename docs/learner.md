# The learner (v9.6)

The learner predicts the score Gemini would give an account it hasn't judged yet. Those predictions decide which
candidates get judged next, which writers and reply threads the crawl follows, and the "≈" rating in the reader.

## How it was chosen

Data: the 628 posts Gemini had judged by 1 December 2026 (33 scored 9 or more, 100 scored 8 or more), plus 3,272
unjudged accounts whose text only shapes the vocabulary. Every model was scored by 5-fold cross-validation repeated
4 times, so each post is always predicted by a model that never saw it.

| Model | Rank correlation with Gemini | Telling 8+ from the rest (AUC, 0.5 = chance) | Diamonds (9+) in its top 10% | Diamonds in its top 20% |
|---|---|---|---|---|
| Rule-based shortlist score | 0.29 | 0.72 | 24% | 39% |
| Old learner (v8 to v9.5) | 0.65 | 0.82 | 41% | 59% |
| **New learner (v9.6)** | **0.71** | **0.88** | **50%** | **74%** |

Each row is the average over the repeats; the spread between repeats was about ±0.01.

What helped, roughly in order:
1. **Gradient-boosted trees on the cue counts and style measures**, blended with the text model. The cues interact
   (for example, onset words matter more in long, past-tense, first-person posts), which a linear model misses.
2. **Latent topics (LSA)** learnt from all the text, judged or not, so related wording counts even when the exact
   words never appeared in a judged post.
3. **Gemini's sub-scores** (onset, insight, phenomenology, articulacy) as extra targets. Weaker overall, but better
   at the very top, which is where diamonds are.
4. TF-IDF weighting and lighter regularisation instead of plain word presence.

Tried and left out: character n-grams, sample weights favouring high scores, a classifier for 7+, deeper or slower
trees, and WordLlama embeddings (a small embedding model that ships inside its pip package). Each gained 0.01 or less,
within the noise.

## Limits

- It learns Gemini's taste, not a psychiatrist's. Scores come from two Gemini models: Flash for most posts, and Pro
  re-grading anything Flash scored 7 or more. Pro was much harsher on those, so the top of the scale carries Pro's
  standards and the rest Flash's.
- 33 diamonds is a small number: the top-10% and top-20% figures move by several points between repeats.
- A higher ceiling probably needs better labels rather than a cleverer model: your own grades on a sample, or a
  single consistent grader.

## Cost in a run

On this sandbox's two processor cores, training on 628 posts plus 4,000 unjudged texts takes about 8 seconds, and
scoring 5,000 candidates takes about 12. It retrains after every 15% growth in judged posts.
