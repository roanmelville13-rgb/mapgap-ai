# MapGap AI: project pitch

**Three-sentence pitch**

Humanitarian teams rely on AI-generated building maps, but those maps miss and merge buildings in dense
informal settlements, and volunteers only have time to check a fraction of them by hand. I built MapGap AI,
an explainable tool that scores every image tile 0–100 from warning signs in the AI's own predictions, and
then tested it in a pre-registered experiment on 48 real drone tiles from Accra, Kampala and Dar es Salaam,
keeping the test cities completely separate from the ones I tuned on. It did not beat random review
(20% budget: 21.9% of error caught vs 20.7% for random, difference not significant), and finding out why
(incomplete ground-truth labels, misalignment, and a score that only sees what the AI predicted) is the
real lesson: you have to test an AI quality-control idea honestly before anyone relies on it.

*All numbers are from `results/metrics/evaluation_results.csv` (test split, 24 tiles).*

**One-line version:** MapGap AI ranks AI building-map tiles for human review, and an honest, pre-registered
test showed the simple score is no better than random, which tells mappers what such a tool would really need.
