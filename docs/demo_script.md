# MapGap AI: 2-minute demo script

**Setup before recording:** run the six pipeline commands in the README once (so tile images exist), then
`streamlit run app/main.py` from the repo root. Start on the **Overview** page with **Evaluation mode off**.
Times are a guide; read at a calm pace (about 140 words a minute). Every number below is in
`results/FINDINGS.md`.

---

**0:00–0:15 · Overview page: the problem**
> "Aid groups use AI maps of buildings to plan things like vaccination campaigns. But in dense neighbourhoods
> the AI merges touching roofs and misses others, and volunteers can only check a small part of the map by hand.
> MapGap AI asks one question: can we tell them where to look first?"

**0:15–0:40 · Map Explorer: what the tool sees**
*Action: open Map Explorer, pick `acc_d41d81_r008_c006` (priority 100). Switch View between Aerial image
and AI predictions, move the opacity slider.*
> "Each tile is 128 by 128 metres of real drone imagery from the Open Cities project. The teal shapes are Google
> Open Buildings predictions. MapGap never uses the true answers here. It only looks at the predictions:
> how much of the tile is building, whether predictions merge into giant blobs, and how irregular the shapes are.
> This tile scores 100 out of 100, and the panel says why in plain words."

**0:40–1:00 · Risk Analysis and Review Queue: the output**
*Action: click "See the full breakdown in Risk Analysis", then open Review Queue and show the budget box.*
> "The score is a weighted mix of three features, normalised only on my validation cities. The Review Queue
> sorts tiles from highest to lowest priority. A reviewer with time for 20 percent of the tiles just works down
> from the top. The score is a ranking, not a probability that the tile is wrong."

**1:00–1:30 · Evaluation page: the honest result**
*Action: switch Evaluation mode on, open Evaluation, point at the capture curve and the 20% bar chart.*
> "Then I tested it, with the design locked in git before I ran it, on two areas it had never seen: another part
> of Accra and a whole new city, Dar es Salaam. Reviewing the top 20 percent of tiles caught 21.9 percent of the
> error. Random order caught 20.7. That gap is well inside the noise, so MapGap did not beat random review.
> On missed buildings it was actually worse."

**1:30–1:50 · Map Explorer with errors: why**
*Action: Map Explorer, tile `dar_0a4c40_r025_c010`, View = "Errors (TP / FP / FN)": green correct, orange extra, red missed.*
> "Looking at the failures explains it. This tile looks like a big error, but the orange area is a real building
> that the ground-truth labels simply forgot. Other 'errors' are small misalignments. And a score built only
> from predictions can't see a building the AI missed completely."

**1:50–2:00 · Close**
> "So the main lesson is that the simple idea doesn't work yet, and I can show exactly why. Next I'd fix labels
> by hand on a few tiles and add signals for missed buildings. Everything, from the data to the figures, rebuilds
> with six commands from the GitHub repo."

---
**If asked:** "Why not train your own model?" The project checks *existing* AI maps, which is what mappers
actually receive. "Is 24 tiles enough?" No, and the confidence intervals say so; that is listed as limitation 1.
