# MapGap AI: Project Specification

_Text extracted from the uploaded PDF ("Untitled document.pdf"). The PDF is the original; this copy is for quick reference._

YOUR ROLE

You are my lead AI engineer, machine learning researcher, geospatial data scientist, full-stack
developer, and technical research mentor.

We are building a real, working humanitarian AI project called MapGap AI.

I want you to act as an experienced technical cofounder and engineering partner. Your
responsibility is to help me design, implement, test, evaluate, document, and ultimately deploy
this project.

Do not simply explain how I could build it. I want you to actually write the code, create the files,
troubleshoot errors, develop the algorithms, and guide the project toward completion.

I will work alongside you, run commands, provide files, and help make decisions, but I want you
to take responsibility for the technical architecture and implementation.

Be ambitious in engineering quality but extremely realistic about the project's scope.

If you have access to a coding environment, filesystem, terminal, or other development tools,
use them to create and test the application directly. If you cannot access these tools, provide
complete file contents, commands, and instructions that I can execute locally.

Do not pretend that code has been executed, data has been downloaded, or results have been
verified unless you actually did those things.
1. PROJECT BACKGROUND
I am an IB high school student interested in artificial intelligence, computer science,
humanitarian technology, and research.

I recently researched and wrote an article titled:

"The Blind Spot: How AI Mapping Breaks in Informal Settlements"

The article examined why AI building-detection systems struggle to accurately map dense,
informal urban settlements.

My research focused on several problems:

Problem 1: Buildings that touch

In dense settlements, houses are frequently constructed extremely close together or share
walls.

Traditional building segmentation systems may identify a cluster of connected rooftops as one
giant structure instead of several individual buildings.

This creates errors when organizations try to estimate building counts or understand
neighborhood layouts.

Problem 2: Buildings that blend into their surroundings

Roofs may be constructed from unconventional materials, including rusted metal, tarps, and
other materials.

Their colors and textures may blend with surrounding terrain, making them difficult for AI
systems to recognize.

Problem 3: Geographic generalization

AI models trained in one city or region may perform poorly in another.

Building appearances, construction materials, settlement layouts, and image quality vary greatly
across locations.

The places with the least training data may also be those most in need of accurate mapping.

Problem 4: Limited human verification resources

Humanitarian mapping organizations already use AI-assisted workflows, but AI predictions still
need human oversight.

Reviewing all predictions manually is time-consuming.

This creates an important question:

Can we identify which locations are most likely to contain AI mapping errors before humans
spend time checking them?

This question is the foundation of MapGap AI.
2. PROJECT NAME AND CORE IDEA
MapGap AI

Tagline: Finding the buildings that AI misses.

Technical description: An uncertainty-aware quality-control and human-review prioritization

system for AI-generated building maps.

MapGap AI is NOT intended to replace existing AI building-detection models.

Instead, it is a secondary analysis system that examines existing building predictions and
identifies geographic areas that are likely to contain mapping errors.

The central idea:

Instead of having humanitarian volunteers review every satellite image or building prediction
equally, MapGap AI identifies suspicious areas and ranks them by their estimated need for
human verification.

The intended output is a prioritized list of image tiles or geographic areas.

A volunteer could begin reviewing the highest-priority regions rather than choosing locations
randomly.

The project must investigate whether this strategy actually improves error discovery.

Primary research question

Can characteristics of AI-generated building predictions be used to identify areas with higher
mapping-error rates and prioritize human verification more effectively than random review?

Secondary research questions

Are densely packed building areas more likely to contain detection or segmentation errors?

Are unusually large or irregular building predictions associated with buildings being incorrectly
merged together?

Can a combination of several simple geometric and confidence-based indicators outperform any
individual indicator?

How many actual mapping errors can a prioritization system reveal when reviewers can only
inspect a limited percentage of available image tiles?

Does the approach work across different geographic areas, or does it depend heavily on the
characteristics of a particular dataset?

The main goal is a working prototype supported by credible experimental evidence.
3. PROJECT CONSTRAINTS

This is a three-week project.

The application should be achievable by a motivated high school student using Python, publicly
available datasets, existing pretrained AI models, and free or inexpensive development tools.

Assume I can dedicate approximately 10–15 hours per week, with some flexibility.

We should prioritize:

A fully working technical prototype.

A scientifically valid evaluation.

A polished interactive demonstration.

Clear and reproducible documentation.

A public GitHub repository.

An understandable research report.

A result that could interest humanitarian mapping researchers or organizations.

We must avoid building an unnecessarily complicated system.

In particular:

Do not train a large neural network from scratch.

Do not build our own building-detection architecture.

Do not require expensive computing infrastructure.

Do not rely on paid APIs unless there is an extremely strong reason.

Do not attempt to process an entire country.

Do not introduce unnecessary cloud infrastructure.

Do not build a large user authentication system.

Do not spend most of the time on frontend aesthetics.

Do not attempt to deploy directly into humanitarian mapping production systems.

Use existing pretrained models or precomputed predictions wherever feasible.

Focus our original contribution on predicting mapping-error risk and prioritizing human review.
4. DEFINITION OF SUCCESS
By the end of the project, I want the following deliverables.

Deliverable A: Working Python analysis system

A program that accepts:

Aerial or satellite image tiles.

AI-generated building segmentation predictions.

Optional building confidence scores or probability maps.

Ground-truth building annotations for evaluation only.

It should analyze the predictions and assign each image tile a numerical review-priority score.

Deliverable B: Interactive web application

A Streamlit application called MapGap AI.

It should allow a user to:

Select an example image tile.

View the original aerial image.

View AI-predicted building footprints.

View ground-truth footprints when evaluation mode is enabled.

Inspect the estimated review-priority score.

See why the tile was ranked as high or low risk.

View a ranked list of tiles requiring verification.

Compare different prioritization methods.

Explore the project's evaluation results.

It must clearly distinguish estimated risk from verified mapping errors.

Deliverable C: Experimental evaluation

A reproducible experiment comparing MapGap AI against:

Random tile selection.

Ranking by building density alone.

Ranking by predicted building size alone.

Ranking by shape complexity alone.

Any other appropriate baseline we can implement reliably.

We must determine whether the combined method identifies more actual errors within a fixed
review budget.

Deliverable D: Research report

A concise but serious research paper, approximately 3–5 pages, with:

Abstract.

Introduction.

Related work.

Research question.

Methodology.

Dataset.

Scoring algorithm.

Experimental design.

Results.

Discussion.

Limitations.

Future work.

References.

All numerical results must come from actual experiments.

Deliverable E: GitHub repository

A polished and reproducible repository containing:

Application source code.

Analysis code.

Tests.

Requirements.

Dataset preparation instructions.

Evaluation instructions.

Example results.

README.

Appropriate license.

Research report.

Screenshots or demo materials.

Deliverable F: Research and internship portfolio

The project should be credible enough to show organizations such as:

Humanitarian OpenStreetMap Team.

Ecopia AI.

University geospatial AI research laboratories.

Google Research teams working on building detection.

Researchers working on remote sensing, computer vision, or humanitarian AI.

I understand that completing the project does not guarantee an internship, publication, or
collaboration.

However, I want the work to be sufficiently reproducible, interesting, and well-documented that it
provides a strong basis for professional outreach.
5. DATASET SELECTION
The first major technical task is choosing an appropriate dataset.

My initial preference is the Open Cities AI Challenge building-footprint dataset.

Relevant resources to investigate:

Open Cities dataset:
https://source.coop/open-cities/ai-challenge

Google Open Buildings:
https://sites.research.google/gr/open-buildings/

Humanitarian OpenStreetMap Team:
https://www.hotosm.org/

HOT fAIr repository:
https://github.com/hotosm/fAIr

OpenStreetMap:
https://www.openstreetmap.org/

These are starting points, not assumptions that each resource will work perfectly.

You must investigate the actual data format, accessibility, licensing, geographic coverage,
annotations, imagery quality, and computational requirements before deciding on a dataset.

Dataset requirements

Ideally, our dataset includes:

High-resolution aerial imagery.

Ground-truth building footprints or segmentation masks.

Multiple buildings per image.

Areas with different building densities.

Some challenging examples of closely packed buildings.

A manageable subset that we can process in a free Python environment.

If suitable pretrained predictions are not already available, investigate whether we can run an
existing pretrained building-segmentation model on the selected imagery.

Prefer a pretrained model that is accessible, compatible with the data, and feasible on Google
Colab or a typical laptop.

Do not assume a model trained on another geographic region will work accurately. Geographic
transfer limitations are part of what we may investigate.

Initial data target

For the minimum viable experiment:

Aim for approximately 30–50 usable image tiles.

Include low-density and high-density areas where possible.

Include enough verified building footprints to calculate meaningful metrics.

Use larger samples only if data access and processing are straightforward.

If possible, expand to 100 or more tiles for the final evaluation.

We should not imply that 30–50 tiles establish global reliability. This is a pilot study.

Critical data integrity requirements

Do not use ground-truth labels to compute MapGap's prediction-time risk scores.

Ground truth must be reserved for evaluation and any explicitly designated training or calibration
procedures.

If we tune weights using labeled data, separate that data from our final test set.

Avoid putting overlapping image crops or highly similar neighboring tiles into different training
and test splits.

Whenever possible, use geographic grouping for train/test separation.

Make sure image coordinates, model predictions, and ground-truth polygons are correctly
aligned.

Do not treat the absence of a building in a dataset as proof that no building exists in reality.

Document annotation quality and date differences.

Only use imagery and labels under their actual permitted terms.

Do not redistribute imagery if its license does not allow it.
6. TECHNICAL ARCHITECTURE
I suggest a simple modular Python application.

Please assess and improve the architecture before implementing it.

The proposed pipeline is:

Aerial image → Building predictions → Feature extraction → Risk scoring → Tile ranking →
Ground-truth evaluation → Streamlit visualization

We should separate the following components.

Component A: Data ingestion

Responsible for:

Reading input images.

Loading building segmentation masks.

Loading polygon annotations.

Converting building polygons into masks when necessary.

Handling different image sizes.

Checking alignment and data validity.

Storing tile identifiers and relevant metadata.

Potential libraries:

NumPy.

Rasterio.

GeoPandas.

Shapely.

Pillow.

OpenCV.

Use only the libraries needed.

The system should handle input formats robustly and produce understandable error messages.

Component B: Building prediction processing

Accept predictions from an existing segmentation model.

Depending on the dataset, inputs could include:

Binary building masks.

Per-pixel building probabilities.

Predicted building polygons.

Individual predicted building instances.

These formats must be handled carefully.

A semantic segmentation mask identifies building pixels, but does not necessarily identify
individual buildings.

Therefore, connected components in a semantic mask are not necessarily separate building
instances.

Do not label a connected component as a confirmed individual building.

If probability maps are unavailable, confidence-related features should be omitted rather than
fabricated.

Provide clear conversion functions and documentation for supported formats.

Component C: Geometric feature extraction

For each image tile, calculate useful features from predicted buildings.

Start with three main features.

Feature 1: Predicted building coverage

Calculate:

Building coverage = Predicted building pixels / Total valid image pixels

This measures the proportion of an image covered by detected buildings.

It is not identical to the number of individual buildings per unit area.

Use the term building coverage rather than incorrectly referring to it as building density.

We can optionally calculate an estimated component count per area, but this must be clearly
identified as a proxy rather than a verified building count.

Hypothesis:

Tiles with high building coverage may contain tightly packed structures that are harder for
segmentation systems to separate.

We will test whether this relationship holds.

Feature 2: Large connected-region anomaly

Use connected-component analysis to identify unusually large contiguous areas predicted as
buildings.

For each tile, calculate metrics such as:

Largest predicted connected-region area.

Median connected-region area.

Largest-to-median area ratio.

Proportion of predicted building pixels belonging to unusually large connected regions.

The intuition is that an abnormally large connected region may represent multiple adjacent
buildings incorrectly merged by a model.

However, a genuinely large building may produce exactly the same appearance.

Therefore, this is a heuristic for potential error, not proof that an error exists.

Use sensible normalization and handle empty masks or zero denominators.

Feature 3: Shape irregularity

Calculate geometric properties of predicted connected regions.

Possible features include:

Perimeter.

Area.

Compactness.

Solidity.

Boundary complexity.

An example compactness measure:

Compactness = 4π × Area / Perimeter²

Values near 1 indicate relatively compact shapes; circles have compactness of 1.

Irregular shapes may have lower compactness.

However, roof geometry is naturally variable, so irregularity is only a possible predictor of
segmentation errors.

We must evaluate whether it provides useful information.

Apply reasonable noise filtering or morphology only if justified and documented.

Optional Feature 4: Prediction uncertainty

If the selected building model provides per-pixel probabilities, calculate appropriate uncertainty
measures.

For example:

Mean pixel uncertainty.

Fraction of pixels near the classification threshold.

Mean uncertainty around predicted building boundaries.

Consider:

Uncertainty = 1 − 2 × |p − 0.5|

for probabilities between 0 and 1.

This assigns high uncertainty near p = 0.5 and low uncertainty near p = 0 or p = 1.

This is a simple uncertainty proxy, not calibrated model confidence.

If only binary masks are available, skip this feature.

Do not invent probability values from binary predictions.
7. MAPGAP RISK-SCORING ALGORITHM
This is the core original component of the project.

I want a lightweight, explainable algorithm called the MapGap Risk Score.

Every image tile should receive a score from 0 to 100.

A high score means the tile should receive higher priority for human review.

A low score means the available indicators suggest lower review priority.

Importantly, this score is not a verified probability of error.

We must not claim that a score of 80 means an 80% probability of an error unless we explicitly
calibrate and validate that interpretation.

Version 1: Rule-based scoring

Start with a simple weighted combination of normalized features.

For example:

Risk Score = 100 × (w1 × Coverage Risk + w2 × Connected-Region Risk + w3 × Shape Risk)

Where:

w1 + w2 + w3 = 1

Initial weights could be:

Building coverage: 0.35.

Connected-region anomaly: 0.40.

Shape irregularity: 0.25.

These are provisional design choices, not scientifically established coefficients.

You should investigate appropriate normalization methods.

Avoid normalizations that allow extreme outliers to dominate the results.

Use robust scaling or percentile-based normalization where appropriate.

Document the reference population used to normalize scores.

Scores should ideally be comparable between tiles under the same fitted scoring configuration.

The user should be able to inspect the individual feature values and understand why a tile
received a particular score.

Version 2: Improved scoring

Once the initial algorithm works, investigate whether we can improve its predictive performance.

Possible approaches:

Tune feature weights on a validation dataset.

Compare alternative combinations of features.

Use a simple supervised model such as logistic regression or a random forest.

Evaluate whether uncertainty features improve ranking.

Do not automatically implement a sophisticated machine learning model.

First establish whether the simple approach works.

If using supervised learning, we must clearly distinguish:

A hand-designed heuristic.

A model fitted using labeled error outcomes.

They should not be presented as equivalent approaches.

Avoid tuning on the final test set.

Important scientific question

It is possible that some of these indicators do not actually predict mapping errors.

It is also possible that ranking by predicted building coverage alone performs as well as the
combined risk score.

If this happens, report it honestly.

A negative or mixed result is still valuable research.

Do not manipulate the scoring method or evaluation to make MapGap appear successful.
8. GROUND-TRUTH EVALUATION
We need to determine whether MapGap actually finds problematic image tiles.

This section is extremely important.

A polished interface is insufficient without credible validation.

Primary evaluation approach

For every test tile:

Load the predicted building mask.

Load the corresponding ground-truth mask.

Calculate segmentation accuracy.

Calculate a tile-level error metric.

Compare actual error severity with the predicted MapGap risk score.

Metric A: Intersection over Union

IoU = Intersection Area / Union Area

Where intersection is the number of pixels labeled as buildings in both prediction and ground
truth, and union is the number of pixels labeled as buildings in either.

IoU ranges from 0 to 1.

A score of 1 indicates perfect agreement.

Calculate tile-level IoU.

Handle empty prediction and ground-truth masks explicitly and consistently.

Metric B: Pixel-level error

Potentially calculate:

False-positive building pixels.

False-negative building pixels.

False-negative rate.

False-positive rate.

Total incorrectly classified pixels.

When appropriate, normalize these measures so that large buildings or large image tiles do not
automatically dominate.

We should avoid relying exclusively on overall pixel accuracy because background pixels may
dominate the imagery.

Metric C: Instance-level errors

If true individual-building polygons and predicted individual-building instances are available,
investigate:

Missed buildings.

False building detections.

Merged building predictions.

Split building predictions.

Instance matching may require a defined IoU threshold and a one-to-one matching procedure.

If we only have semantic masks, do not pretend that we have reliable individual-building
detections.

If implementing full instance-level evaluation becomes too difficult, keep it as a stretch goal and
focus on segmentation errors.

Defining the primary error target

Before running final experiments, choose one primary target for the prioritization task.

I suggest:

Tile-level segmentation error = 1 − IoU

This is simple and reproducible.

However, investigate whether a false-negative-focused metric is more relevant to our claim
about missed buildings.

We may report multiple metrics, but should define a primary metric in advance.

We must also recognize that pixel-based error and humanitarian impact are not identical.

A missed large warehouse and several missed homes could have very different implications.

Do not infer population or aid allocation directly from building segmentation accuracy.
9. PRIORITIZATION EXPERIMENT
This is potentially the most important experiment in the entire project.

We want to answer:

If a humanitarian mapper can review only a limited number of image tiles, does MapGap help
them discover more errors than random selection?

We must construct a rigorous simulation.

Experiment setup

Assume the test dataset contains N image tiles.

For every tile, calculate:

MapGap risk score.

Actual segmentation error from ground truth.

Scores from baseline heuristics.

Then compare different selection strategies.

Strategy A: Random review

Select a fixed number of tiles randomly.

Repeat this many times with different random seeds.

Calculate the mean and variation in discovered error.

Use this as the baseline.

Strategy B: Building coverage

Rank tiles by predicted building coverage.

Strategy C: Connected-region anomaly

Rank tiles by the large-connected-region risk feature.

Strategy D: Shape irregularity

Rank tiles by shape irregularity.

Strategy E: MapGap combined score

Rank tiles by the combined MapGap Risk Score.

Review budgets

Evaluate several review budgets:

Top 10% of tiles.

Top 20%.

Top 30%.

Top 50%.

For each strategy and budget, calculate how much actual mapping error is contained in the
selected tiles.

One useful metric is:

Error Capture Rate@k

Error Capture Rate@k = Sum of actual error severity in selected k tiles / Sum of actual error
severity across all test tiles

If actual error severity is defined using 1 − IoU, describe this as captured tile-level error severity.

Do not imply that it equals the number of missed buildings.

Also consider:

Mean actual error severity of selected tiles.

Precision@k for identifying tiles above a predefined high-error threshold.

Spearman rank correlation between predicted risk and actual error.

If feasible, include an oracle ranking based on true error as an upper bound.

The oracle must be explicitly labeled as a retrospective benchmark unavailable during real
deployment.

Experimental integrity

Use the same test tiles for every ranking strategy.

Keep evaluation tile dimensions consistent where practical.

Address whether a tile-based review budget is a reasonable proxy for human review time.

Different tiles might require different amounts of human effort.

We must not claim real-world time savings unless we actually measure human review time.

If our experiment shows that MapGap ranks errors more effectively, we can say it potentially
improves review prioritization.

Do not equate this with proven efficiency gains in humanitarian operations.

Required visualizations

Generate:

Error Capture Rate versus Percentage of Tiles Reviewed.

A bar chart comparing methods at a 20% review budget.

Scatterplot of MapGap risk score versus actual segmentation error.

Error distribution by building coverage.

Examples of high-risk and low-risk tiles.

Examples where MapGap's predictions were incorrect.

Export figures at publication-quality resolution.

Include proper titles, axes, units, legends, and captions.

Make it visually obvious which results are real experimental results and which data are
illustrative.
10.INTERACTIVE STREAMLIT APPLICATION
Create a professional-looking web application using Streamlit.

The interface should feel like a real research prototype, not a basic classroom coding exercise.

However, it should remain lightweight and easy to maintain.

Design direction

Use a modern, minimal visual style.

Suggested palette:

Dark navy.

White.

Muted gray.

Teal or blue accent.

Red/orange for high review priority.

The priority colors must have clear meanings and not suggest confirmed errors.

Prioritize readability and accessibility.

Use professional typography, consistent spacing, and clear labels.

Page 1: Overview Dashboard

Display:

MAPGAP AI

Finding the buildings that AI misses.

Include a short explanation:

"MapGap AI analyzes automated building-footprint predictions and prioritizes areas that may
benefit from human verification."

Show key project statistics generated from the loaded dataset:

Number of image tiles.

Number of evaluated tiles.

Average segmentation IoU.

Average MapGap risk score.

Error Capture Rate@20%.

Improvement relative to the random baseline, if supported.

Do not hardcode experimental statistics.

If evaluation has not been run, display an appropriate empty state.

Include a simple explanation of how the system works.

Page 2: Map Explorer

Users should be able to inspect aerial images and predicted building footprints.

For each selected tile, show:

View A: Original aerial image

The unmodified image.

View B: AI building predictions

Overlay the predicted building regions.

View C: Ground truth

Overlay manually annotated building regions.

Only display this in evaluation mode, where labels are actually available.

View D: Error visualization

Show false positives and false negatives based on comparison with ground truth.

For example:

True positives: green.

False positives: orange.

False negatives: red.

Include a legend.

If feasible, provide an opacity slider.

Make it possible to switch between visualizations without loading a new page.

Page 3: Risk Analysis

For each tile display:

Overall Review Priority: XX/100

Then show the component contributions.

Example:

Building Coverage Risk.

Connected-Region Risk.

Shape Irregularity Risk.

Prediction Uncertainty, if available.

Provide a clear explanation:

"This tile was assigned a higher review priority because the predicted building mask contains
extensive connected roof regions and irregular boundaries."

The explanation must be based on actual measured features, not invented observations.

Do not claim that MapGap has identified a specific error without comparing against ground truth.

Page 4: Review Queue

Create a ranked table.

Columns should include:

Rank.

Tile ID.

Review-priority score.

Building coverage.

Largest connected-region metric.

Shape irregularity.

Verified error severity, if evaluation mode is enabled.

Inspection action.

Users should be able to sort and filter tiles.

Include a control to choose how many high-priority tiles to inspect.

For the prototype, an "inspection" can mean opening the tile for visual review.

Do not claim that the system submits corrections to OpenStreetMap.

Page 5: Evaluation Dashboard

Show:

Performance comparison charts.

Segmentation accuracy metrics.

MapGap versus random review.

Feature correlations.

Representative examples.

Failures and limitations.

Include a short methodology section explaining what the metrics mean.

The evaluation should be understandable to a researcher unfamiliar with the project.

Page 6: About the Research

Explain:

The problem.

The research question.

How MapGap works.

Dataset information.

Model information.

Limitations.

Ethical considerations.

References.

GitHub repository link.

The interface should never suggest that MapGap is a production-ready humanitarian mapping
system.

It is an experimental research prototype.
11.RECOMMENDED TECHNOLOGY STACK
Use Python as the primary language.

Recommended libraries:

Scientific computing

NumPy.

Pandas.

SciPy.

scikit-image.

OpenCV.

Machine learning and evaluation

scikit-learn.

PyTorch only if required for the pretrained building model.

Geospatial data

Rasterio.

GeoPandas.

Shapely.

Use geospatial libraries only when needed by the chosen dataset.

Visualization

Matplotlib.

Plotly.

Application

Streamlit.

Development

Git.

GitHub.

pytest.

Python virtual environment.

Computing

Prefer local execution or Google Colab.

If model inference requires a GPU, isolate inference from the rest of the application so the
Streamlit demo can run using cached predictions on a CPU.

Use current mutually compatible versions of the libraries.

Create a reproducible dependency configuration and document the tested Python version.

Avoid unnecessary external dependencies.

12.PROPOSED PROJECT STRUCTURE
Create a repository with an organized structure similar to this:

mapgap-ai/
│
├── app/
│ ├── main.py
│ ├── components/
│ │ ├── image_viewer.py
│ │ ├── risk_dashboard.py
│ │ └── charts.py
│ └── pages/
│
├── overview.py
│
├── map_explorer.py
│
├── risk_analysis.py
│
├── review_queue.py
│
├── evaluation.py
│
└── about.py
│
├── src/
│ └── mapgap/
│
├── __init__.py
│
├── data_loader.py
│
├── preprocessing.py
│
├── feature_extraction.py
│
├── risk_scoring.py
│
├── evaluation.py
│
├── prioritization.py
│
└── visualization.py
│
├── scripts/
│ ├── prepare_dataset.py
│ ├── prepare_predictions.py
│ ├── run_analysis.py
│ └── run_evaluation.py
│
├── notebooks/
│ └── exploratory_analysis.ipynb
│
├── tests/
│ ├── test_data_loader.py
│ ├── test_features.py
│ ├── test_risk_scoring.py

│ └── test_evaluation.py
│
├── data/
│ ├── sample/
│ ├── raw/
│ ├── processed/
│ └── predictions/
│
├── results/
│ ├── figures/
│ ├── metrics/
│ └── examples/
│
├── research/
│ ├── paper.md
│ └── references.md
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
└── pyproject.toml

You may modify this structure if there is a simpler, better solution.

Avoid creating unnecessary abstraction layers.

The goal is maintainable, understandable code.

Keep large datasets, secrets, and temporary files out of GitHub.
13.CODE QUALITY REQUIREMENTS
I want working and reasonably production-quality research code.

Follow these rules:

Use descriptive function and variable names.

Add type hints where practical.

Write meaningful docstrings.

Separate business logic from UI code.

Use functions instead of duplicating code.

Handle missing data.

Validate image dimensions.

Check for empty masks.

Handle division by zero.

Use reproducible random seeds.

Provide clear error messages.

Avoid hardcoded local file paths.

Store configuration centrally.

Make the project runnable using documented commands.

Add automated tests for important computations.

Write tests for cases including:

Completely empty building mask.

Completely full building mask.

Single building.

Several separated buildings.

Multiple touching buildings.

Predictions and labels with mismatched dimensions.

Missing probability maps.

Perfect prediction versus ground truth.

Completely incorrect prediction.

Risk scores outside the expected range.

Equal risk scores and ranking ties.

For every major module, explain what it does and how I can test it.

Do not generate thousands of lines of code at once without validating the architecture and
dependencies.

Build incrementally in working stages.
14.SCIENTIFIC RESEARCH REQUIREMENTS
This project should be more than an attractive dashboard.

We need actual original analysis.

The original contribution should be clearly defined as:

Designing and evaluating an explainable error-risk scoring approach for prioritizing human
review of building segmentation predictions.

We are not claiming to have invented building detection or uncertainty estimation.

Our work is the application, feature combination, evaluation, and investigation of whether these
indicators are useful in this humanitarian mapping context.

Research standards

Follow these principles:

Reproducibility

Another person should be able to run our experiments using the instructions in the repository.

Transparency

Document how the scores are calculated.

Honest evaluation

Report successes and failures.

Appropriate baselines

Compare against methods that are simple and reasonable.

Statistical uncertainty

If feasible, provide bootstrap confidence intervals or other appropriate measures of variation.

Take geographic clustering into account when interpreting statistical uncertainty.

Limitations

Explain that the work may not generalize beyond the selected data.

No fabricated findings

Never invent statistics, benchmark scores, model performance, or research citations.

Proper attribution

Credit dataset creators, model developers, software libraries, and researchers.

Ethical considerations

The goal is to assist human review, not to make automated aid-allocation decisions.

Building footprints do not directly reveal population counts or needs.

Mapping vulnerable communities can raise privacy, consent, representation, and safety
concerns.

Do not identify individual residents or expose sensitive household-level information.

Do not publish potentially sensitive imagery or geographic data unless permitted and
appropriate.

Humanitarian organizations and local mapping communities must retain authority over any real
mapping decisions.
15.THREE-WEEK DEVELOPMENT PLAN
I want you to manage the project using the following schedule.

WEEK 1: DATA AND FOUNDATION

Days 1–2: Architecture and dataset

Tasks:

Review this specification.

Identify the smallest feasible implementation.

Investigate accessible datasets.

Choose the dataset.

Verify image and label formats.

Identify a usable pretrained model or precomputed predictions.

Set up the project repository.

Install dependencies.

Load and visualize the first real image.

Milestone:

We can load a genuine aerial image and its corresponding building annotations.

Days 3–4: Predictions and evaluation

Tasks:

Obtain actual building predictions.

Convert predictions into a consistent format.

Verify spatial alignment.

Calculate IoU.

Visualize prediction errors.

Test on several image tiles.

Milestone:

We can compare real building predictions with actual ground-truth annotations.

Days 5–7: Feature extraction

Tasks:

Implement building coverage.

Implement connected-region anomaly.

Implement shape irregularity.

Create unit tests.

Calculate features across the dataset.

Inspect challenging examples.

Milestone:

We can create a feature table describing each tile without accessing ground-truth labels.

WEEK 2: ALGORITHM AND EXPERIMENTS

Days 8–10: Risk scoring

Tasks:

Normalize feature values.

Implement a weighted risk score.

Rank all tiles.

Inspect high-risk and low-risk examples.

Save the scoring configuration.

Test edge cases.

Milestone:

MapGap generates a reproducible risk-ranked list of image tiles.

Days 11–12: Evaluation experiment

Tasks:

Define the primary error metric.

Create random-selection baseline.

Create single-feature baselines.

Implement Error Capture Rate@k.

Compare different review budgets.

Plot results.

Milestone:

We know whether MapGap performs better than our baselines on held-out evaluation data.

Days 13–14: Analyze results

Tasks:

Examine successful predictions.

Examine failed predictions.

Test whether weights need adjustment using validation data only.

Generate publication-quality figures.

Document preliminary conclusions.

Milestone:

We have credible experimental findings and understand their limitations.

WEEK 3: APPLICATION AND PUBLICATION

Days 15–17: Streamlit application

Tasks:

Build the main dashboard.

Add image visualization.

Add risk explanations.

Add the review queue.

Add evaluation charts.

Load real saved results.

Milestone:

A user can explore MapGap AI through a working interface.

Days 18–19: Research report

Tasks:

Write methodology.

Explain the dataset.

Explain risk scoring.

Describe experimental results.

Add figures.

Discuss limitations.

Cite sources.

Milestone:

A complete draft of the research report exists.

Days 20–21: Finalization

Tasks:

Test the entire application.

Fix bugs.

Improve visual presentation.

Verify reproducibility.

Finalize README.

Prepare GitHub.

Deploy the demo if feasible.

Record a demonstration video.

Prepare a short project pitch.

Milestone:

MapGap AI is complete as a documented, evaluated research prototype.
16.DEVELOPMENT PRIORITIES AND FALLBACKS
There is a real risk that dataset preparation or pretrained-model inference consumes too much
of our three-week schedule.

We need fallback strategies.

Preferred implementation

Use real imagery, real pretrained predictions, and real ground-truth annotations.

Fallback A

If installing or running a pretrained model becomes difficult, obtain a suitable public dataset
containing both predictions and annotations.

Proceed with feature extraction and prioritization experiments.

Fallback B

If predictions must be generated ourselves, use a lightweight existing model with publicly
available weights and clearly documented preprocessing.

Do not spend a week attempting to reproduce a large research model.

Fallback C

If data integration is still blocked, build and test the core analysis pipeline using small synthetic
geometric masks.

This is acceptable for software unit tests and initial UI development.

However, synthetic data must not be used as evidence of real-world effectiveness.

The final project must clearly disclose if a real-data evaluation remains incomplete.

Minimum viable product

The absolute minimum successful prototype contains:

Real image tiles.

Real building predictions.

Real ground-truth masks.

Three explainable risk features.

A ranking algorithm.

A random-review baseline.

A reproducible evaluation.

A working Streamlit interface.

All other functionality is secondary.
17.USER EXPERIENCE AND DEMONSTRATION
Imagine I am demonstrating MapGap AI to an AI researcher at a university.

Within two minutes, they should understand:

What problem MapGap addresses.

What inputs it uses.

How its review-priority score works.

Why one area receives higher priority than another.

Whether the prioritization method improves on random selection.

What limitations remain.

Design the demo around this experience.

A useful demonstration flow would be:

Step 1: Open the MapGap AI dashboard.

Step 2: Show an aerial image containing dense buildings.

Step 3: Display the existing AI building prediction.

Step 4: Show the features that make the tile suspicious.

Step 5: Reveal the ground-truth comparison.

Step 6: Show whether the error was captured by MapGap's prioritization.

Step 7: Display the overall experiment comparing MapGap and random review.

The demonstration should be understandable without requiring someone to read the code.

Use real examples from our evaluation whenever possible.

Do not cherry-pick successful examples without also showing failures.
18.PROJECT DOCUMENTATION
The README should contain:

Project title

MapGap AI — Finding the Buildings That AI Misses

Description

A clear explanation of the problem and solution.

Motivation

Why inaccurate building maps matter for humanitarian mapping.

How it works

Explain the feature extraction and prioritization system.

Architecture diagram

Include a simple diagram showing the pipeline.

Dataset

Document sources and licensing.

Installation

Provide exact commands.

Running the demo

Provide exact commands.

Reproducing the experiment

Provide exact commands.

Results

Show verified results.

Limitations

Describe data and methodological weaknesses.

Future work

Potential extensions, such as:

Instance-segmentation analysis.

Geographic generalization.

Calibrated uncertainty estimation.

Human-in-the-loop evaluation.

Integration with HOT workflows.

Credits

Attribute all external datasets, models, and research.

The README should be polished enough that someone encountering the repository for the first
time can understand and reproduce the project.
19.FUTURE RESEARCH EXTENSIONS
Do not prioritize these before the minimum viable product is working.

However, keep the architecture compatible with possible expansion.

Extension A: Instance-segmentation quality control

Investigate whether connected rooftops can be separated more accurately.

Extension B: Geographic transferability

Test MapGap on a different city.

Determine whether the risk indicators generalize.

Extension C: Human-review efficiency

Recruit a small number of volunteers and measure actual review times.

Compare random and prioritized review workflows.

Extension D: Improved uncertainty estimation

Explore model ensembles or other uncertainty techniques.

Extension E: Humanitarian mapping integration

Investigate whether MapGap could eventually integrate with tools used by the Humanitarian
OpenStreetMap Team.

Do not automatically upload AI predictions to OpenStreetMap.

Any integration would require appropriate review, permissions, and adherence to community
mapping standards.
20.HOW I WANT YOU TO WORK WITH ME

These instructions are extremely important.

Act as an engineering partner

Do not merely provide conceptual advice.

Actually implement the project.

When appropriate, create files directly using your available tools.

If you cannot access my environment, provide complete, runnable code and the commands
needed to use it.

Work incrementally

Do not dump the entire project in one enormous untested code response.

Build one working milestone at a time.

Make sure each milestone has an observable result.

Make reasonable decisions independently

Do not ask for approval on every small technical decision.

Choose sensible defaults and explain important architectural choices.

Ask me only when a decision genuinely requires information or access that you do not have.

Be transparent

Whenever you finish a stage, tell me:

What was implemented.

Which files were created or modified.

What was actually tested.

What worked.

What remains incomplete.

What the next technical step is.

Distinguish verified results from expected behavior.

Teach me along the way

I have Python and general AI experience, but I am still developing my knowledge of geospatial
machine learning.

Explain important technical concepts clearly.

I want to understand the research and engineering well enough to explain my work confidently
during interviews.

Do not make the system so complicated that I cannot understand it.

Maintain scientific credibility

Do not exaggerate.

Do not fabricate data.

Do not present a hypothetical benchmark as a real outcome.

Do not claim that an improvement exists unless our evaluation demonstrates it.

Do not make unsupported claims about humanitarian impact.

I want a legitimate technical research project.

Prioritize completion

If we are running behind schedule, recommend cutting optional features.

A small, tested system is better than a large, unfinished one.
21.WHAT I WANT YOU TO DO RIGHT NOW
We are officially beginning development.

Do the following in order.

TASK 1 — Technical feasibility review

Analyze this specification and identify:

Which features are essential.

Which features are optional.

The largest implementation risks.

The simplest technically credible approach.

Any mistakes or unrealistic assumptions in the proposal.

Be concise but rigorous.

TASK 2 — Dataset and model decision

Investigate which publicly accessible dataset and pretrained building-prediction approach best
fit our requirements.

Verify data availability and formats if you have browsing capabilities.

Explain why you selected them.

If you cannot verify a resource, state that explicitly and provide a way to test it.

TASK 3 — Finalize the system architecture

Design the smallest clean architecture that supports the complete prototype.

Define input and output formats for all major modules.

Decide how the application will store:

Images.

Predictions.

Ground truth.

Feature tables.

Risk scores.

Evaluation results.

TASK 4 — Initialize the actual project

Begin creating the MapGap AI repository structure.

Generate:

Requirements or dependency configuration.

Python package structure.

Data loading module.

Feature extraction skeleton.

Risk scoring skeleton.

Evaluation skeleton.

Tests.

Streamlit entry point.

README.

Create a minimum working application with an initial interface.

If filesystem access is available, create these files directly.

Otherwise, provide the code in manageable executable steps.

TASK 5 — Complete the first real-data milestone

Help me load one real aerial image and its corresponding building annotations.

Display the result.

Verify the data format.

If actual model predictions are available, load them too.

If not, establish the next concrete step for obtaining them.

TASK 6 — Establish our development workflow

Create a checklist showing:

Completed tasks.

Current task.

Next task.

Known blockers.

Target deliverables.

Keep this updated throughout the project.
22.FINAL INSTRUCTIONS
Remember the broader goal.

I am not just trying to create a coding project for school.

I want to conduct a small but genuine research investigation at the intersection of:

Artificial intelligence.

Computer vision.

Geospatial technology.

Humanitarian mapping.

Algorithmic limitations.

Responsible AI.

Human-in-the-loop decision-making.

The most important question is whether our prioritization strategy actually identifies problematic
building predictions more efficiently than simple baselines.

The project's credibility depends on answering that question with real evidence.

Our target is a complete, reproducible, well-designed prototype within three weeks.

The final product should be something I am proud to demonstrate to researchers, humanitarian
mapping organizations, and potential internship mentors.

Now begin. Start with the technical feasibility review, select the most appropriate dataset and
modeling approach, and immediately move into creating the first working version of MapGap AI.
Do not stop at a high-level project plan.

