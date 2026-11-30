# DATA_DECISION.md: MapGap AI

Decided 2026-11-29. Everything marked **[ran]** was actually executed in this session.
Anything marked **[not verified]** was not tested and should be checked before relying on it.

## Decision
- **Ground truth:** Open Cities AI Challenge, Tier 1 training labels (start with Accra, scene `a42435`).
- **Predictions:** Google Open Buildings v3 polygons over the same scenes (option b).
- **Option (a)** (run a pretrained model) is a stretch goal. **Option (c)** (fine-tune a U-Net) is not needed.

## What was actually tested [ran]
1. **Access.** `source.coop` is blocked by this environment's network proxy, so I couldn't test it here.
   The same dataset is publicly mirrored in Radiant MLHub's S3 bucket and downloaded fine:
   `https://radiant-mlhub.s3.us-west-2.amazonaws.com/open-cities-ai-challenge/`
   (folders `train_tier_1/`, `train_tier_2/`, `test/`, plus `documentation.pdf`).
2. **Format.** STAC 0.8.1 catalog. Each scene comes as one Cloud-Optimised GeoTIFF plus one GeoJSON of
   building polygons. Tier 1 cities: acc, dar, kam, mon, nia, ptn, znz. Tier 2: dar, gao, kin, mah, nia.
3. **Scene `acc/a42435`:** 57,540 × 39,162 px, 4 bands (RGB + alpha), uint8, JPEG-compressed,
   UTM zone 30N (EPSG:32630). **Resolution 3.2 cm/px** (drone imagery). Internal overviews at
   2–32× (32× ≈ 1 m/px). Captured 2018-10-06. 6,647 labelled buildings.
   The full file is 1.1 GB, but **we never download whole scenes**: rasterio reads just the window we need over HTTP.
4. **Labels.** GeoJSON (CRS84 lon/lat). Each building is its own polygon (`building: yes`), so we have
   **real instance ground truth**, which makes instance metrics possible later.
5. **One tile downloaded** into `data/raw/open_cities/acc_a42435/`: a 256 m × 256 m tile resampled to
   0.25 m/px (1024 × 1024), plus its 492 clipped label polygons. It is a dense informal area
   (53% label coverage), exactly the case the project is about.
6. **Google Open Buildings.** Downloadable from Google Cloud Storage (`open-buildings-data` bucket).
   I streamed the 420 MB S2 level-6 file `0fdf` and kept only buildings inside the scene's bounding box:
   14,706 polygons, saved as `data/raw/google_open_buildings/acc_a42435_bbox.csv`.
   Each building has a `confidence` (0.65–0.94 in our tile; v3 seems to only include ≥ 0.65).
7. **Coverage and alignment** (feasibility probe on one tile, not an experimental result):
   - Google Open Buildings covers the tile: 496 predicted vs 492 labelled polygons, similar total area.
   - **There is a consistent shift of about 3–4.5 m** between Google's polygons and the drone labels.
     On 6 random tiles in this scene, the best-fitting shift was always roughly 3.0–4.5 m on one axis
     and 0.5–1.5 m on the other. Correcting it raised the probe IoU from about 0.44–0.53 to about 0.65–0.73.
   - Visual check (`results/probe/probe_acc_a42435_tile0.png`): the labels sit on the drone roofs.
     The Google polygons are shifted, with orange (Google only) on one side of each roof and red (labels only) on the other.

## Why option (b)
- It is real AI output at a real humanitarian scale, made by a model that never trained on these drone labels.
- No GPU, no model setup: data was in hand within one session. That protects the 3-week schedule.
- Per-building confidence gives a confidence feature. It is per *building*, not per pixel, so the spec's
  pixel-uncertainty formula does not apply. We use mean/low-confidence share per tile instead,
  and label it as such.
- Polygons are instances, so "largest region" can use real predicted polygons as well as merged pixel regions.

## Known issues and how we handle them
1. **Shift (registration error).** Uncorrected, IoU mostly measures the 3–4 m shift, not model mistakes.
   Small buildings would suffer most, which links error to coverage just because of the shift.
   Plan: estimate **one constant shift per scene** (grid search, as in `offset.py`), apply it to every
   tile in that scene, write it down, and also report uncorrected results as a sensitivity check.
   This uses labels for *registration only*. The shift never goes into the risk score.
2. **Date gap.** Labels and imagery date from 2018–2019. Google v3 (released 2023) was made from newer
   satellite images; the exact image date per building is **[not verified]**. Some "errors" may be
   real construction or demolition. Disclose this in the report. Optional: compare with Google's
   2.5D Temporal dataset.
3. **Resolution.** Google's outlines come from roughly 50 cm satellite imagery, while the labels were
   traced on 3 cm drone imagery. Google's edges are blockier, which lowers IoU everywhere. Work on one
   common grid (0.25 m or 0.5 m).
4. **Label completeness.** Open Cities labels were made by local mapping teams but may miss buildings.
   Google polygons with no label are "unconfirmed", not proven false positives.

## Licences
- Open Cities imagery: **CC BY 4.0** (from each scene's STAC item). Redistribution is allowed with attribution.
- Open Cities labels: **ODbL-1.0** (from the label STAC item). Attribute OpenStreetMap/Open Cities;
  share-alike applies to derived *databases* of labels.
- The collection-level licence says "various", so **check each scene's own item JSON** before using it.
- Google Open Buildings: **CC BY 4.0 or ODbL v1.0, user's choice** (verified 2026-11-30 on
  https://sites.research.google/open-buildings/ FAQ "How is the data licensed?"). We use it under CC BY 4.0.

## Option (a), not tested
I didn't test a pretrained model here. Hugging Face is also blocked in this environment, and option (b) already
works. Candidates if we want our own pixel probabilities later: HOT's RAMP model (used by fAIr; TensorFlow,
trained in part on African data) or a small torchvision/segmentation-models U-Net. The risks are setup time and
matching drone resolution to what the model expects. Try it only after the MVP works, on Colab.

## Reproduce the download
Python 3.13 venv with `rasterio geopandas shapely pyproj s2sphere matplotlib` (tested: rasterio 1.5.2,
GDAL 3.12.2, geopandas 1.2.0, shapely 2.2.0). Scripts are in `scripts/data_probe/`.
```bash
R=https://radiant-mlhub.s3.us-west-2.amazonaws.com/open-cities-ai-challenge/train_tier_1/acc
mkdir -p data/raw/open_cities/acc_a42435 data/raw/google_open_buildings
cd data/raw/open_cities/acc_a42435
curl -O $R/a42435-labels/a42435.geojson -O $R/a42435-labels/a42435-labels.json -O $R/a42435/a42435.json
cd -
python scripts/data_probe/fetch_tile.py           # reads one 256 m window of the remote COG, clips labels
curl -sS https://storage.googleapis.com/open-buildings-data/v3/polygons_s2_level_6_gzip_no_header/0fdf_buildings.csv.gz \
  | python scripts/data_probe/gob_filter.py -0.2510 5.6070 -0.2320 5.6200 data/raw/google_open_buildings/acc_a42435_bbox.csv
python scripts/data_probe/compare.py              # probe IoU + overlay figure
python scripts/data_probe/offset.py               # shift check on 6 tiles
```
The probe scripts use paths relative to the repo root (`data/raw/`). They are one-off checks; the main
pipeline in `scripts/*.py` reads everything from `config.yaml`. To find the Google file for another city, compute the S2 level-6 cell token of its centre
with `s2sphere`.

## Next data steps
- Pick 3–4 scenes from different neighbourhoods/cities (e.g. 2 Accra, 1 Dar es Salaam, 1 Kampala).
  Whole scenes go to either dev or test.
- Cut about 150–300 tiles (e.g. 128 m at 0.25 m/px), estimate and apply each scene's shift, and save
  matching image, prediction and label masks.

## Update 2026-11-29: 4 scenes, 48 tiles, shift correction [ran]
- Scenes: Accra `a42435` (2018-10-06) and `d41d81` (2019-07-07), Kampala `4e7c7f` (2018-09-17),
  Dar es Salaam `0a4c40` (2017-11-01; imagery licence ODbL-1.0, not CC BY). 12 random tiles each.
  Kampala and Dar add low-density tiles (label coverage 0–15%).
- Skipped Monrovia: its GeoTIFFs say UTM 36N (EPSG:32636), which is the wrong zone for lon −10.8.
- Shift is estimated per scene on 12 grid cells that are **not** evaluation tiles
  (`data_loader.estimate_scene_shift`, `scripts/prepare_predictions.py`):

| Scene | Shift (east, north) | Pooled IoU on registration cells |
|---|---|---|
| acc a42435 | −1.00 m, +3.50 m | 0.484 → 0.652 |
| acc d41d81 | −0.25 m, −0.25 m | 0.568 → 0.571 |
| kam 4e7c7f | +2.00 m, +0.50 m | 0.542 → 0.640 |
| dar 0a4c40 | +3.50 m, +0.25 m | 0.466 → 0.520 |

  The shift is different in every scene, so it has to be estimated per scene.
- **Label gaps are real and large in places.** In `acc_d41d81_r010_c009`, whole blocks of roofs that are clearly
  visible are predicted by Google but missing from the labels. The same happens in `kam_4e7c7f_r007_c004`. So
  "FP" means "not in the labels", not "wrong".
