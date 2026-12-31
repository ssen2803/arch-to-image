# Data

The final system (stages 06 to 08) and the earlier stages (02 to 04) use different data. Only small samples and measurements are in git; the rest is generated or downloaded as described here.

## The final system

| Set | Size | Source | Licence | Where |
|---|---|---|---|---|
| **Building plans drawn by rules** (training) | 32,000: 8,000 each of Roman house, Byzantine house, church, early Islamic house | Generators in [`06_layout_prior/src/`](../06_layout_prior/src) ([`groups_data.py`](../06_layout_prior/src/groups_data.py), which builds on `byz_house.py` and `period_data.py`) | This repository | Rebuilt on every run from a seed; not stored |
| **Real buildings** (test) | 50: Shivta 16, Umm idj-Djimal 19, Pompeii 11, Jordan 4 | Röhl 2010; Butler 1913; OpenStreetMap; [Ahn 2010](https://fount.aucegypt.edu/retro_etds/2528) | Butler: public domain. OpenStreetMap: ODbL, © OpenStreetMap contributors. Shivta: all rights reserved, used here for measuring only. The same holds for the four early Islamic houses in Jordan, which were measured on the plans in a thesis | `data/external/`, which git ignores |
| **Real buildings** (development) | 42: Shivta 20, Pompeii 16, Fustat 6 | Same sources, other buildings; Fustat: Gabriel 1921 | As above | `data/external/` |
| **Larger real buildings**, 30 to 60 m long | 17 for the test: Umm idj-Djimal 12, Jordan 5; 27 for development: Syria 19, Pompeii 8 | Butler 1913 and 1903; Brünnow and Domaszewski 1905; Mau 1899 | Public domain | `data/external/` |
| **Descriptions with plans** | 14 houses: 3 development, 11 test | Butler 1903, 1913, 1920 | Public domain | Quotes inside [`08_reconstruction/src/real_text.py`](../08_reconstruction/src/real_text.py) |
| **Drawings of plans with known walls** | 320 for training, others for tests | Generator in [`07_plan_measure/src/`](../07_plan_measure/src) | This repository | Rebuilt from a seed |
| **Excavation reports with plans** | 44 reports. 14 plans of 11 reports for the measurements, 16 plans of 12 reports for the run of the whole app | *Hadashot Arkheologiyot*, Israel Antiquities Authority | © IAA. Used under written approval: a closed list, manual download, academic use only | Never in the repository: `data/restricted/`, which git ignores. Only counts and averages are published. In one experiment (`06_layout_prior/src/field_tune.py`) a local network also learns from the geometry of these plans, as the approval allows for this project; such weights are never shared |
| **Catalogue of plans and sizes** | Tables | Collected for this project from published books | Facts and measurements only, no drawings | [`period_catalog/`](period_catalog) |
| **Heights of the ground** (only for the picture of the site in its landscape) | 10 files, one square degree each: N29–N33, E034–E036 | [Copernicus DEM GLO-30](https://registry.opendata.aws/copernicus-dem/), 30 m between points | Free, with a notice. The pictures here are produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30 | `data/external/dem/` |

- **Heights are of today.** They show the surface as satellites measured it, not the surface of the period. The app says so next to the picture. No picture of a site needs them: without the files, the other views still work.
- **Unit.** Every plan becomes three masks on a grid of 128 × 128 cells of 25 cm: walls, inside, court. 32 × 32 metres in all.
- **Digitising.** Programs cut the walls out of the scanned plans. An AI coding assistant read the frames, the reference points and the printed sizes off the pages, and compared the results with the scans by eye. The scale comes from a printed size or from the scale bar of the plan. In ten test churches the position of the apse was also read this way.
- **Split.** By building. Training uses only drawn plans, except for its first step (next line). The sizes for the Byzantine generator come from other city blocks of Shivta than the test houses (blocks 5, 9, 10, 18, 25 and 27 were held out).
- **Not hidden.** The first of the four training steps also used 44 real buildings: 38 of Pompeii and the 6 houses of Fustat. So 22 of the 42 development buildings are not new to the model; the 50 test buildings are. I had seen the test plans before the generator was finished, so the test is separate but not blind.
- **Test cases.** Each of the 50 buildings is "excavated" three ways (a trench, a missing part, 5 m squares), which shows 30% to 65% of its walls. Half of the cases also get the errors of a plan reader. Code: [`dig_masks.py`](../06_layout_prior/src/dig_masks.py).
- **Known limitations.** Four building types; no castle, and every training plan shows one building (the app completes the buildings of a site one by one); the generators are rules, so an unusual building is outside of what the model saw.
- **Test buildings in the repository.** The 30 test buildings that may be shared, with their 90 digs: [`samples/real_plans/`](samples/real_plans). One command scores a method on them.
- **Examples in the repository.** [`08_reconstruction/examples/`](../08_reconstruction/examples): a public-domain house and church at Umm idj-Djimal (Butler 1913), a map of the quarter around its east gate from the same book, and a small excavation that I invented, with the report in English and in Hebrew.

To get the heights (355 MB):

```bash
mkdir -p data/external/dem
for t in N29_00_E034 N29_00_E035 N30_00_E034 N30_00_E035 N31_00_E034 N31_00_E035 N32_00_E034 N32_00_E035 N32_00_E036 N33_00_E035; do
  f=Copernicus_DSM_COG_10_${t}_00_DEM
  curl -L -o data/external/dem/$f.tif https://copernicus-dem-30m.s3.amazonaws.com/$f/$f.tif
done
```

## The earlier stages

| Set | Size | Source | Licence | Where |
|---|---|---|---|---|
| **Example reports** | 8 Hebrew texts, 40 elements, 52 relations | Written for this project in the style of *Hadashot Arkheologiyot*. They are not real reports | This repository | [`02_layout_pipeline/examples/`](../02_layout_pipeline/examples) |
| **Generated images** | 600 images, 300 layouts | Stable Diffusion 1.5 + ControlNet-seg, [`build_synthetic.py`](../04_cv_experiment/src/build_synthetic.py) | CreativeML OpenRAIL-M applies to the model | Layouts, labels and `manifest.csv` in [`04_cv_experiment/data/synthetic/`](../04_cv_experiment/data/synthetic); images in release [`data-v1`](https://github.com/ssen2803/arch-to-image/releases/tag/data-v1) |
| **Real drone tiles** | 56 tiles, 800×800, wall polygons | Uziel, Zohar and Jaffe 2026, [10.5281/zenodo.15673668](https://doi.org/10.5281/zenodo.15673668) | MIT | Downloaded; samples in [`samples/real_walls/`](samples/real_walls) |

## Generated images

- **Process.** Random layout (`synth_layouts.py`), checked by the validator of stage 2 → class mask → ADE20K colours → ControlNet, 30 UniPC steps, guidance 7.5 → 512×512 image. The mask is the label.
- **Controlled attributes.** Period (7), context (building or open area), element types (12), sizes in metres, doorways, light (4), diffusion seed (2).
- **Stored per image** in `manifest.csv`: image, label, layout id, seed, prompt, and scores of an external segmenter (`agree_miou`, `HOR_area`, `object_recall`, `HAR`).
- **Filtering.** Black images from the safety filter are retried with seed + 1000. Nothing else is filtered: the two available quality scores disagree with each other (see the EDA).
- **Splits, by layout number.** Ends in 0: validation (60 images). Ends in 5: generated test (60). The rest: training (480).
- **Known limitations.** Noisy labels; colours about 3.6 times more saturated than the real development tiles; walls about twice as thick in the frame; only two diffusion seeds, so 59 of 60 generated test images share a seed with training images. Details: [`notebooks/01_data_exploration.ipynb`](../notebooks/01_data_exploration.ipynb).

## Real drone tiles

```bash
# 552 MB, md5 8a60023104eb2658850b41f0afc5651e
curl -L -o StonesTracker-project.zip "https://zenodo.org/api/records/15673668/files/StonesTracker-project.zip/content"
# extract annotated_tiles/ to 04_cv_experiment/data/real/uziel_extracted/, then:
python 04_cv_experiment/src/prepare_real_walls.py
```

- **Labels.** Wall segments only. Four spellings of the label name in the source all mark walls and are merged. Black no-data areas are ignored.
- **Leakage.** Among the 54 tiles used, 30 pairs overlap (17 by a quarter, 13 at a corner). Two more tiles are second copies of the same photo, labelled again. Tiles are grouped by overlap and split by group: 14 development, 40 test, 2 duplicates removed. Manifest: [`real_walls_manifest.csv`](../04_cv_experiment/annotation/real_walls_manifest.csv).
- **Label consistency.** On the two photos labelled twice, the wall IoU between the two labels is 0.73 and 0.69. Two photos only, annotators unknown.
- **Fingerprint.** SHA-256 of every test image and mask: [`real_walls_test.sha256`](../04_cv_experiment/annotation/real_walls_test.sha256). Deviations from the planned protocol: [`test_set_protocol.md`](../04_cv_experiment/test_set_protocol.md), section 8.
- **Known limitations.** The source does not say which site a tile comes from, so a split by site is not possible. Only walls are labelled.
- **Credit.** Erel Uziel, Motti Zohar, Yitzchak Jaffe, *Semi-automatic detection of building stones and wall segments of archaeological ruins*, Journal of Archaeological Science 185, 2026, 106430.
