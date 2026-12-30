# ArchaeoLayout: from an excavation to a reconstruction that shows its evidence

Course project in **Deep Generative Models**, Holon Institute of Technology (HIT), Fall 2026. Lecturer: Dr. Alexander (Sasha) Apartsin.

An excavation uncovers part of a building. This project takes the excavation report and the excavation plan, completes the building with two networks that I trained (one says where walls are likely, and a diffusion model draws a building from that), raises it in 3D by rules with sources, and paints it for a period that the user chooses. Every part of the result carries its source: found, written, proposed by the model, or a rule.

**Slides:** final talk ([browser](https://ssen2803.github.io/arch-to-image/final.html), [pdf](slides/final.pdf), [pptx](slides/final.pptx)) · [midterm](slides/progress.pdf) · [interim](slides/midterm.pdf) · [proposal](slides/proposal.pdf) — **Earlier results:** [interim experiments](results/interim.md) — **Data:** [data/README.md](data/README.md) — [Hebrew README](README.he.md)

![Visual abstract](visuals/final/fig_flow.jpg)
*Visual abstract. Five stations: read the report, measure the plan, complete the building, raise it in 3D, paint it. New walls come only from station 3, the two networks trained in this project. The report and the plan in this picture were written for the project. All paintings are hypothetical reconstructions.*

## Motivation

Excavation destroys what it uncovers, and most excavations open only part of a building. A drawing of the complete building helps researchers to test ideas and helps museums to explain a site, but today it is made by hand, and the public cannot see which part of it was found and which part was imagined. Image generators make this worse: they fill every gap, and the picture looks like a fact.

## Problem statement

- **Input:** one or more excavation reports (text, Hebrew or English), the excavation plan (image), and a period chosen by the user. A period is never assumed: if the report does not state one, the system asks.
- **Output:** several complete plans of the building, a map of how sure each wall is, a 3D model with a source for every part that can be turned and cut open in the browser, and paintings from a few directions.
- **Constraints:** the networks cannot move a wall that was found; everything runs on one laptop with a 6 GB GPU, because real reports may not leave the computer; one building at a time, up to 30 × 30 m. A plan with several buildings is split and each is completed on its own.
- **Research question:** can a diffusion model that learned building plans complete a partly excavated building, so that the completion is **right**, says **how sure** it is, and **never changes what was found**?

### Input and output example

House XIX at Umm idj-Djimal, published by H. C. Butler in 1913 (public domain). From the report: *"…The ground-plan shows a large arched room, facing west, with three small rooms in a row on the north of it… and with a long narrow room on the south…"*

What the text reader returned (a local language model; a program then checks that every quote is in the text; no manual editing):

```json
[{"kind": "rooms", "v": [14.0], "quote": "It had fourteen rooms"},
 {"kind": "court", "quote": "It occupies the east side of a small court"},
 {"kind": "room", "quote": "a large arched room, facing west", "n": 1, "word": "large"},
 {"kind": "room", "quote": "three small rooms in a row on the north of it", "loc": "N", "n": 3, "word": "small"},
 {"kind": "room", "quote": "a long narrow room on the south", "loc": "S", "n": 1, "word": "narrow"},
 …]
```

![House XIX](visuals/final/fig_house.jpg)
*House XIX. Left: what Butler wrote and drew, with the rooms that the system found for his words. Middle: the house that the system built, cut open. Right: the section he published, which the system did not see, at the same scale. This is an example and not a test, because the house was used while the text reader and the section drawing were developed.*

![The layers of one reconstruction](visuals/final/turn.gif)
*The layers of one reconstruction, in the order of their evidence: found, written, proposed by the networks, added by rules, invented scenery. The excavation in this example was invented for the project, and only the northern side of the house was "dug".*

## Related work

| Work | What it does | What is different here |
|---|---|---|
| [Zhang et al. 2022](https://link.springer.com/article/10.1007/s00371-022-02532-z), the closest I found | Completes the outer contour of ruined buildings (4th to 9th century, southern Turkey) from aerial images. Trained on contours drawn by rules, gives several answers, and suggests where to uncover next. The authors name floor plans as a next step | The rooms inside, walls fixed by an excavation plan, facts from the report, and a measure of how often each proposed wall is right |
| [Karadag 2023](https://doi.org/10.1108/OHI-05-2022-0124) (I could read only the abstract) | A conditional GAN fills in missing parts of plan drawings of early Ottoman tombs, from about 200 buildings | Several building types and periods, several answers instead of one |
| [FloorplanMAE 2025](https://arxiv.org/abs/2506.08363) (abstract only) | Completes a partial floor plan with a masked autoencoder | Ancient buildings, with the errors of real excavation plans |
| [DifFace](https://arxiv.org/abs/2212.06512) (2022), [Whang et al. 2022](https://arxiv.org/abs/2112.02475) | Restore photographs: one network guesses, a diffusion model draws from the guess | The same idea, used for building plans |
| [Versailles-FP 2021](https://arxiv.org/abs/2103.08064) | Finds walls in 500 palace plans of the 17th and 18th century with a U-Net | Excavation plans, where walls are drawn stone by stone and mixed with captions and find spots |

I did not find a work that joins the text of an excavation report, a partial plan, a completion in which every part keeps its source, and a measurement on real buildings. A [project at Georgia Tech](https://cloudhub.research.gatech.edu/node/14) proposes to go from partial descriptions to plans of Greek and Roman buildings; its page reports no results yet.

## Datasets

| Set | Size | Source and licence | Use |
|---|---|---|---|
| Building plans drawn by rules | 32,000: 8,000 each of Roman house, Byzantine house, church, early Islamic house; 32 × 32 m in cells of 25 cm | generator in this repository; room and house sizes measured on published plans | training |
| Real buildings, digitised for this project | 50: Shivta 16, Umm idj-Djimal 19, Pompeii 11, Jordan 4 | Umm idj-Djimal: Butler 1913, public domain. Pompeii: OpenStreetMap contributors, ODbL. Shivta (Röhl 2010) and Jordan: used for measuring only, not distributed | **test**, never trained on |
| Real buildings for development | 42: Shivta 20, Pompeii 16, Fustat 6 | same sources, other buildings | choosing settings and the checkpoint |
| Real excavation reports with plans | 14 plans of 11 reports (12 plans of 9 reports are large enough for the test); text of 44 reports | Israel Antiquities Authority, under written approval. Never in this repository; only averages are published | second test; how much real reports say |
| Descriptions with plans | 14 houses in northern Syria and Umm idj-Djimal: 3 development, 11 test | Butler 1903, 1913, 1920, public domain | test of "a house from words alone" |
| Drawings of plans with known walls | 320 for training, others for tests | generator in [`07_plan_measure`](07_plan_measure) | training the plan reader |

**Split.** The networks of the main test were trained only on drawn plans. One later experiment also learns from pieces of real excavation plans, and it is always tested on plans of other reports. Shivta gives the sizes for the generator from other city blocks than the test houses. **Two honest remarks:** the first training round, which the model continues from, also used 38 other buildings of Pompeii and the 6 houses of Fustat, so 22 of the 42 development buildings are not new to the model (the 50 test buildings are); and I had seen the test plans before the generator was finished, so the test is separate but not blind.

**How a test is made.** Each of the 50 buildings is "excavated" three ways (a trench, a missing part, and 5 m squares) that show 30% to 65% of its walls: 150 tests. Half of them also get the errors of a plan reader: rough edges, missing stones, stains.

**Test buildings you can use.** 30 of the 50 have a licence that allows sharing. They are in this repository with their 90 excavations: [`data/samples/real_plans/`](data/samples/real_plans).

![Data](visuals/final/fig_data.jpg)
*Left: plans drawn by the generator. Right: real test buildings.*

## Models and pipeline

| Station | Model | Trained by me? |
|---|---|---|
| 1. Read the report → facts with quotes | Gemma 4 26B, local (Ollama), closed answer format. A Hebrew report is first translated by the same model, and rules check that every number, direction, unit and negation survived; a sentence that fails twice is left out and shown to the user | no, instructions only |
| 2. Measure the plan → walls in metres | gradient-boosted trees on a graph of ink components, and image rules; a local vision model reads the scale | **yes**, on drawn plans |
| 3. Complete the building → 8 plans | a plain U-Net gives every place the chance of a wall; a diffusion model (DDPM) with the same U-Net starts from this guess and draws complete plans. 8.5 million parameters each; the facts enter through attention, and each fact learns to point at its place | **yes** |
| 4. Raise it in 3D | rules; eleven sheets (one for each period and region), in which every line names its source or says "assumption" ([119 statements, 101 with a source](08_reconstruction/periods/README.md)). The kind of building and its roof are read from the report; the hall of a church or a synagogue, its apse and its columns are found in the plan and get a roof of their own. A gate, an arch and a street with columns are built as such. Domes, lead roofs, pools and paved squares are built only when the report names them; stone vaults also in a Crusader church, by its sheet. A site inside a town gets invented houses around it, marked as mood | no |
| 5. Paint it | Stable Diffusion 1.5 + ControlNet depth, in tiles; people and animals are drawn as smooth bodies first and painted again in enlarged windows. It erases small windows, so the doors and windows of the 3D model are written back. Now and then it writes letters on a dark wall, so a detector looks at every tile, and a tile with writing is painted again | the painter: no, pretrained. The detector: **yes**, one linear layer over CLIP features |

**Why the networks cannot move what was found.** The found walls and the excavated empty area are written back after every denoising step. Only the 3D step touches them: it gives each wall one straight edge. The edge usually shifts by one cell (25 cm) and never by more than half a metre, and the plan with the walls as they were measured is shown beside the model.

**Which plans are shown.** The app draws 32 plans and shows eight. Sixteen start from the plain network's guess at step 700 of 1,000. The other sixteen start earlier, at step 800, from the same guess with smooth noise on it, so they divide the building in other ways. The first plan comes from the usual sixteen and has the best sum of two ranks: how well it fits the written facts, and how similar it is to the others. The other seven are added one at a time, each time the one that stands for the most plans that are not represented yet. A plan with a block of wall thicker than the walls that were found goes to the end of the list. A click builds another one in 3D. The certainty map comes from the plain network, after calibration.

**Between the network and the 3D model.** Proposed walls are drawn again as straight lines. The networks draw dashed walls, so gaps of up to 2.25 m in proposed walls are closed as well. On the 150 excavations this raised the hidden rooms found after the straightening from 35% to 38% (C-1 and C-2 passed). Doors come from a rule, and an opening that the excavation found stays open. Unless a table says otherwise, the scores below are measured on the raw answers of the networks, before this step. ([criteria](08_reconstruction/results/straight/criteria.md))

**From a sentence to a room.** “Three small rooms in a row on the north of it” are three particular rooms of the plan. A program reads from every sentence what it says about a room: its size, shape, number and side of the building, and its relations to other rooms. Then it looks for one assignment that fits all the sentences together, and gives no answer when two fit almost equally well. The app shows the numbered plan, with the name that the report gives to a room, such as L244, and builds the storeys and arches of the report above the rooms that it found.

## Training

| | Diffusion, round 2 | Plain network (baseline) |
|---|---|---|
| Network, start weights, data, masks | the same | the same |
| What is learned | to remove noise (50 steps when it is used) | all walls in one pass |
| Loss | mean squared error of the noise with Min-SNR weights, only on cells that are not given, plus the pointing loss of the facts | binary cross-entropy on the same cells, plus the pointing loss |
| Optimiser | AdamW, learning rate 1e-4, falls to 1e-5 in the last quarter; batch 32; bfloat16; moving average of the weights | the same |
| Augmentation | rotation and mirror; facts dropped at random; excavation-shaped gaps, half of them with reading errors | the same |
| Time and seed | 240 min on an RTX 3050 Laptop (6 GB), seed 0 | 240 min, seed 0 |
| Checkpoint | the best of the hourly copies on the 42 development buildings, fixed before the test | last |

```bash
cd 06_layout_prior                                      # PY = ../.venv/Scripts/python
PY src/train_multi.py  --train --seed 2 --minutes 360   # start: plans of several periods
PY src/train_groups.py --minutes 300                    # four building types, drawn plans only
PY src/train_facts2.py --minutes 300                    # round 1: the facts of the report, each points at its place
PY src/train_facts3.py --minutes 240                    # round 2: excavation-shaped gaps
PY src/train_facts3.py --minutes 240 --regress          # the plain network
```

These two networks were compared in the main test. Then both were trained further for the app, which knows less about the excavation and gets walls that are bent and broken:

```bash
PY src/train_facts4.py --regress --minutes 120 --keep 30                                              # the plain network: only the walls that were found, on a grid of 40 m
PY src/train_facts4.py --regress --minutes 120 --keep 30 --view worn --base plain_v4_s0               # the plain network: the walls are bent and broken
PY src/train_facts4.py --minutes 180 --keep 60 --view worn --base facts_v3_s0 --guess plain_v5_s0_h4  # the diffusion model: the same view, and the guess of the plain network
```

The detector of invented writing learns in three minutes from our own paintings, with and without a pasted faint word (`cd 08_reconstruction`, `PY src/writing_fit.py PAINTINGS`). The layer itself is [in the repository](08_reconstruction/results/painters/writing.json).

## Evaluation

- **Wall-line F1.** Walls are thinned to lines. Precision and recall count line cells within 0.5 m, only where nothing was excavated. Why lines: with the usual cell score, a picture that says "everything is wall" gets 0.62; with lines it gets 0.01.
- **Closed rooms.** One minus the relative error in the number of closed rooms.
- **Hidden rooms found.** The share of rooms outside the excavation that a proposed room overlaps by at least 50%.
- **Is the certainty true?** The app writes one percentage on every proposed wall: how often there is a real wall within 0.5 m. It comes from the plain network, is calibrated on 42 development buildings and checked on 46 of the 50 test buildings ([criteria](08_reconstruction/results/place/criteria_sure.md)). It was off by 4 points over all the walls together, and by 14 points inside one building: in some buildings the network is right more often than in others.
- **Intervals.** Each of the four building groups has the same weight; 90% intervals by bootstrap over buildings.
- **Pass marks first.** Every test has a `criteria.md` that was written before the run. Failed criteria are reported as failed.

```bash
PY src/dev_dig.py facts_v3_s0 facts_v3_s0_h1 facts_v3_s0_h2 facts_v3_s0_h3 && PY src/dev_dig.py choose     # checkpoint, on development buildings
PY src/eval_dig.py extend nearest regress before diffusion && PY src/eval_dig.py llm && PY src/eval_dig.py joint && PY src/eval_dig.py score && PY src/describe_dig.py
PY src/real_dig.py run extend nearest regress before diffusion joint && PY src/real_dig.py score            # real excavation plans (not in the repository): averages only
PY src/why_real.py                                                                                           # error analysis of that result
PY src/app_test.py extend before single app && PY src/app_test.py score                                      # the same 50 buildings, with only what the app knows
```

## Results

### Completing a partly excavated building

| Method | What it does | Wall-line F1 [90%] | Best of 8 answers | Hidden rooms found (raw answers) | Wall drawn / real wall | F1 on real excavation plans |
|---|---|---|---|---|---|---|
| Rule | extend every broken wall in a straight line (written rule) | 0.37 [0.35, 0.39] | – | 2% | 0.9× | 0.44 |
| Look-up | copy the most similar of 32,000 training plans (retrieval) | 0.27 [0.25, 0.29] | – | 14% | 1.8× | 0.30 |
| Language model | Gemma 4 26B draws the rooms after two examples (few-shot) | 0.19 [0.16, 0.21] | – | 6% | 1.3× | not run |
| Plain network | gives every place the chance of a wall (trained by me) | 0.59 [0.57, 0.62] | – | 40% | 1.9× | 0.40 |
| Diffusion, round 1 | trained on random gaps in the walls, not on excavation-shaped ones (trained by me) | 0.46 [0.44, 0.49] | 0.55 | 37% | 1.4× | 0.36 |
| Diffusion | draws a building, starting from noise (trained by me) | 0.50 [0.47, 0.52] | 0.57 | 36% | 1.2× | 0.35 |
| **Both networks** | the plain network guesses, diffusion draws from its guess (trained by me) | 0.60 [0.57, 0.63] | 0.64 | 48% | 1.1× | 0.36 |

150 excavations of 50 real buildings; the language model has one excavation per building and is compared on the same ones. The last column: 8 plans from approved reports that passed all checks of the plan reader, where found walls are hidden again and no facts are given.

![Six methods](visuals/final/fig_methods.jpg)
*Six methods on the same excavation (the median case) and their scores.*

**What happened.** I had predicted that diffusion would not lose to a plain network trained on the same data (V-5). It lost. On the development buildings I found why: its first steps, where the general layout is decided, are its weak part. So the plain network now makes the first guess, and the diffusion model draws a building from it, starting at step 800 of 1000 ([`mean_start.py`](06_layout_prior/src/mean_start.py)). The idea is known from image restoration ([DifFace](https://arxiv.org/abs/2212.06512), Yue and Loy 2022). No network was trained again.

| The diffusion model starts from | F1, 126 development excavations | Hidden rooms found (raw answers) |
|---|---|---|
| noise only | 0.56 | 37% |
| an empty guess | 0.22 | 2% |
| the plain network's guess for another building | 0.32 | 25% |
| the vote of its own answers | 0.57 | 40% |
| **the plain network's guess** | 0.66 | 49% |
| (the plain network alone) | 0.69 | 48% |

The gap that remains between the last two rows fits a known trade-off. The best single guess averages over all the buildings that fit, so it scores well but does not look like a building. A drawing that looks like a building pays for it in the score. Blau and Michaeli proved this for image restoration: an answer drawn at random from the true possibilities has twice the squared error of the best single guess ([CVPR 2018](https://arxiv.org/abs/1711.06077), Theorem 3). My score is not squared error, so this explains the direction of the gap and not its size.

This combination was designed after I had seen the result on the 50 test buildings. Its settings were chosen on 42 other buildings, its pass marks (J-1 to J-5) were written before the run, and it was tested once.

**The same cleaning for every method.** On the raw answers both networks found more hidden rooms than the plain network alone (J-3). That was not a fair comparison. Where the plain network cannot decide, it leaves a solid blot that fills the room, and the app never shows a raw answer: walls are drawn again as thin straight lines and small gaps are closed. So I measured every method again after this cleaning. For the plain network it has one more step, which turns a blot into its centre line ([`straight.py`](08_reconstruction/src/straight.py), [criteria](08_reconstruction/results/straight/criteria_2.md)).

| After the same cleaning | Wall-line F1 | Hidden rooms found | Loose wall ends per 100 m |
|---|---|---|---|
| Rule | 0.37 | 6% | 29 |
| Look-up | 0.28 | 12% | 3 |
| Language model | 0.18 | 1% | 2 |
| Plain network | 0.59 | 45% | 9 |
| Diffusion | 0.50 | 38% | 4 |
| **Both networks** | 0.60 | 49% | 3 |

Both networks minus the plain network: F1 +0.012 [+0.002, +0.024], hidden rooms +0.042 [−0.007, +0.095]. This table describes the main test, it has no pass mark.

The registered test of this question used what the app sees, the walls only. There the plain network scores 0.530 and both networks 0.526; they find 40% and 38% of the hidden rooms. Neither difference is clear (C-3: −0.022 [−0.059, +0.015], C-4: +0.004 [−0.007, +0.014]). The best of eight drawings is not closer to the truth than the best of eight thresholds of the plain network (−0.015 [−0.025, −0.005], C-5). So for one answer a plain network with a simple cleaning rule is about as good.

![Certainty](visuals/final/fig_sure.jpg)
*Left: how likely each proposed wall is. Right: what the app said, and how often a wall was really there.*

**On real excavations.** On 12 plans of real excavations it was too high: it said 50% on average, and the wall was there in **26%** of the places. The app says so next to the number. When the user outlines the excavated ground, it said 52% and the wall was there in 33%. Only averages are published, because these plans are not in the repository.

**53 pass marks were written before the runs: 29 were met and 24 were not.** The ones that were not met are part of the result: they say what the networks do not add.

<details>
<summary><b>Every pass mark, its result and its 90% interval</b> (click to open)</summary>

| | Criterion, written before the run | Result | |
|---|---|---|---|
| V-1 | diffusion, round 2 minus round 1: at least 0.03 | +0.031 [+0.019, +0.043] | passed |
| V-2 | diffusion minus the rule: at least 0.05 | +0.130 [+0.101, +0.157] | passed |
| V-3 | diffusion minus the look-up: at least 0.05 | +0.222 [+0.192, +0.252] | passed |
| V-4 | diffusion minus the language model: at least 0.05 | +0.304 [+0.264, +0.344] | passed |
| V-5 | diffusion not worse than the plain network by more than 0.02 | −0.095 [−0.121, −0.072] | **failed** |
| V-6 | closes rooms better than the plain network | −0.019 [−0.044, +0.007] | **failed** |
| V-7 | walls that all eight answers share are there in at least 85% of the places | 91% | passed |
| J-1 | both networks minus diffusion alone: at least 0.05 | +0.100 [+0.075, +0.128] | passed |
| J-2 | both networks not worse than the plain network by more than 0.02 | +0.005 [−0.006, +0.017] | passed |
| J-3 | both networks find more hidden rooms than the plain network | +0.082 [+0.036, +0.133] | passed |
| J-4 | best of the eight answers minus the plain network: at least 0.03 | +0.049 [+0.037, +0.063] | passed |
| J-5 | both networks: walls that all eight answers share are there in at least 85% of the places | 77% | **failed** |
| D-1 | real plans, diffusion minus the look-up: at least 0.05 | +0.049 [−0.030, +0.131] | **failed** |
| D-2 | real plans, diffusion minus the rule: above 0 | −0.091 [−0.154, −0.024] | **failed** |
| D-3 | real plans: walls that seven or more answers share are there in at least 70% of the places | 75% | passed |
| W-1 | as in the app, both networks minus diffusion alone: at least 0.03 | +0.094 [+0.079, +0.109] | passed |
| W-2 | as in the app, both networks minus the rule: at least 0.05 | +0.199 [+0.176, +0.222] | passed |
| W-3 | as in the app, walls that all eight answers share are there in at least 85% of the places | 69% | **failed** |
| W-4 | as in the app, both networks not worse than the plain network by more than 0.02 | −0.014 [−0.021, −0.006] | **failed** |
| W-5 | as in the app, both networks find more hidden rooms than the plain network | −0.003 [−0.053, +0.049] | **failed** |
| C-1 | closing the gaps in proposed walls before they are shown finds more hidden rooms: above 0 | +0.031 [+0.009, +0.055] | passed |
| C-2 | the same step does not move the walls away from their place: F1 falls by at most 0.01 | +0.006 [+0.001, +0.011] | passed |
| C-3 | after the same cleaning, both networks find more hidden rooms than the plain network: above 0 | −0.022 [−0.059, +0.015] | **failed** |
| C-4 | after the same cleaning, the plain network alone scores higher than both networks: above 0 | +0.004 [−0.007, +0.014] | **failed** |
| C-5 | best of eight drawings minus best of eight thresholds of the plain network: above 0 | −0.015 [−0.025, −0.005] | **failed** |
| R-1 | 12 real plans: the training on broken walls helped the plain network: above 0 | −0.049 [−0.092, −0.001] | **failed** |
| R-2 | 12 real plans, as in the app: both networks not worse than the rule by more than 0.05 | −0.054 [−0.108, −0.014] | **failed** |
| F-1 | real plans of reports it had not seen: a short training on other real plans helped the plain network: above 0 | −0.005 [−0.032, +0.031] | **failed** |
| F-2 | the same: the adapted network minus the rule: above 0 | −0.027 [−0.078, +0.034] | **failed** |
| F-3 | the adapted network on the development buildings, without and with facts: a drop of at most 0.01 | −0.053, −0.022 | **failed** |
| F-4 | as F-2, when the user has drawn a line around the excavated ground and the rule knows it too: above 0 | +0.121 [+0.021, +0.206] | passed |
| A-1 | second round of that training, with the line: it helped the proposal that the app shows first: above 0 | +0.021 [−0.011, +0.060] | **failed** |
| A-2 | the same: that proposal minus the simple rule, which gets only the walls and is stronger that way: above 0 | −0.003 [−0.052, +0.033] | **failed** |
| O-1 | 150 excavations, as in the app: that line helps both networks: above 0 | +0.022 [+0.007, +0.037] | passed |
| O-2 | 12 real plans: the same | +0.043 [−0.017, +0.097] | **failed** |
| K-1 | the eight plans that the app shows, new minus old: distance of the set from the real building, lower is better: below 0 | −0.097 [−0.115, −0.078] | passed |
| K-2 | the first of them, new minus old: F1 falls by at most 0.02 | −0.005 [−0.011, +0.000] | passed |
| K-3 | hidden rooms that at least one of the eight has, new minus old: above 0 | +0.039 [+0.013, +0.064] | passed |
| K-4 | they look like buildings: a solid block of wall in at most 5% of them, and at most 1.25 times the loose wall ends | 34% of the plans; 4.5 loose ends, old 3.9 | **failed** |
| K-5 | distance of the set, new minus the plain network with the same kind of noise: below 0 | +0.067 [+0.048, +0.088] | **failed** |
| K-6 | loose wall ends per 100 m, new minus the plain network with noise: below 0 | −19.1 [−20.2, −18.0] | passed |
| K-7 | hidden rooms that at least one of the eight has, new minus the plain network with noise: above 0 | −0.028 [−0.081, +0.028] | **failed** |
| G-1 | a square of 5 x 5 m where the plain network is least sure, minus a random square: F1 of the ground that neither opened: above 0 | +0.019 [+0.010, +0.029] | passed |
| G-2 | the same, on all the ground that was not excavated at first: above 0 | +0.031 [+0.022, +0.041] | passed |
| G-3 | what that square improves, divided by what a random square improves: at least 1.2 | 1.56 | passed |
| S-1 | the app's percentage is off by at most 10 points on average, in five equal groups of walls | 4 points | passed |
| S-2 | that percentage tells right from wrong walls better than counting answers: AUC +0.02 | +0.043 [+0.027, +0.059] | passed |
| U-1 | 12 real plans: that percentage, calibrated again with how broken the found walls are, is off by at most 10 points; each report is tested with a calibration that did not see it | 8 points, before 24 points | passed |
| U-2 | the same calibration on published buildings, development and test: off by at most 10 points | 6, 2 points | passed |
| U-3 | 12 real plans: it tells right from wrong walls no worse than before: AUC falls by at most 0.02 | 0.697 → 0.663 | **failed** |
| E-1 | 12 real plans: that percentage, lowered by the same step for every wall, is off by at most 10 points; the step comes from the other reports only | 6 points, before 24 | passed |
| E-2 | the same, when the user outlined the excavated ground | 6 points, before 19 | passed |
| E-3 | inside one plan the step brings the percentage closer to the truth, with the outline and without it: both above 0 | 6.2 [0.0, 11.1] points; without the outline 10.8 [0.0, 19.2] | **failed** |

</details>

Criteria and all numbers: [`criteria.md`](06_layout_prior/results/dig_v3/criteria.md), [`criteria_joint.md`](06_layout_prior/results/dig_v3/criteria_joint.md), [`results.json`](06_layout_prior/results/dig_v3).

### The same test with what the app really knows

In the test above the networks are also told which ground was excavated and found empty. A published plan does not say that. So the app gives them less: the found walls, and the rooms that these walls close on all sides. The plain network was trained for two more hours on exactly this view, on a grid of 40 m. The pass marks (W-1 to W-5) were written before the run ([criteria](06_layout_prior/results/app_v4/criteria_2.md)).

| Method | Wall-line F1 | Best of 8 answers | Hidden rooms found (raw answers) | F1 on 12 real excavation plans |
|---|---|---|---|---|
| Rule | 0.33 | – | 2% | 0.34 |
| Diffusion, round 2, from noise | 0.43 | 0.52 | 29% | 0.27 |
| Plain network, trained on this view | 0.54 | – | 36% | 0.29 |
| **Both networks** | 0.53 | 0.57 | 36% | 0.29 |

Two more ideas did not clearly help on the development buildings and are not used: a diffusion model that also sees the guess of the plain network, as in [Whang et al. 2022](https://arxiv.org/abs/2112.02475) (+0.002 [−0.002, +0.006]), and a guess that is averaged over eight directions of the same excavation (+0.001 [−0.004, +0.006]).

### Do the eight plans show what is not known?

A trench leaves more than one possible building, so the app shows eight plans. At first they were the eight that were most alike, and they were almost the same plan. Now they differ. The measure is the Generalized Energy Distance ([Kohl et al. 2018](https://arxiv.org/abs/1806.05034)), with 1 − IoU of the walls as the distance. It is low when the eight plans are close to the real building and different from each other. Two more conditions: the first plan must not get worse, and the plans must still look like buildings. The way was chosen on the development buildings and tested once ([how it was chosen](06_layout_prior/results/options/notes.md), [criteria](06_layout_prior/results/options/criteria.md)).

| Which eight plans | Distance of the set from the real building | F1 of the first plan | Hidden rooms in at least one of them | Plans with a block of wall over 1.5 m thick | Loose wall ends per 100 m |
|---|---|---|---|---|---|
| The eight most alike of 32 (the earlier app) | 1.062 | 0.533 | 51% | 32% | 3.9 |
| **Eight that differ, from 16 usual and 16 varied** | 0.965 | 0.528 | 55% | 34% | 4.5 |
| The plain network alone, with the same kind of noise | 0.898 | 0.493 | 58% | 63% | 23.5 |
| The real buildings |  |  |  | 37% | 5.7 |

Against the old way the distance changed by −0.097 [−0.115, −0.078], the first plan by −0.005 [−0.011, +0.000], and the share of hidden rooms that at least one plan has by +0.039 [+0.013, +0.064].

**It is in the app although one of my own conditions failed (K-4).** I had allowed blocks of wall in 5% of the plans, and there are 34%. That number came from the development buildings, whose walls are thin. In the test buildings the real hidden walls have such blocks in 37% of the excavations, so the right answer would have failed too. I saw this mistake only after the test. A block now means a wall thicker than all the walls that were found.

**What diffusion adds here, and what it does not.** By this measure the plain network with noise describes the unknown better: +0.067 [+0.048, +0.088] (K-5 failed). Hidden rooms in at least one of the eight: −0.028 [−0.081, +0.028], not a clear difference. What diffusion adds is plans that look like buildings: 4.5 loose wall ends per 100 m instead of 23.5. Each plan is also closer to the real building: the mean F1 of the eight is 0.50 against 0.46. That last comparison was not registered.

### Where to dig next?

If the system knows where it is not sure, it can say where another square would help most. Zhang et al. (2022) also suggest where to uncover next, for the outer contour of a ruin. To test this on rooms, a new square of 5 × 5 m is opened in the real building, its walls are added to what is known, and the plain network completes the plan again ([criteria](06_layout_prior/results/next_dig/criteria.md), [`next_dig.py`](06_layout_prior/src/next_dig.py)).

![Where to dig next](visuals/final/fig_next.jpg)

*House III, Umm idj-Djimal (H. C. Butler, public domain), the test excavation whose gain is the median among the 89 that may be shown. Blue: walls that were found. White: excavated ground. Orange: the chance of a wall, by the plain network. Thin line: real walls that are still hidden. Left: the square that the system advises. Right: after it was opened in the real building. The score goes from 0.58 to 0.66.*

| How the square is chosen (126 development excavations) | F1 after the square, minus before | Minus a random square |
|---|---|---|
| A random square inside the building | +0.074 |  |
| What the square says about the rest, according to the drawings of the diffusion model (my first idea) | +0.086 | +0.012 [+0.001, +0.023] |
| Where most walls are expected | +0.089 | +0.015 [+0.006, +0.024] |
| Where the drawings disagree | +0.101 | +0.027 [+0.016, +0.038] |
| **Where the plain network is least sure** | +0.106 | +0.032 [+0.024, +0.040] |

My first idea lost to the simplest map, so the simplest map was tested. On the 150 test excavations the advised square improved the score by 0.086 and a random one by 0.055, 1.56 times as much (+0.031 [+0.022, +0.041]; G-2). On ground that neither square opened the difference is +0.019 [+0.010, +0.029] (G-1). The app marks this square on the certainty map, when the user has outlined the excavated ground. It speaks only about wall lines, not about what an archaeologist is looking for.

### What each input gives

The same 50 buildings, each with a new excavation that is drawn as a plan and read by the plan reader. First column: how close the whole building is to the real one (F1 of walls within 0.5 m, after the best alignment). Second: wall lines in the part that was not excavated.

| Input | Whole building | Not excavated |
|---|---|---|
| report text only | 0.53 | – |
| plan only | 0.75 | 0.41 |
| **plan and text** | 0.78 | 0.47 |

The text also helps where nothing was excavated: +0.06 [0.03, 0.09], most at Pompeii and in Jordan, and not at all for the Byzantine houses. **One of five pass marks failed:** of the walls that appear in at least 90% of the proposals, 80% are really there, and I had asked for 85%. So the app does not present this count as a probability. The percentages that it shows were calibrated on other buildings. [Criteria and results](08_reconstruction/results/plan_input/criteria_2.md).

### The other stations: text, plan reader and painting

- **Which room does a sentence describe?** On 44 real buildings **89%** of the rooms that the program named were the right ones, and it found **71%** of all the rooms. With dimensions in the text 96% of the answers were right. Taking only the written side of the building gives 67%, and the local language model, which got the same table of rooms, 59%. All 4 pass marks were met. **The sentences were written by a language model that saw the sizes and places of the rooms, not by archaeologists.** ([criteria and results](08_reconstruction/results/match/criteria.md))
- **Does the painter keep the building?** The painting keeps **98%** of the building's edges that the 3D view has.
- **People and animals.** In the first round an independent detector recognised people in 88% of the close-ups, and sheep in only 25% (failed, pass mark 70%): the painter got animals that were built of 12.5 cm steps, and gave them spiky coats. Now it gets smooth figures with their shadows ([`figures.py`](08_reconstruction/src/figures.py)), and repaints them in enlarged windows. In new paintings of the same two invented sites it recognises people in **80%** and sheep or goats in **35%** (people passed, animals failed again).
- **Reading scanned plans with solid black walls** (20 plans of 1913, scale given): median F1 of the wall lines **0.96**.
- **Reading the plans of modern reports**, where walls are mostly drawn stone by stone, checked by a person with yes/no questions: walls right 8, nothing extra 12, walls continuous 10, all of them 8, of 14. The user can therefore correct the walls in the app with a brush.

![Four periods](visuals/final/fig_periods.jpg)
*One plan, four periods. The walls stay; stone, roof, plants, animals and dress change. An invented report.*

![Church](visuals/final/fig_church.jpg)
*A church at Umm idj-Djimal: the plan that the system received, the front as H. C. Butler restored it in 1913 (public domain), and the front that the system built. The three columns were marked by hand. Wall height and roof slope are rules measured on sections in the same book. The windows are a rule too, about one every 3.5 m, so it is chance that both fronts have two. This is an example and not a test.*

![The church in its landscape](visuals/final/fig_land.jpg)
*The same church in its landscape, painted from the 3D model. The hills are real: their shape comes from a height map of today's surface. The fields, the flock, the plants and the people are scenery, chosen from the sheet of the period. The painting kept 10 of the 12 doors and windows that can be measured in this view.*

## Experiments that led here, including those that failed

| Experiment | Test | Result | Verdict | What it changed |
|---|---|---|---|---|
| [Sizes of Byzantine houses in the generator](06_layout_prior/results/period_v1/criteria.md) | 16 houses of Shivta, against a generator without sizes | +0.067 [+0.057, +0.077] | passed | sizes from publications stay in the generator |
| [One model with a period label](06_layout_prior/results/multi_v1/criteria.md) | same houses, against the Byzantine model | −0.082 [−0.090, −0.074] | **failed** | trained longer; the label itself changed almost nothing |
| [Four building groups with a label](06_layout_prior/results/groups_v1/criteria.md) | 50 real buildings, right label against no label | −0.005 [−0.010, −0.001] | **failed** | no period name goes into the network; the period only sets the look |
| [Facts of the report as a condition](06_layout_prior/results/facts_v1/criteria.md) | 16 houses, with facts against without | +0.021 [+0.015, +0.027] | **failed**, 0.03 was needed | each fact has to point at its place |
| [Every fact points at its place](06_layout_prior/results/facts_v2/criteria.md) | 50 buildings, with facts against without | +0.039 [+0.032, +0.047] | passed | **round 1** of the final model |
| [Facts as sparse as in real reports](06_layout_prior/results/facts_sparse/criteria.md) | same buildings, facts thinned like 44 approved reports | +0.010 [+0.006, +0.013] | **failed**, 0.010 was needed | the app asks for the outer dimensions |
| [A house from words alone](08_reconstruction/results/real_text/criteria.md) | 11 houses that Butler described and drew; chance is 0.50 | rank 0.43 | **failed**, 0.70 was needed | text without dimensions is labelled “illustration only” |
| [Rooms with dimensions are placed first](08_reconstruction/results/text_to_plan/criteria_5.md) | facts in the generated reports of 16 real houses | 63 of 93 drawn, 44 before | passed; wall area **failed** (1.26 of the real one, 1.20 allowed) | used when the report gives dimensions |
| [Does the painter keep the building?](08_reconstruction/results/fidelity/criteria_2.md) | edges of the 3D view found in the painting | 98% kept | passed | painted in tiles, guided by depth |
| [People and animals](08_reconstruction/results/figures/criteria.md) | recognised by an independent detector | people 88%, sheep 25% | people passed, sheep **failed** | the painter now gets smooth bodies with a shadow, and every person has a window of their own |
| [People and animals, round 2](08_reconstruction/results/figures/criteria_2.md) | new paintings of the same two invented sites | people 80%, sheep or goats 35%, empty ground 0% | **failed** D2; passed D1, D3 | no third round |
| [Walls from scanned plans](08_reconstruction/results/read_scans/criteria.md) | 20 plans of 1913 with solid black walls, against geometry that I checked by eye | median F1 0.96; 18 of 20 above 0.75 | passed | pieces of a section drawn beside the plan were read as walls in 8 plans; they are now filtered out |
| [What the model is told about empty ground](08_reconstruction/results/place/notes.md) | 42 development buildings, whole chain of the app: “everything between the walls was excavated” against “only what the plan shows” | 0.37 → 0.49 | a choice on development data, no pass mark | an empty area on a plan counts as unknown |
| [Several buildings on one plan](08_reconstruction/results/compound/criteria.md) | 20 invented sites: is each wall given to the right building? | 89% of the walls | **failed**, 90% was needed | the user can correct the split |
| [Reports in Hebrew](08_reconstruction/results/hebrew/criteria.md) | 12 paragraphs in both languages, translated on this computer | 100% of the facts survive the translation | passed | one date turned from CE into BCE; dates and period names are now checked by rules, like numbers and directions |
| [Long reports: in parts or at once](08_reconstruction/results/long/criteria.md) | 4 short reports hidden in 20,000 characters of other text | 28 of 28 facts at once, 27 in parts | **failed**: parts are not better | a report is split only when it does not fit the window of the language model |
| [Which room does a sentence describe?](08_reconstruction/results/match/criteria.md) | 44 real buildings, sentences written by a language model, without dimensions | 89% of the answers right, 71% of the rooms found; by the written side alone 67% and 53% | passed | the app numbers the rooms that the report describes |
| [Doors and windows in the painting](08_reconstruction/results/openings/criteria.md) | 220 openings in 22 paintings of the app; the judges are a language model that sees images | 38% kept by the painter, 96% after they are written back | passed | they are written back after the painting |
| [A larger painting model, SDXL](08_reconstruction/results/painters/criteria.md) | six views, three judges each; the judges are a language model that sees images | Stable Diffusion 1.5 was nicer in 18 of 18 answers | **failed** P-3; passed P-1, P-2, P-4 | Stable Diffusion 1.5 stays |

The numbers of the older experiments use the older, softer score (cells within 0.5 m), so they cannot be compared with the table above. The interim stage (a top-down image from the text, hallucination scores, wall segmentation on drone photos) is in [`results/interim.md`](results/interim.md).

## Error analysis

### Why the networks lose their advantage on real excavations

On the 50 published buildings the networks are far better than the simple rule that extends broken walls. On eight plans of real excavations they are not. I checked the possible causes one by one, after the verdict ([`why_real.py`](06_layout_prior/src/why_real.py), averages only):

| Suspected cause | | What the check showed |
|---|---|---|
| The networks propose too many walls | no | precision 0.44, the rule 0.44; what is missing is recall: 0.43 against 0.52 |
| Real excavations are small | no | on parts of 9 m of the development buildings the plain network still wins, 0.79 against 0.69 |
| Real buildings stand at an angle | no | the training plans have every angle |
| The measured walls are thick and broken | partly | such walls lower the plain network from 0.71 to 0.60 on the development buildings |
| Real plans look different | yes | 0.8 wall ends per metre against 0.1; 74% of the wall line is straight against 99% |

A published plan shows one clean building. The plan of an excavation shows what was left of several: robbed walls, walls of other periods, single stones. The networks had never seen that. I tried four things. All were measured on the same 12 plans from 9 reports, so these are not independent tests.

| What I tried | Change of F1 on the real plans | Verdict | What happened with it |
|---|---|---|---|
| **Train on broken walls** ([criteria](06_layout_prior/results/app_v4/criteria_3.md)). Two more hours on drawn plans whose walls were bent, broken, thickened and partly missing. No real plan was used | −0.049 [−0.092, −0.001] | failed (R-1) | in the app: on broken walls of the development buildings it is better, 0.65 → 0.69 |
| **Adapt to real plans** ([criteria](06_layout_prior/results/app_v4/criteria_4.md)). A thousand short steps; half of every batch is pieces of the approved plans. Each report was tested with a network that did not see it | −0.005 [−0.032, +0.031] | failed (F-1) | not used: it also forgot whole buildings (F-3) |
| **Adapt more gently** ([criteria](06_layout_prior/results/app_v4/criteria_6.md)). Only 60% of the change in the weights ([Wortsman et al. 2022](https://arxiv.org/abs/2109.01903)), with the line of the next row | +0.021 [−0.011, +0.060] | failed (A-1) | not used |
| **Say which ground was excavated** ([criteria](06_layout_prior/results/app_v4/criteria_5.md)). An empty place on a plan can also mean that nobody dug there, so the user draws a line around the excavation | +0.043 [−0.017, +0.097] | failed (O-2). On the 150 test excavations +0.022 [+0.007, +0.037], passed (O-1) | the app recommends it |

As the app works, both networks together get 0.29 on these plans, and the simple rule 0.34 (R-2 failed). The best that I saw is the adapted plain network when the excavated ground is outlined: 0.43. The rule gets 0.31 with the outline (F-4 passed) and 0.35 without it. So on real excavations I do not claim that the networks beat the simple rule. The app warns that its percentages are too high there, and next to the eight proposals of the networks it offers one that uses only the rule. The Antiquities Authority approved training a local model on the geometry of these plans, for this project only. Such weights are not published.

### Where the system goes wrong

![Failures](visuals/final/fig_fail.jpg)
*What failed and what changed because of it. Right: a weak case; nine of ten cases score higher.*

| Error | When it happens | What the system does about it |
|---|---|---|
| A typical building instead of the real one | few walls were found, or the shape is unusual | the certainty map is pale there; the app shows the other proposals |
| Right rooms in the wrong places | text without a plan: reports say what was found and rarely where | the app asks for a plan or for dimensions; without them the result is labelled "illustration only" |
| Missing walls inside the excavated part | the system was told that an empty area on the plan was excavated, although nobody knows that | only walls, labelled floors and rooms closed on all sides count as known; the user can draw a line around the ground that was excavated |
| Wrong walls from a published plan | drawings of single stones, several periods in one drawing | the user removes or adds walls before the completion |
| Unclear animals, odd small shapes | small objects in the painting | people and animals are drawn smooth and painted again in enlarged windows. The user can also ask for another version of the painting |
| Things that are not in the model: a hut on a field fence, tiny people | the painter turns an unclear shape into something that it knows; the hut was a bush that stood on the fence | the 3D scene has fewer unclear shapes: no bush on a fence, straight edges and shadows. The empty scene is painted first and the figures are added last. Open ground, flat roofs and walls start later in the painting, so the painter has less freedom there; before that it drew faint arches on plain walls. [What was tried](08_reconstruction/results/painters/notes.md) |
| Faint marks that belong to no building: a pale stock-photo watermark, a violet stain beside a window | habits of the pretrained painter; with one particular noise seed the watermark came in every tile | another seed, and a look after the painting: a small layer on top of the vision model of the safety filter, trained on words that we pasted on our own paintings, checks every tile, and a tile with writing is painted again (`writing.py`). If writing may be left, the app says so, and the user can pick one of five versions. Moving the tiles at every step, as in [SpotDiffusion](https://arxiv.org/abs/2407.15507), was tried on one picture: the watermark stayed. After the painting the brightness and the hue of the walls are held close to the 3D picture |

## The app

```bash
start_app.bat            # Windows; opens http://127.0.0.1:8808 (nothing leaves the computer)
start_demo.bat           # the same app for a talk: it lists only the demonstration sites
```

[A recorded demonstration](slides/demo.mp4): a minute and a half, with English captions.

A report goes in as a PDF, a Word file or text. The plan is a picture, or a part of a page that the user marks. The period is chosen, and the reconstruction comes out. When the report gives a map reference, the hills around the building are the real ones, from a public height map of today's surface. Four examples are included: an invented excavation, the same excavation with a Hebrew report, and a house and a church published in 1913. The 3D model turns in the browser: it can be cut at any height to see the rooms, coloured by source, and stripped down to what was found, and a click on any part says what it rests on. In the view by source, a proposed wall is a darker orange when it is more likely. A click says how often a wall like this one was really there, measured on 42 development buildings. The result can be saved as one HTML file with the paintings, the source of every part, the quotes and the limits ([an example](slides/report_demo.html), in Hebrew), and the 3D model as another.

![The app](visuals/final/fig_app.jpg)
*The app (in Hebrew).*

## Reproduce

Tested on Windows 11, Python 3.12, RTX 3050 Laptop 6 GB and 32 GB of memory, about 15 GB of it for the language model. Training takes 23 hours for the diffusion model and 8 for the plain network. The whole chain was not repeated from zero after the last change.

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install xformers==0.0.35 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -r requirements.txt
ollama pull gemma4:26b                                   # station 1 and the language-model baseline
```

**A quick check without a GPU and without weights:** `cd 06_layout_prior && ../.venv/Scripts/python src/samples.py score` scores the simple rule on the 30 real buildings that are in the repository.

Tests: 471 (02: 71, 03: 56, 04: 29, 06: 145, 07: 45, 08: 125). None needs a GPU.

```bash
for d in 02_layout_pipeline 03_controlled_generation 04_cv_experiment 06_layout_prior 07_plan_measure 08_reconstruction; do (cd $d && ../.venv/Scripts/python -m pytest tests -q); done
```

One building without the app:

```bash
cd 08_reconstruction
PY src/from_report.py my_house examples/dig/report_1.txt --plan examples/dig/plan_image.png    # facts, completion, 3D model
PY src/paint_period.py my_house --period byzantine_negev --view house                          # painting; results in out/reports/my_house
```

Slides and this file are built from the result files: `cd slides/src && python build_decks.py final readme`, then `node export.mjs final` and `pwsh make_pptx.ps1 -Name final`.

**What is not in the repository:** the trained weights (on request, but never weights that learned from the approved plans), the scanned books, and everything that comes from the Israel Antiquities Authority.

## Repository structure

| Folder | Content |
|---|---|
| [`06_layout_prior/`](06_layout_prior) | **the trained model:** plan generator, diffusion, baselines, tests on real buildings, criteria and results of every experiment |
| [`07_plan_measure/`](07_plan_measure) | reading walls from excavation plans, human check |
| [`08_reconstruction/`](08_reconstruction) | the system: text reader, completion, 3D, painting, period sheets, app, examples |
| [`02_layout_pipeline/`](02_layout_pipeline), [`03_controlled_generation/`](03_controlled_generation), [`04_cv_experiment/`](04_cv_experiment) | the interim stage: text → layout → top-down image → measurement |
| [`01_literature_review/`](01_literature_review) | review of 35 works |
| [`05_presentation/`](05_presentation) | goal and plans (Hebrew) |
| [`data/`](data), [`results/`](results), [`notebooks/`](notebooks), [`visuals/`](visuals) | documentation of the data with samples, interim results, exploration, figures |
| [`slides/`](slides) | proposal, interim, midterm and final slides; sources in `src/` |

What each source file does is listed in `src/README.md` of the last three stages: [06](06_layout_prior/src/README.md), [07](07_plan_measure/src/README.md), [08](08_reconstruction/src/README.md). [`tools/`](tools) builds these lists and checks that nothing restricted is about to be published. Documentation inside the stage folders is in Hebrew.

## Team

**Sean Geller Yanovich** (one-person team): problem definition, literature review, data, implementation, training, evaluation, documentation. AI coding assistants were used for implementation and drafting; the results were produced by the code in this repository.

## Licence, citation and credits

Code and generated data: [MIT](LICENSE). **Buildings:** H. C. Butler, *Syria* (Leiden 1913, 1920) and *Architecture and other arts* (New York 1903), public domain; Pompeii © OpenStreetMap contributors, [ODbL](https://opendatacommons.org/licenses/odbl/); C. Röhl, *Shivta* (Cologne 2010), measured only. **Ground heights:** produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30. **Pretrained models:** [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and [ControlNet depth](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth) (CreativeML OpenRAIL-M), Gemma 4 26B (Apache 2.0). Only for tests: [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) (Apache 2.0), which looks for the painted figures, and a larger painter, [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (CreativeML Open RAIL++-M) with [ControlNet depth](https://huggingface.co/xinsir/controlnet-depth-sdxl-1.0) (Apache 2.0) and [a corrected VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) (MIT). **Period sheets:** sources are named in every line of [`08_reconstruction/periods/`](08_reconstruction/periods). No text, plan or photo of the Israel Antiquities Authority is included.
