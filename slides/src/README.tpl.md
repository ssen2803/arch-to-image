# ArchaeoLayout: from an excavation to a reconstruction that shows its evidence

Course project in **Deep Generative Models**, Holon Institute of Technology (HIT), Fall 2026. Lecturer: Dr. Alexander (Sasha) Apartsin.

An excavation uncovers part of a building. This project takes the excavation report and the excavation plan, completes the building with two networks that I trained (one says where walls are likely, and a diffusion model draws a building from that), raises it in 3D by rules that name their source or say that they are an assumption, and paints it for a period that the user chooses. Every part of the result carries its source: found, written, proposed by the model, or a rule.

**Slides:** final talk ([browser](https://ssen2803.github.io/arch-to-image/final.html), [pdf](slides/final.pdf), [pptx](slides/final.pptx)) · [midterm, 16 December](slides/progress.pdf) · [interim, 1 December](slides/midterm.pdf) · [proposal](slides/proposal.pdf) — **Summary on one page:** [release 1.0.0](https://github.com/ssen2803/arch-to-image/releases/tag/v1.0.0) — **Post:** [nine places in Jerusalem](posts/nine_places/README.md) — **Results:** [tables of the final system](results/final.md), [interim experiments](results/interim.md) — **Data:** [data/README.md](data/README.md) — [Hebrew README](README.he.md)

![Visual abstract](visuals/final/fig_flow.jpg)
*Visual abstract. Five stations: read the report, measure the plan, complete the building, raise it in 3D, paint it. New walls come only from station 3, the two networks trained in this project. The report and the plan in this picture were written for the project. All paintings are hypothetical reconstructions.*

## Motivation

Excavation destroys what it uncovers, and most excavations open only part of a building. A drawing of the complete building helps researchers to test ideas and helps museums to explain a site, but today it is made by hand, and the public cannot see which part of it was found and which part was imagined. Image generators make this worse: they fill every gap, and the picture looks like a fact.

## Problem statement

- **Input:** one or more excavation reports (text, Hebrew or English), the excavation plan (image), and a period chosen by the user. A period is never assumed: if the report does not state one, the system asks.
- **Output:** several complete plans of the building, a map of how sure each wall is, a 3D model with a source for every part that can be turned and cut open in the browser, and paintings from a few directions.
- **Constraints:** the networks cannot move a wall that was found; everything runs on one laptop with a 6 GB GPU, because real reports may not leave the computer; one building at a time, up to 60 m. The networks learned buildings of up to 30 m, so a larger one is completed in overlapping parts, without the facts of the report and without percentages. A plan with several buildings is split and each is completed on its own.
- **Research question:** can a diffusion model that learned building plans complete a partly excavated building, so that the completion is **right**, says **how sure** it is, and **never changes what was found**?
- **The question of the proposal** was how close a layout that is read from the text comes to the published plan. [The answer](#the-question-of-the-proposal-do-the-report-and-its-plan-agree) is the reason why the plan is an input here: the report says what was found and what lies near what, but not where.

**The answer in short:**

{{ SHORT() }}

### Input and output example

House XIX at Umm idj-Djimal, published by H. C. Butler in 1913 (public domain). From the report: *"…The ground-plan shows a large arched room, facing west, with three small rooms in a row on the north of it… and with a long narrow room on the south…"*

What the text reader returned, the first five of {{ FACTS_N() }} facts (a local language model; a program then checks that every quote is in the text; no manual editing):

```json
{{ FACTS_EX() }}
```

![House XIX](visuals/final/fig_house.jpg)
*House XIX. Left: what Butler wrote and drew, with the rooms that the system found for his words. Middle: the house that the system built, cut open. Right: the section he published, which the system did not see, at the same scale. Four things were given by hand: the scale, the north, that the plan shows the whole house, and the walls at the southern end, which Butler himself drew only as probable. So the networks add no wall here. The height of his section (12.1 m) was measured on the scan, with the scale of two rooms whose width he wrote. This is an example and not a test, because the house was used while the text reader and the section drawing were developed.*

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
| Real buildings, digitised for this project | 50: Shivta 16, Umm idj-Djimal 19, Pompeii 11, Jordan 4 | Umm idj-Djimal: Butler 1913, public domain. Pompeii: OpenStreetMap contributors, ODbL. Shivta (Röhl 2010) and Jordan ([Ahn 2010](https://fount.aucegypt.edu/retro_etds/2528)): used for measuring only, not distributed | **test**, never trained on |
| Real buildings for development | 42: Shivta 20, Pompeii 16, Fustat 6 | same sources, other buildings; Fustat: Gabriel 1921, measured only | choosing settings and the checkpoint |
| Larger real buildings, 30 to 60 m long | 17 for the test: Umm idj-Djimal 12, Jordan 5; 27 for development: Syria 19, Pompeii 8 | Butler 1903 and 1913, Brünnow and Domaszewski 1905, Mau 1899: all public domain | test of buildings larger than the networks learned; the 17 were never trained on, and some of them are also in the main test, there cut to 32 m |
| Real excavation reports with plans | 14 plans of 11 reports (12 plans of 9 reports are large enough for the test); text of 44 reports | Israel Antiquities Authority, under written approval. {{ EXAMPLED("Never in this repository; only averages and counts are published", "Not in this repository, except one example with its credit: slide {} of the final PDF and PowerPoint. Apart from it, only averages and counts are published") }} | second test; how much real reports say; one run of the whole app (16 plans of 12 reports) |
| Descriptions with plans | 14 houses in northern Syria and Umm idj-Djimal: 3 development, 11 test | Butler 1903, 1913, 1920, public domain | test of "a house from words alone" |
| Drawings of plans with known walls | 320 for training, others for tests | generator in [`07_plan_measure`](07_plan_measure) | training the plan reader |

**Split.** The networks of the main test learned in four steps. Three of them used only drawn plans. The first also used 44 real buildings: 38 of Pompeii and the 6 houses of Fustat. None of the 44 is a test building, but 22 of them are among the 42 development buildings, so these are not new to the model. Shivta gives the sizes for the generator from other city blocks than the test houses. I had seen the test plans before the generator was finished, so **the test is separate but not blind.** One later experiment also learns from pieces of real excavation plans, and it is always tested on plans of other reports.

**How a test is made.** Each of the 50 buildings is "excavated" three ways (a trench, a missing part, and 5 m squares) that show 30% to 65% of its walls: 150 simulated excavations. Half of them also get the errors of a plan reader: rough edges, missing stones, stains.

**What the methods are told.** The walls that were found, the ground that was excavated, and facts in the form of a report: the outer size, the number of rooms, the court, apses and columns, and the three largest rooms, each with its size and its side of the building. Most of these buildings have no excavation report, so **I computed the facts from the complete building.** They also describe rooms that are still hidden, and a real report says less. So the scores with facts are an upper limit for a real report, and [the scores without any facts](#how-much-do-the-facts-help) stand beside them. The rule that extends walls uses no facts. In the test on real excavation plans nobody gets facts.

**Test buildings you can use.** 30 of the 50 have a licence that allows sharing. They are in this repository with their 90 excavations: [`data/samples/real_plans/`](data/samples/real_plans).

![Data](visuals/final/fig_data.jpg)
*Left: plans drawn by the generator. Right: real test buildings.*

## Models and pipeline

| Station | Model | Trained by me? |
|---|---|---|
| 1. Read the report → facts with quotes | Gemma 4 26B, local (Ollama), closed answer format. A Hebrew report is first translated by the same model, and rules check that every number, direction, unit and negation survived; a sentence that fails twice is left out and shown to the user | no, instructions only |
| 2. Measure the plan → walls in metres | gradient-boosted trees on a graph of ink components, and image rules; a local vision model reads the scale | **yes**, on drawn plans |
| 3. Complete the building → 8 plans | a plain U-Net gives every place the chance of a wall; a diffusion model (DDPM) with the same U-Net starts from this guess and draws complete plans. 8.5 million parameters each; the facts enter through attention, and each fact learns to point at its place | **yes** |
| 4. Raise it in 3D | rules; thirteen sheets (one for each period and region), in which every line names its source or says "assumption" ([{{ SHEETS()[0] }} statements, {{ SHEETS()[1] }} with a source](08_reconstruction/periods/README.md)). The kind of building and its roof are read from the report; the hall of a church or a synagogue, its apse and its columns are found in the plan and get a roof of their own. A gate, an arch and a street with columns are built as such. Domes, lead roofs, pools and paved squares are built only when the report names them; stone vaults also in a Crusader church, by its sheet. A site inside a town gets invented houses around it, marked as mood | no |
| 5. Paint it | Stable Diffusion 1.5 + ControlNet depth, in tiles; people and animals are drawn as smooth bodies first and painted again in enlarged windows. It erases small windows, so the doors and windows of the 3D model are written back. Now and then it writes letters on a dark wall, so a detector looks at every tile, and a tile with writing is painted again | the painter: no, pretrained. The detector: **yes**, one linear layer over CLIP features |

**Why the networks cannot move what was found.** The found walls and the excavated empty area are written back after every denoising step. Only the 3D step touches them: it gives each wall one straight edge. The edge usually shifts by one cell (25 cm) and never by more than half a metre, and the plan with the walls as they were measured is shown beside the model.

<details>
<summary><b>More about the stations:</b> which plans are shown, how walls are closed, how a sentence finds its room</summary>

**Which plans are shown.** {{ EIGHT() }}

**Between the network and the 3D model.** {{ CLOSING() }} ([criteria](08_reconstruction/results/straight/criteria.md))

**From a sentence to a room.** “Three small rooms in a row on the north of it” are three particular rooms of the plan. A program reads from every sentence what it says about a room: its size, shape, number and side of the building, and its relations to other rooms. Then it looks for one assignment that fits all the sentences together, and gives no answer when two fit almost equally well. The app shows the numbered plan, with the name that the report gives to a room, such as L244, and builds the storeys and arches of the report above the rooms that it found.

**The same number in both.** Real reports mostly name a place by its number: L244 is a place (a locus) and W12 is a wall, and the same numbers are written on the plan. The local language model reads the numbers from the plan, and a program joins each one to the sentences of the report that mention it. In the app a click on a number shows these sentences and marks the place on the 3D model. The numbers also float above the model itself, and so do the stairs, cisterns and winepresses that the report mentions. A click there shows the sentence, and what the report does not say and the program assumed, such as the place. When the program did not build something that the report mentions, the table of facts says why. Below the plan the app also lists [what does not agree](#the-question-of-the-proposal-do-the-report-and-its-plan-agree): numbers that are written in only one of the two, and pairs that differ by one digit and may be the same place.

</details>

## Training

| | Diffusion, round 2 | Plain network (baseline) |
|---|---|---|
| Network, start weights, data, masks | the same | the same |
| What is learned | to remove noise (when it is used: 50 steps from noise, 40 from a guess) | all walls in one pass |
| Loss | mean squared error of the noise with Min-SNR weights, only on cells that are not given, plus the pointing loss of the facts | binary cross-entropy on the same cells, plus the pointing loss |
| Optimiser | AdamW, learning rate 1e-4, falls to 1e-5 in the last quarter; batch 32; bfloat16; moving average of the weights | the same |
| Augmentation | rotation and mirror; facts dropped at random; excavation-shaped gaps, half of them with reading errors | the same |
| Time and seed | 240 min on an RTX 3050 Laptop (6 GB), seed 0 | 240 min, seed 0 |
| Checkpoint | the best of the hourly copies on the 42 development buildings, fixed before the test | last |

```bash
cd 06_layout_prior && PY=../.venv/Scripts/python         # Git Bash, from the root of the repository
$PY src/train_multi.py  --train --seed 2 --minutes 360   # start: plans of several periods
$PY src/train_groups.py --minutes 300                    # four building types, drawn plans only
$PY src/train_facts2.py --minutes 300                    # round 1: facts, each points at its place
$PY src/train_facts3.py --minutes 240                    # round 2: excavation-shaped gaps
$PY src/train_facts3.py --minutes 240 --regress          # the plain network
```

The first command needs plans that are not in this repository: the map of Pompeii and the drawings of Fustat. The others continue from its result.

These two networks were compared in the main test. The app knows less about the excavation, and its walls are bent and broken, so for the app the plain network was trained for four more hours.

<details>
<summary><b>The network of the app, a training that was dropped, and the detector of writing</b></summary>

The plain network of the app:

```bash
# only the walls that were found, on a grid of 40 m
$PY src/train_facts4.py --regress --minutes 120 --keep 30
# the walls are bent and broken
$PY src/train_facts4.py --regress --minutes 120 --keep 30 --view worn --base plain_v4_s0
```

The diffusion model of the app is the one of round 2. I also trained it for three more hours on the same view, together with the guess of the plain network. It did not clearly help, so that network is **not used** ([result](06_layout_prior/results/app_v4/criteria_2.md)):

```bash
# tried and dropped
$PY src/train_facts4.py --minutes 180 --keep 60 --view worn --base facts_v3_s0 --guess plain_v5_s0_h4
```

The detector of invented writing learns in three minutes from my own paintings, with and without a pasted faint word (`cd 08_reconstruction`, `$PY src/writing_fit.py PAINTINGS`). The layer itself is [in the repository](08_reconstruction/results/painters/writing.json).

</details>

## Evaluation

- **Wall-line F1.** Walls are thinned to lines. Precision and recall count line cells within 0.5 m, only where nothing was excavated. Why lines: with the usual cell score, a picture that says "everything is wall" gets 0.62; with lines it gets 0.01. {{ WORDSCORE() }}
- **Closed rooms.** One minus the relative error in the number of closed rooms.
- **Hidden rooms found.** The share of rooms outside the excavation that a proposed room overlaps by at least 50%.
- **Is the certainty true?** The app writes one percentage on every proposed wall: how often there is a real wall within 0.5 m. It comes from the plain network, is calibrated on 42 development buildings and checked on 46 of the 50 test buildings ([criteria](08_reconstruction/results/place/criteria_sure.md)). {{ SURELINE() }}
- **Intervals.** Each of the four building groups has the same weight; 90% intervals by bootstrap over buildings.
- **Pass marks first.** Every test has a `criteria.md` that was written before the run. Failed criteria are reported as failed. {{ CODES() }} {{ ORDER() }}

<details>
<summary><b>The commands of these tests</b></summary>

```bash
cd 06_layout_prior && PY=../.venv/Scripts/python

# which checkpoint, on the development buildings
$PY src/dev_dig.py facts_v2_s0 facts_v3_s0 facts_v3_s0_h1 facts_v3_s0_h2 facts_v3_s0_h3 && $PY src/dev_dig.py choose

# the main test on 50 buildings
$PY src/eval_dig.py extend nearest regress before diffusion && $PY src/eval_dig.py llm
$PY src/eval_dig.py joint && $PY src/eval_dig.py score && $PY src/describe_dig.py

# real excavation plans (not in the repository): averages only, and why the result is different there
$PY src/real_dig.py run extend nearest regress before diffusion joint && $PY src/real_dig.py score
$PY src/why_real.py

# the same 50 buildings, when the excavated ground is not known
$PY src/app_test.py extend before single app && $PY src/app_test.py score

# both tests again, without any facts
$PY src/no_facts.py run && $PY src/no_facts.py score
```

These commands need the trained weights and the measured buildings, and not all of those may be shared, so they stop in a fresh clone. The quick check under [Reproduce](#reproduce) works without them.

</details>

## Results

### Completing a partly excavated building

| Method | What it does | Wall-line F1 [90%] | Best of 8 answers | Hidden rooms found (raw answers) | Wall drawn / real wall | F1 on real excavation plans |
|---|---|---|---|---|---|---|
{{ TABLE6() }}

150 simulated excavations of 50 real buildings; the language model has one excavation per building and is compared on the same ones. Every method except the rule also gets the facts that were computed from the complete building. {{ ONEOF8() }} The best of eight answers of the plain network are eight thresholds of its map, and they are as good as eight drawings, so this column shows no advantage of diffusion. “Wall drawn / real wall” compares the areas, and 1 is right. The last column: 8 plans from approved reports whose walls were read correctly (four yes/no questions about each plan, answered by me by eye). There found walls are hidden again, and no facts are given.

![Six methods](visuals/final/fig_methods.jpg)
*Six methods. Top: one excavation, the median of the 90 whose plans may be shown. Bars: the average of all 150.*

{{ CASES3() }}

**What happened.** I had expected diffusion to come close to a plain network trained on the same data (V-5). It lost clearly. On the development buildings I found why: its first steps, where the general layout is decided, are its weak part. So the plain network now makes the first guess, and the diffusion model draws a building from it, starting at step 800 of 1000 ([`mean_start.py`](06_layout_prior/src/mean_start.py)). The idea is known from image restoration ([DifFace](https://arxiv.org/abs/2212.06512), Yue and Loy 2022). No network was trained again.

{{ WHY_MD() }}

The gap that remains between the last two rows fits a known trade-off. The best single guess averages over all the buildings that fit, so it scores well but does not look like a building. A drawing that looks like a building pays for it in the score. Blau and Michaeli proved this for image restoration: an answer drawn at random from the true possibilities has twice the squared error of the best single guess ([CVPR 2018](https://arxiv.org/abs/1711.06077), Theorem 3). My score is not squared error, so this explains the direction of the gap and not its size.

This combination was designed after I had seen the result on the 50 test buildings. Its settings were chosen on 42 other buildings, its pass marks (J-1 to J-5) were written before the run, and it was tested once. The same holds for the tests W, C, O, K, G and S below: each was planned after earlier results on these 50 buildings were known.

**The same cleaning for every method.** On the raw answers both networks found more hidden rooms than the plain network alone (J-3). That was not a fair comparison. Where the plain network cannot decide, it leaves a solid blot that fills the room, and the app never shows a raw answer: walls are drawn again as thin straight lines and small gaps are closed. So I measured every method again after this cleaning. For the plain network it has one more step, which turns a blot into its centre line ([`straight.py`](08_reconstruction/src/straight.py), [criteria](08_reconstruction/results/straight/criteria_2.md)).

{{ CLEANED() }}

![Certainty](visuals/final/fig_sure.jpg)
*Left: how likely each proposed wall is. Right: what the app said, and how often a wall was really there.*

{{ SURE_REAL() }}

{{ TALLY() }}

<details>
<summary><b>Every pass mark of the completion tests, its result and its 90% interval</b> (click to open)</summary>

{{ HOWTO() }}

| | Criterion, written before the run | Result | |
|---|---|---|---|
{{ VERDICTS() }}

</details>

Criteria and all numbers: [`criteria.md`](06_layout_prior/results/dig_v3/criteria.md), [`criteria_joint.md`](06_layout_prior/results/dig_v3/criteria_joint.md), [`results.json`](06_layout_prior/results/dig_v3).

### The same test when the excavated ground is not known

In the test above the networks are also told which ground was excavated and found empty. A published plan does not say that. So the app tells them less about the ground: only the found walls, and the rooms that these walls close on all sides. The facts are still given, and they are still computed from the complete building. The plain network was trained for four more hours on this view, on a grid of 40 m, the last two of them with walls that are bent and broken. The pass marks (W-1 to W-5) were written before the run ([criteria](06_layout_prior/results/app_v4/criteria_2.md)).

{{ APPTEST() }}

{{ TWEAKS() }}

### How much do the facts help?

The same networks on the same 150 excavations, but nobody tells them anything about the building. I measured this on 31 December 2026, after the tests, so it is a description without a pass mark ([`no_facts.py`](06_layout_prior/src/no_facts.py)).

{{ NOFACTS_MD() }}

### Do the eight plans show what is not known?

A trench leaves more than one possible building, so the app shows eight plans. At first they were the eight that were most alike, and they were almost the same plan. Now they differ. The measure is the Generalized Energy Distance ([Kohl et al. 2018](https://arxiv.org/abs/1806.05034)), with 1 − IoU of the walls as the distance (IoU: the wall area that two plans share, divided by the area that at least one of them has). It is low when the eight plans are close to the real building and different from each other. Two more conditions: the first plan must not get worse, and the plans must still look like buildings. The networks got the facts here too. The way was chosen on the development buildings and tested once ([how it was chosen](06_layout_prior/results/options/notes.md), [criteria](06_layout_prior/results/options/criteria.md)).

{{ OPTIONS() }}

### Where to dig next?

If the system knows where it is not sure, it can say where another square would help most. Zhang et al. (2022) also suggest where to uncover next, for the outer contour of a ruin. To test this on rooms, a new square of 5 × 5 m is opened in the real building, its walls are added to what is known, and the plain network completes the plan again, with the same facts as in the main test ([criteria](06_layout_prior/results/next_dig/criteria.md), [`next_dig.py`](06_layout_prior/src/next_dig.py)).

{{ NEXTFIG() }}

{{ NEXT() }}

{{ LARGE_MD() }}
### The question of the proposal: do the report and its plan agree?

In the proposal I asked how much a layout that a language model reads from the report improves the generated image, and how close it comes to the published plan.

{{ AGREE_MD(P['object_recall']['llm_minus_text'], PM['conditions']['photo_llm']['minus_text_only']) }}
### What each input gives

The same 50 buildings, each with a new excavation that is drawn as a plan and read by the plan reader. First column: how close the whole building is to the real one (F1 of walls within 0.5 m, after the best alignment). Second: wall lines in the part that was not excavated. The facts here are as few as in real reports: the number of rooms, whether there is a court, an estimate of the outer size that is wrong by up to 20%, and one room with its size and its side of the building. They too were computed from the building, and not read from a text. The first row is the score to compare with: the same network with no plan and no facts, measured on 31 December 2026, after the test. It is the mean of four drawings, because without facts there is nothing to choose by. In the second row the drawing that fits the facts best is chosen from 32, so a part of the difference may come from the choice.

| Input | Whole building | Not excavated |
|---|---|---|
{{ INPUTS_MD() }}

The facts also help where nothing was excavated: {{ R08('plan_input/results_2.json', 'summary/facts_help/diff', '+{:.2f}') }} [{{ R08('plan_input/results_2.json', 'summary/facts_help/lo') }}, {{ R08('plan_input/results_2.json', 'summary/facts_help/hi') }}], most at Pompeii and in Jordan, and not at all for the Byzantine houses. **One of five pass marks failed:** of the walls that appear in at least 90% of the proposals, {{ R08('plan_input/results_2.json', 'summary/ninety/right', '{:.0f}%', 100) }} are really there, and I had asked for 85%. So the app does not present this count as a probability. The percentages that it shows were calibrated on other buildings. [Criteria and results](08_reconstruction/results/plan_input/criteria_2.md).

{{ CURVE_MD() }}
### The other stations: text, plan reader and painting

{{ WORDS_MD() }}{{ NUMBERS_MD() }}- **Does the painter keep the building?** {{ PAINTER_MD() }}
{{ FIGURES_MD() }}
- **Reading scanned plans with solid black walls** (20 plans of 1913, scale given): median F1 of the wall lines **{{ R08('read_scans/before.json', 'median') }}**.
- **Reading the plans of modern reports**, where walls are mostly drawn stone by stone. I checked the result by eye, with four yes/no questions for each plan: {{ QA14() }}. The user can therefore correct the walls in the app with a brush.

![Four periods](visuals/final/fig_periods.jpg)
*One plan, four periods: hypothetical reconstructions from an invented report. The walls stay; stone, roof, plants, animals and dress change.*

![Church](visuals/final/fig_church.jpg)
*A church at Umm idj-Djimal: the plan that the system received, the front as H. C. Butler restored it in 1913 (public domain), and the front that the system built. The three columns were marked by hand. Wall height and roof slope are rules measured on sections in the same book. The windows are a rule too, about one every 3.5 m, so it is chance that both fronts have two. This is an example and not a test.*

{{ LAND_MD() }}
## Experiments that led here, including those that failed

These seven shaped the networks. The first six use an older, softer score (cells within 0.5 m), so their numbers cannot be compared with the tables above.

| Experiment | Test | Result | Verdict | What it changed |
|---|---|---|---|---|
{{ HISTORY('model') }}

<details>
<summary><b>The experiments on the other stations:</b> text, plan reader, larger buildings, 3D and painting</summary>

| Experiment | Test | Result | Verdict | What it changed |
|---|---|---|---|---|
{{ HISTORY('stations') }}

</details>

The interim stage (a top-down image from the text, hallucination scores, wall segmentation on drone photos) is in [`results/interim.md`](results/interim.md).

## Error analysis

### Why the networks lose their advantage on real excavations

On the 50 published buildings the networks are far better than the simple rule that extends broken walls. On eight plans of real excavations they are not. I checked the possible causes one by one, after the verdict ([`why_real.py`](06_layout_prior/src/why_real.py), averages only):

{{ WHY_REAL() }}

A published plan shows one clean building. The plan of an excavation shows what was left of several: robbed walls, walls of other periods, single stones. The networks had never seen that. So I tried four things: training on broken walls, adapting to real plans, adapting more gently, and saying which ground was excavated. **None of them clearly helped on the real plans.**

<details>
<summary><b>The four attempts, and why the rule has a different score in each of these tests</b></summary>

All were measured on the same 12 plans from 9 reports, so these are not independent tests.

{{ TRIED() }}

The rule is told different things in these tests, and it may extend a wall by different lengths:

{{ RULE_MD() }}

</details>

On all 12 plans of the first test, with the four plans in which the check found reading errors, the plain network scores {{ PLAIN12() }}. That is a little above the rule, but the test was registered on the eight checked plans, and there the rule is better.

{{ TODAY() }} So on real excavations I do not claim that the networks beat the simple rule. The app warns that its percentages are too high there, and next to the eight proposals of the networks it offers one that uses only the rule. The Antiquities Authority approved training a local model on the geometry of these plans, for this project only. Such weights are not published.

{{ APPROVED_MD() }}

### Limits of the tests

- **Facts.** They were computed from the complete building, so the scores with facts are an upper limit for a real report.
- **Not blind.** I had seen the test buildings before the generator was finished, and seven groups of pass marks (J, W, C, O, K, G and S) were planned after earlier results on the same 50 buildings were known.
{{ SEEDS() }}
- **Few buildings in Jordan.** The four groups count the same, so the four houses there are a quarter of the score.
- **Apses.** In ten test churches the place of the apse was read from the published plan by an AI assistant, because the automatic detection failed. It is one of the facts.
- **Nobody has checked the reconstructions of the approved reports.** Their numbers here are counts.

### Where the system goes wrong

![Failures](visuals/final/fig_fail.jpg)
*What failed and what changed because of it. Right: a strong and a weak completion, the same ones as [above](#completing-a-partly-excavated-building).*

| Error | When it happens | What the system does about it |
|---|---|---|
| A typical building instead of the real one | few walls were found, or the shape is unusual | the certainty map is pale there; the app shows the other proposals |
| Right rooms in the wrong places | text without a plan: reports say what was found and rarely where | the app asks for a plan or for dimensions; without them the result is labelled "illustration only" |
| Missing walls inside the excavated part | the system was told that an empty area on the plan was excavated, although nobody knows that | only walls, labelled floors and rooms closed on all sides count as known; the user can draw a line around the ground that was excavated |
| Wrong walls from a published plan | drawings of single stones, several periods in one drawing | the user removes or adds walls before the completion |
{{ FIGROW() }}
| Things that are not in the model: a hut on a field fence, tiny people, faint arches on a plain wall | the painter turns an unclear shape into something that it knows | the 3D scene has fewer unclear shapes, the figures are added last, and the painter has less freedom on ground, roofs and walls ([what was tried](08_reconstruction/results/painters/notes.md)) |
| Faint marks that belong to no building: a pale stock-photo watermark, a violet stain beside a window | habits of the pretrained painter | a detector that I trained looks at every tile, and a tile with writing is painted again. If writing may be left, the app says so, and the user can pick one of five versions. The brightness and the hue of the walls are held close to the 3D picture |

## Next steps

{{ NEXTSTEPS() }}

## The app

```bash
./start_app.bat          # Windows; opens http://127.0.0.1:8808 (nothing leaves the computer)
./start_demo.bat         # the same app for a talk: it lists only the demonstration sites
```

[A recorded demonstration](slides/demo.mp4): 100 seconds, with English captions. [A 3D model to turn](https://ssen2803.github.io/arch-to-image/model_dig.html): the excavation of that demonstration, in one file that opens in any browser.

A report goes in as a PDF, a Word file or text. The plan is a picture, or a part of a page that the user marks. The period is chosen, and the reconstruction comes out. When the report gives a map reference, the hills around the building are the real ones, from a public height map of today's surface. Four examples are included: an invented excavation, the same excavation with a Hebrew report, and a house and a church published in 1913. The 3D model turns in the browser: it can be cut at any height to see the rooms, coloured by source, and stripped down to what was found, and a click on any part says what it rests on. In the view by source, a proposed wall is a darker orange when it is more likely. A click says how often a wall like this one was really there, measured on 42 development buildings. The result can be saved as one HTML file with the paintings, the source of every part, the quotes and the limits ([an example](slides/report_demo.html), in Hebrew), and the 3D model as another.

![The app](visuals/final/fig_app.jpg)
*Six moments of the recorded demonstration. The page of the app is in Hebrew. The excavation and its report are invented.*

## Reproduce

Tested on Windows 11, Python 3.12, RTX 3050 Laptop 6 GB and 32 GB of memory, about 15 GB of it for the language model. Training takes 20 hours for the diffusion model. The plain network shares the first 16 of them and needs 8 more. The whole chain was not repeated from zero after the last change.

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install xformers==0.0.35 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -r requirements.txt
ollama pull gemma4:26b                                   # station 1 and the language-model baseline
```

If a newer package breaks something, [`requirements-exact.txt`](requirements-exact.txt) has the exact version of every package that I used.

**A quick check without a GPU and without weights:** `cd 06_layout_prior && ../.venv/Scripts/python src/samples.py score` scores the simple rule on the 30 real buildings that are in the repository. It prints 0.351 for the houses of Umm idj-Djimal, 0.310 for its churches and 0.428 for Pompeii.

Tests: {{ TESTS() }}. None needs a GPU. In a fresh clone, the tests that need the trained weights or the scanned books are skipped.

```bash
for d in 02_layout_pipeline 03_controlled_generation 04_cv_experiment \
         06_layout_prior 07_plan_measure 08_reconstruction; do
  (cd $d && ../.venv/Scripts/python -m pytest tests -q)
done
```

One building without the app:

```bash
cd 08_reconstruction && PY=../.venv/Scripts/python
# facts, completion, 3D model
$PY src/from_report.py my_house examples/dig/report_1.txt --plan examples/dig/plan_image.png
# painting; the results are in out/reports/my_house
$PY src/paint_period.py my_house --period byzantine_negev --view house
```

Slides and this file are built from the result files: `cd slides/src && ../../.venv/Scripts/python build_decks.py final readme`, then `node export.mjs final` (with Chrome) and `pwsh make_pptx.ps1 -Name final` (with PowerPoint).

**What is not in the repository:** the trained weights (on request, but never weights that learned from the approved plans), the scanned books, and everything that comes from the Israel Antiquities Authority{{ EXAMPLED("", ", except one example in the final PDF and PowerPoint") }}.

## Repository structure

| Folder | Content |
|---|---|
| [`06_layout_prior/`](06_layout_prior) | **the trained model:** plan generator, diffusion, baselines, tests on real buildings, criteria and results of every experiment |
| [`07_plan_measure/`](07_plan_measure) | reading walls from excavation plans, human check |
| [`08_reconstruction/`](08_reconstruction) | the system: text reader, completion, 3D, painting, period sheets, app, examples |
| [`02_layout_pipeline/`](02_layout_pipeline), [`03_controlled_generation/`](03_controlled_generation), [`04_cv_experiment/`](04_cv_experiment) | the interim stage: text → layout → top-down image → measurement |
| [`01_literature_review/`](01_literature_review) | review of 35 works |
| [`05_presentation/`](05_presentation) | goal and plans (Hebrew) |
| [`data/`](data), [`results/`](results), [`notebooks/`](notebooks), [`visuals/`](visuals) | documentation of the data with samples, final and interim results, exploration, figures |
| [`slides/`](slides) | proposal, interim, midterm and final slides; sources in `src/` |
| [`posts/`](posts) | posts about the project: [nine places in Jerusalem](posts/nine_places/README.md), drawn from open sources, and why they look different from what you know |

What each source file does is listed in `src/README.md` of the last three stages: [06](06_layout_prior/src/README.md), [07](07_plan_measure/src/README.md), [08](08_reconstruction/src/README.md). [`tools/`](tools) builds these lists and checks that nothing restricted is about to be published. Documentation inside the stage folders is in Hebrew.

## Team

**Sean Geller Yanovich** (one-person team): problem definition, literature review, data, implementation, training, evaluation, documentation. AI coding assistants wrote most of the code, drafted the texts, and did parts of the data work: they read the frames, the reference points and the printed sizes off the scanned plans, compared the digitised plans with the scans, and read the position of the apse in ten test churches. The scores come from the code in this repository, with one exception: which of two paintings looks better, or changes the building more, was answered by a language model that sees images (Claude Opus 5.6, three separate calls for each pair), and the code only counts its answers. The four yes/no questions about each of the 14 modern plans were answered by me.

## Licence, citation and credits

Code and generated data: [MIT](LICENSE). To cite the project: [`CITATION.cff`](CITATION.cff). No text, plan or photo of the Israel Antiquities Authority is included{{ EXAMPLED("", ", except one example with its credit in the final PDF and PowerPoint") }}.

**Ground heights:** produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30. **Pompeii:** © OpenStreetMap contributors, [ODbL](https://opendatacommons.org/licenses/odbl/).

<details>
<summary><b>Published buildings, the nine places in Jerusalem, pretrained models and period sheets</b></summary>

**Buildings:** H. C. Butler, *Syria* (Leiden 1913, 1920) and *Architecture and other arts* (New York 1903), public domain; R. E. Brünnow and A. von Domaszewski, *Die Provincia Arabia* II (Strasbourg 1905), public domain; A. Mau, *Pompeii: Its Life and Art* (New York 1899), public domain. Measured only, not distributed: C. Röhl, *Shivta* (Cologne 2010), A. Gabriel, *Les fouilles d'al Foustat* (Paris 1921), and S. Ahn, *The Domestic Architecture of Jordan-Palestine in the Early Islamic Period* (thesis, the American University in Cairo, 2010).

**Nine places in Jerusalem** (a backup slide): I drew all nine plans from published measurements, and no drawing is copied. Measurements: L.-H. Vincent and F.-M. Abel, *Jérusalem nouvelle* (Paris 1914–1926); G. Jeffery, *A Brief Description of the Holy Sepulchre* (Cambridge 1919); the churches database of the Hebrew University ([2561](https://dig.corps-cmhl.huji.ac.il/rep_church_full/2561), [2562](https://dig.corps-cmhl.huji.ac.il/rep_church_full/2562), [2564](https://dig.corps-cmhl.huji.ac.il/rep_church_full/2564), [Holy Sion](https://dig.corps-cmhl.huji.ac.il/churches/jerusalem-mt-sion-holy-sion)); the [Sheep Pools](https://ferrelljenkins.blog/2020/07/09/the-pool-of-bethesda/) after S. Gibson; the [Damascus Gate](https://en.wikipedia.org/wiki/Damascus_Gate) and its [Roman gate](https://cmc-terrasanta.org/en/media/terra-santa-news/37198/the-roman-gate-beneath-damascus-gate:-a-turning-point-in-the-sacred-history-of-jerusalem); the Cardo ([1](https://en.wikipedia.org/wiki/The_Cardo_(Jerusalem)), [2](https://www.bibleplaces.com/cardo/)).

**Pretrained models:** [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and [ControlNet depth](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth) (CreativeML OpenRAIL-M), Gemma 4 26B (Apache 2.0). Only for tests: [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) (Apache 2.0), which looks for the painted figures, and a larger painter, [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (CreativeML Open RAIL++-M) with [ControlNet depth](https://huggingface.co/xinsir/controlnet-depth-sdxl-1.0) (Apache 2.0) and [a corrected VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) (MIT).

**Period sheets:** sources are named in every line of [`08_reconstruction/periods/`](08_reconstruction/periods).

</details>
