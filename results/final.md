# Final results

The tables of the final system, built from the result files by the same code as the [main README](../README.md), which explains them. The results of the interim stage are in [interim.md](../results/interim.md).

**The test.** 50 published buildings that no network was trained on, each with three simulated excavations: 150 in all. The score is the F1 of the hidden wall lines within 0.5 m. Each of the four building groups has the same weight, and the 90% intervals are a bootstrap over buildings. The buildings were not blind: I had seen them before the plan generator was finished.

## The main test: found walls, excavated ground and facts are given

| Method | What it does | Wall-line F1 [90%] | Best of 8 answers | Hidden rooms found (raw answers) | Wall drawn / real wall | F1 on real excavation plans |
|---|---|---|---|---|---|---|
| Rule | extend every broken wall in a straight line (written rule) | 0.37 [0.35, 0.39] | – | 2% | 0.9× | 0.44 |
| Look-up | copy the most similar of 32,000 training plans (retrieval) | 0.27 [0.25, 0.29] | – | 14% | 1.8× | 0.30 |
| Language model | Gemma 4 26B draws the rooms after two examples (few-shot) | 0.19 [0.16, 0.21] | – | 6% | 1.3× | not run |
| Plain network | gives every place the chance of a wall (trained by me) | 0.59 [0.57, 0.62] | 0.64 | 40% | 1.9× | 0.40 |
| Diffusion, round 1 | trained on random gaps in the walls, not on excavation-shaped ones (trained by me) | 0.46 [0.44, 0.49] | 0.55 | 37% | 1.4× | 0.36 |
| Diffusion | draws a building, starting from noise (trained by me) | 0.50 [0.47, 0.52] | 0.57 | 36% | 1.2× | 0.35 |
| **Both networks** | diffusion draws from the plain network’s guess (trained by me) | 0.60 [0.57, 0.63] | 0.64 | 48% | 1.1× | 0.36 |

The facts were computed from the complete building. The rule does not use them, and on the real excavation plans (last column, 8 plans) nobody gets them. Source: [`dig_v3/results.json`](../06_layout_prior/results/dig_v3/results.json), [`dig_v3/real_dig.json`](../06_layout_prior/results/dig_v3/real_dig.json).

## As in the app: the excavated ground is not known

The networks still get the facts that were computed from the complete building. The rule does not use them, and on the real excavation plans (last column) nobody gets them.

| Method | Wall-line F1 | Best of 8 answers | Hidden rooms found (raw answers) | F1 on 12 real excavation plans |
|---|---|---|---|---|
| Rule | 0.33 | – | 2% | 0.34 |
| Diffusion, round 2, from noise | 0.43 | 0.52 | 29% | 0.27 |
| Plain network, trained on this view | 0.54 | 0.59 | 36% | 0.29 |
| **Both networks** | 0.53 | 0.57 | 36% | 0.29 |

Source: [`app_v4/results_2.json`](../06_layout_prior/results/app_v4/results_2.json), and for the last column [`app_v4/real.json`](../06_layout_prior/results/app_v4/real.json).

## Both tests without any facts

| Test | Method | With the facts | Without facts | The facts give | Without facts, minus the rule |
|---|---|---|---|---|---|
| excavated ground known | Look-up | 0.27 | 0.29 | −0.01 [−0.04, +0.01] | −0.08 [−0.11, −0.05] |
| excavated ground known | Plain network | 0.59 | 0.54 | +0.06 [+0.04, +0.07] | +0.17 [+0.14, +0.20] |
| excavated ground known | Diffusion, round 2 | 0.50 | 0.46 | +0.04 [+0.02, +0.06] | +0.09 [+0.06, +0.12] |
| excavated ground known | **Both networks** | 0.60 | 0.51 | +0.09 [+0.07, +0.11] | +0.14 [+0.11, +0.17] |
| only the walls known | Plain network, trained on the view of the app | 0.54 | 0.48 | +0.06 [+0.04, +0.07] | +0.15 [+0.14, +0.17] |
| only the walls known | **Both networks, as in the app** | 0.53 | 0.45 | +0.07 [+0.06, +0.09] | +0.13 [+0.11, +0.15] |

The rule scores 0.37 in the first test and 0.33 in the second. So on published buildings the networks beat the rule even when nobody tells them anything about the building. **But without facts the plain network alone is better than both networks together:** both minus the plain network is −0.029 [−0.039, −0.020] in the first test and −0.027 [−0.037, −0.017] in the second. With the facts there is no clear difference in the first test (J-2), and a small one in the second (W-4). After the cleaning that the app gives to every answer, both minus the plain network is −0.019 [−0.028, −0.011] and −0.019 [−0.031, −0.008]. Hidden rooms found, as in the app: both networks 27%, the plain network 29% (−0.017 [−0.052, +0.018]). The plans of the app still come from both networks, because the walls of the plain network close less well: 11 loose wall ends per 100 m against 5, and closed rooms +0.035 [+0.008, +0.061] in favour of both networks.

Source: [`dig_v3/no_facts.json`](../06_layout_prior/results/dig_v3/no_facts.json). Measured after the tests, without a pass mark.

## The question of the proposal: do the report and its plan agree?

| Question | Tested on | Result |
|---|---|---|
| Does a layout that is read from the text improve the image? | 5 example reports written for the project, 4 images each | In part. More of the reported walls and installations are drawn (recall +0.28), but the image also fills up with walls that nobody reported (overlap, mIoU, −0.12) |
| Are the places of the report on its plan? | 9 approved reports | **77%** of the places that the language model listed are written on the plan. On plans of other reports 10% |
| Is the text enough to draw the walls in their places? | 7 approved plans | No. A layout from the text was moved as one block to its best place on the plan. Then 51% of its walls lie on something that is built, and 48% when its elements are shuffled first. This test is weak, because half of the layouts had 3 such elements or fewer |
| How many numbers of places and walls are written in both? | 9 approved plans, with 5 numbers or more in the report and also on the plan | On average **45%** of the numbers in the report are on its plan, and **56%** of those on the plan are in the report. With a report of another excavation 4%. This counts every number in the text, while the second row counts only the places that the language model chose for its layout. The true shares are probably higher: on synthetic plans the reader finds 81% of the numbers |
| Is what is written together also found together? | 5 approved plans of 5 reports, 50 numbers that are in the report and on the plan | Yes. On the plan two numbers of the same sentence are on average only **0.62** times as far apart as two other numbers. This held in 4 of the 5 plans, and only 0.1% of random shuffles of the places gave so low a number. All three pass marks were met |

So the report says what was found and what lies near what, the plan says where, and neither can replace the other. This is why the final system takes both, and why its question became what neither of them shows: the part that was not excavated. ([stage 07](../07_plan_measure/README.md), [interim stage](../results/interim.md), [counts of 31 December](../08_reconstruction/results/loci/notes.md))

**What an editor can do with it.** The app lists the numbers that are written in only one of the two. Beside a number that only the report has, it shows which numbers of the same sentence are on the plan: that is where to look for it. It also shows numbers that differ in one digit and may be the same place. A difference is not always a mistake: a place may belong to another area or to another plan.

- **Slips of one digit.** To test this I planted 96 slips in the reports of 24 synthetic plans. My first rule was silent when a number had more than one candidate, and it found only 40% of them (pass mark 65%: **failed**). The rule that is in the app now shows up to three candidates in one line. On 24 new plans the right number was in the line for **77%** of the slips, with 1.25 superfluous lines per plan (all pass marks met). On these plans the first rule would have found 60%. The numbers of a real excavation follow each other, so a slip can give a number that exists already, and then nobody can see it. I went over every possible slip in the 78 numbers that 10 approved plans share with their reports: the app would show the right number for **76%** of them.
- **A plan of another excavation.** I also tried a warning for this. It recognised 68 of 71 wrong pairs of report and plan, but it also warned about 2 of 9 right ones, and I had allowed one in ten. So the warning is not in the app.
- **Sizes are not compared.** In 44 approved reports only 22 places have both a number and the size of a room, and one of them was found on a plan.

The criteria: [differences](../08_reconstruction/results/loci/criteria_apart.md), [slips again](../08_reconstruction/results/loci/criteria_apart_2.md), [slips in real numbers](../08_reconstruction/results/loci/criteria_slips_real.md), [distances](../08_reconstruction/results/loci/criteria_near.md). All the results are in the [notes](../08_reconstruction/results/loci/notes.md).

## What each input gives

| Input | Whole building | Not excavated |
|---|---|---|
| nothing at all | 0.49 | – |
| facts only, no plan | 0.53 | – |
| plan only | 0.75 | 0.41 |
| **plan and facts** | 0.78 | 0.47 |

The facts are fewer than above, but they too were computed from the building. The score here is the F1 of all the walls after the best alignment, on the same 50 buildings with new excavations. The first row is the mean of four drawings, and in the second row the drawing that fits the facts best is chosen from 32. Source: [`plan_input/results_2.json`](../08_reconstruction/results/plan_input/results_2.json), and for the first row [`plan_input/nothing.json`](../08_reconstruction/results/plan_input/nothing.json).

## Is the certainty true?

**On published buildings.** The app writes a percentage beside every proposed wall, for 121 of the 150 excavations (buildings of up to 30 m). It was off by 4 points over all the walls together, and by 14 points inside one building: in some buildings the network is right more often than in others. In this test too the networks got facts that were computed from the complete building. Without any facts the percentage is too high: on average it said 60%, and the wall was there in 50%. That is off by 10 points over all the walls and by 15 inside one building (measured after the test, without a pass mark). So a building without any fact has a calibration of its own, from the same development buildings and without facts ([criteria](../08_reconstruction/results/place/criteria_bare.md)). On the test buildings it is off by 2 points over all the walls, and by 12 inside one building.

**On real excavations.** On 12 plans the percentage was too high: it said 39% on average, and the wall was there in **26%** of the places. The app says so next to the number. This is the calibration without facts, because nobody told the networks anything about these plans. It learned nothing from them. The first calibration said 50% there. Before that I tried two ways to correct the first one, and each of them missed one of its pass marks ([first](../08_reconstruction/results/place/criteria_field.md), [second](../08_reconstruction/results/place/criteria_field_2.md)), so neither is in the app. On the eight plans that passed the check of the plan reader both are still off by 11 points, and my mark was 10. When the user outlines the excavated ground, it said 42% and the wall was there in 33%. Only averages are published, because these plans are not in the repository.

Source: [`place/sure_test.json`](../08_reconstruction/results/place/sure_test.json), [`place/sure_real.json`](../08_reconstruction/results/place/sure_real.json).

## Buildings larger than the networks learned

The networks learned buildings of up to 30 m. A longer one is completed in overlapping windows whose answers are averaged at every step (the idea of [MultiDiffusion](https://arxiv.org/abs/2302.08113), Bar-Tal et al. 2023), with no new training. On 17 real buildings of 30 to 60 m, three excavations each, given only the found walls:

| | Score on the hidden wall lines |
|---|---|
| The rule: extend the walls | 0.18 |
| **The two networks, in overlapping windows** | **0.36** |
| The two networks, on the whole plan at once | 0.35 |

The difference from the rule is +0.18 [+0.14, +0.22], so the app now completes buildings of up to 60 m. **Two of the four pass marks failed.** The windows themselves add almost nothing: the same networks on the whole plan at once are nearly as good. And agreement means little here: where at least 7 of 8 proposals drew a wall, it was really there in 58% of the places, and I had asked for 70%. So for such a building the app gives no percentages. ([criteria](../08_reconstruction/results/big/criteria.md), [results](../08_reconstruction/results/big/notes.md))


## The pass marks of the main completion tests

How to read them: "at least 0.05" is met when the difference reaches that number and the lower end of its 90% interval is above 0. "Not worse by more than 0.02" is met when the lower end is above −0.02. "Above 0" is met when the lower end is above 0, and "below 0" when the upper end is below 0. So a small gain can still fail. AUC says how well a percentage separates right walls from wrong ones: 0.5 is chance and 1 is perfect.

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
| J-2 | both networks not worse than the plain network by more than 0.02 | +0.005 [−0.006, +0.017]; in a second training −0.010 [−0.020, +0.001], not met | passed |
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
| T-1 | no facts at all, and a calibration of its own for that case, from the development buildings: that percentage is off by at most 5 points | 1.6 points, before 10.3 | passed |
| T-2 | the same: inside one building it is off by no more than with the first calibration | 12.3 points, before 15.3 | passed |
| U-1 | 12 real plans: that percentage, calibrated again with how broken the found walls are, is off by at most 10 points; each report is tested with a calibration that did not see it | 7.9 points, before 23.5 points | passed |
| U-2 | the same calibration on published buildings, development and test: off by at most 10 points | 6.2, 2.5 points | passed |
| U-3 | 12 real plans: it tells right from wrong walls no worse than before: AUC falls by at most 0.02 | 0.697 → 0.663 | **failed** |
| E-1 | 12 real plans: that percentage, lowered by the same step for every wall, is off by at most 10 points; the step comes from the other reports only | 6 points, before 24 | passed |
| E-2 | the same, when the user outlined the excavated ground | 6 points, before 19 | passed |
| E-3 | inside one plan the step brings the percentage closer to the truth, with the outline and without it: both above 0 | 6.2 [just below 0, 11.1] points; without the outline 10.8 [just above 0, 19.2] | **failed** |

The pass marks of the later tests (larger buildings, what each input gives, how much the text must say) and of the other stations, passed and failed, are in the [main README](../README.md) and in [the table of experiments](../README.md#experiments-that-led-here-including-those-that-failed).
