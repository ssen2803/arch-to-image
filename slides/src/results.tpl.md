# Final results

The tables of the final system, built from the result files by the same code as the [main README](README.md), which explains them. The results of the interim stage are in [interim.md](results/interim.md).

**The test.** 50 published buildings that no network was trained on, each with three simulated excavations: 150 in all. The score is the F1 of the hidden wall lines within 0.5 m. Each of the four building groups has the same weight, and the 90% intervals are a bootstrap over buildings. The buildings were not blind: I had seen them before the plan generator was finished.

## The main test: found walls, excavated ground and facts are given

| Method | What it does | Wall-line F1 [90%] | Best of 8 answers | Hidden rooms found (raw answers) | Wall drawn / real wall | F1 on real excavation plans |
|---|---|---|---|---|---|---|
{{ TABLE6() }}

The facts were computed from the complete building. The rule does not use them, and on the real excavation plans (last column, 8 plans) nobody gets them. Source: [`dig_v3/results.json`](06_layout_prior/results/dig_v3/results.json), [`dig_v3/real_dig.json`](06_layout_prior/results/dig_v3/real_dig.json).

## As in the app: the excavated ground is not known

The networks still get the facts that were computed from the complete building. The rule does not use them, and on the real excavation plans (last column) nobody gets them.

{{ APPTEST() }}

Source: [`app_v4/results_2.json`](06_layout_prior/results/app_v4/results_2.json), and for the last column [`app_v4/real.json`](06_layout_prior/results/app_v4/real.json).

## Both tests without any facts

{{ NOFACTS_MD() }}

Source: [`dig_v3/no_facts.json`](06_layout_prior/results/dig_v3/no_facts.json). Measured after the tests, without a pass mark.

## The question of the proposal: do the report and its plan agree?

{{ AGREE_MD(P['object_recall']['llm_minus_text'], PM['conditions']['photo_llm']['minus_text_only']) }}
## What each input gives

| Input | Whole building | Not excavated |
|---|---|---|
{{ INPUTS_MD() }}

The facts are fewer than above, but they too were computed from the building. The score here is the F1 of all the walls after the best alignment, on the same 50 buildings with new excavations. The first row is the mean of four drawings, and in the second row the drawing that fits the facts best is chosen from 32. Source: [`plan_input/results_2.json`](08_reconstruction/results/plan_input/results_2.json), and for the first row [`plan_input/nothing.json`](08_reconstruction/results/plan_input/nothing.json).

## Is the certainty true?

**On published buildings.** The app writes a percentage beside every proposed wall, for 121 of the 150 excavations (buildings of up to 30 m). {{ SURELINE() }}

{{ SURE_REAL() }}

Source: [`place/sure_test.json`](08_reconstruction/results/place/sure_test.json), [`place/sure_real.json`](08_reconstruction/results/place/sure_real.json).

{{ LARGE_MD(True) }}
## The pass marks of the main completion tests

{{ HOWTO() }}

| | Criterion, written before the run | Result | |
|---|---|---|---|
{{ VERDICTS() }}

The pass marks of the later tests (larger buildings, what each input gives, how much the text must say) and of the other stations, passed and failed, are in the [main README](README.md) and in [the table of experiments](README.md#experiments-that-led-here-including-those-that-failed).
