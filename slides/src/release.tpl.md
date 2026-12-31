ArchaeoLayout takes an excavation report and an excavation plan, completes the part of the building that was not excavated, raises it in 3D, and paints it for a period that the user chooses. Every part of the result says where it comes from: excavated, written in the report, proposed by the networks, or assumed by a rule.

This is the final version of a course project in Deep Generative Models, Holon Institute of Technology (HIT), Fall 2026.

**Look first:** [final talk](https://ssen2803.github.io/arch-to-image/final.html) · [the app, recorded](https://ssen2803.github.io/arch-to-image/demo.mp4) (100 seconds) · [a 3D model to turn](https://ssen2803.github.io/arch-to-image/model_dig.html) · [nine places in Jerusalem](https://github.com/ssen2803/arch-to-image/blob/main/posts/nine_places/README.md) · [README](https://github.com/ssen2803/arch-to-image#readme)

## How it works

1. **Read.** A local language model lists facts from the report, in Hebrew or English. A program checks that every quote is in the text.
2. **Measure.** The walls on the excavation plan are measured in metres.
3. **Complete.** Two networks that I trained propose eight complete plans. New walls come only from this station, and it cannot move a wall that was found.
4. **Raise.** Rules turn the plan into a 3D model. Every rule names its source or says that it is an assumption.
5. **Paint.** Stable Diffusion 1.5 with ControlNet paints the model. The doors and windows of the model are written back into the painting.

Everything runs on one laptop with a 6 GB GPU. The report and the plan stay on the computer.

## What the tests showed

{{ SHORT() }}

{{ TALLY_SHORT() }} Every pass mark is in the [README](https://github.com/ssen2803/arch-to-image#results), and the tables are in [`results/final.md`](https://github.com/ssen2803/arch-to-image/blob/main/results/final.md). {{ ORDER_SHORT() }}

## New since the midterm (16 December)

- Two trained networks complete a building: a plain network says where walls are likely, and a diffusion model draws complete plans from that. They learned from 32,000 plans drawn by rules. The first of four training steps also used 44 real buildings, and none of them is in the test.
- The 3D stage, with thirteen sheets of periods and regions. Every line in them names its source or says "assumption".
- An app in the browser, for a report in Hebrew or English and a plan. It saves the whole result as one file.
- Buildings of up to 60 m, completed in overlapping parts.
- The number of a locus or a wall joins the sentence in the report, the place on the plan, and the place on the 3D model. The app also helps an editor compare a report with its plan. It lists the numbers that are written in only one of the two, shows which places the report mentions beside each missing one, and points to numbers that differ in one digit and may be the same place.
{{ APPROVED_SHORT() }}

## What it does not claim

- That a painting shows the site as it was. It is a hypothetical reconstruction.
- That the networks are better than a simple rule on plans of real excavations. They are not, so the app also shows the answer of the rule.
- That the test was blind. I had seen the test plans before the program that draws the training plans was finished.
- That it can rebuild a castle or a town. It completes one building at a time.

## Run it

The steps are under [Reproduce](https://github.com/ssen2803/arch-to-image#reproduce). The trained weights are not in the repository. They are available on request, except weights that learned from approved plans.

## Data and licences

The code and the generated data are [MIT](https://github.com/ssen2803/arch-to-image/blob/main/LICENSE). The sources of the published buildings and their licences are in the [README](https://github.com/ssen2803/arch-to-image#licence-citation-and-credits). Reports of the Israel Antiquities Authority were used under written approval. {{ EXAMPLED("No text, plan or photo of theirs is here, only counts and averages", "Apart from one example with its credit, in the final PDF and PowerPoint, no text, plan or photo of theirs is here, only counts and averages") }}. AI coding assistants wrote most of the code and drafted the texts.

<details>
<summary><b>בעברית</b></summary>

<div dir="rtl">

המערכת מקבלת דו"ח חפירה ותוכנית, משלימה את מה שלא נחפר, בונה מודל תלת-ממדי ומציירת אותו בתקופה שהמשתמש בוחר. ליד כל חלק כתוב מאיפה הוא: נחפר, כתוב בדו"ח, הוצע על ידי הרשתות או הונח לפי כלל.

{{ SHORT_HE() }}

הסבר נוסף: [README בעברית](https://github.com/ssen2803/arch-to-image/blob/main/README.he.md).

</div>

</details>
