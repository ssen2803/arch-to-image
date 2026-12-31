# Nine places in Jerusalem, and why they do not look exactly as you know them

31 December 2026 · [עברית](README.he.md)

![Nine paintings: Damascus Gate, Convent of the Sisters of Zion, St Anne and the Sheep Pools, St Alexander Nevsky, Holy Sepulchre, the Cardo, the Nea church, Holy Zion, St Peter in Gallicantu](cover.jpg)

The system that I built for the course takes a description of an excavation and a plan, builds a 3D model from them and paints it. This time I tried it on nine well-known places in Jerusalem.

**[The full page](https://ssen2803.github.io/arch-to-image/nine_places.html)** (in Hebrew) has the paintings, the plans, and 3D models that you can turn. A slider over every painting shows what is based on a source and what was completed.

> **These are hypothetical reconstructions, not documentation.** No archaeologist has checked them yet. They are also not a test of the system: the tests and their results are in the [main README](../../README.md).

![Damascus Gate: the painting, and beside it the same view coloured by the source of every part](evidence.jpg)

*Damascus Gate in the 2nd century. Left: the painting. Right: the same view, coloured by source. Blue: the lines of the walls in the plan. Green: written in the description. Yellow: assumed by rules. Grey: invented scenery. Purple: the ground.*

## What is here

| | What you see | What it rests on | What was completed |
|---|---|---|---|
| 1 | **Damascus Gate.** The northern gate of the Roman city, 2nd century | the width and depth of the gate, and the height to which the towers survive | the width of each passage, the size of the square, the height of the column |
| 2 | **Convent of the Sisters of Zion.** The Ecce Homo arch, 2nd century | all the measurements of the arch | the size of the square, and what stood above the arches |
| 3 | **The Sheep Pools.** The church between them, 5th century | the measurements of the church, its court and the pools | the court really stood on high piers above the pools. Here the pools are beside it |
| | **St Anne.** The Crusader church, 12th century | a plan from a book of 1864 | the heights, the dome and the roof |
| 4 | **St Alexander Nevsky.** The street entrance of Constantine's church, 4th century | a front wall with two doorways, and three columns | the court and the basilica, after a reconstruction by scholars |
| 5 | **Holy Sepulchre.** Constantine's church, 4th to 7th century | the measurements of the round building and of the basilica | the heights and the roofs. The tomb itself is not drawn |
| | **Holy Sepulchre.** The Crusader church, 12th century | a plan from an old atlas of church architecture | the heights, the dome and the roofs |
| 6 | **The Cardo.** A section of the main street, 6th century | the width of the street and of its covered walks | the distance between the columns, and the size of the shops |
| 7 | **The Nea.** Justinian's church, dedicated in 543 | a reconstruction by scholars. Few remains were found | the doors, the number of columns, the heights and the roofs |
| 8 | **Holy Zion.** The basilica on Mount Zion, late 4th century | a reconstruction by scholars. Few remains were found | almost the whole plan |
| 9 | **St Peter in Gallicantu.** The church on the slope, late 5th century | the foundation lines, and a row of piers on the north | the width of the hall, the columns and the apse |

## Why they do not look exactly as you know them

- **What went in.** Each place got one short paragraph and a plan, not an excavation report. Nine of the 11 plans are schematic: they were drawn from published measurements. A measurement that was not published is a guess. [The texts and the plans are here](inputs/README.md).
- **The sources disagree.** Two rows of columns were uncovered in the Nea, and that is how I built it. Some scholars think that there were probably four. I built Holy Zion 34 m wide, and another source gives 40 m. There is no agreement on the size of the Sheep Pools either.
- **One period.** Every painting shows one period. At Damascus Gate you see a gate of the 16th century today, and at the Holy Sepulchre mostly the Crusader building.
- **What was completed.** The heights, the roofs and the openings almost always come from rules. The ground under every building is flat, and the houses around it are invented.

St Anne still stands almost whole. So it is the easiest place to see where the system is wrong.

## Why I did not use the reports of the Israel Antiquities Authority

1. **The list.** The Authority approved in writing the use of a closed list of 44 reports of *Hadashot Arkheologiyot* in this project. The nine places are not on the list.
2. **Publication.** Even from the approved reports I may publish only a small number of examples, inside the course presentations and with credit. The rest stays on my own computer. An open page like this one needs a separate approval.
3. **Time.** The places were chosen on 30 December, and the pictures were made the same night. A new report needs approval first.

So I used only open sources. The system does run on reports of the Authority, separately, and from them I publish only counts and averages.

An excavation report with a plan would replace some of the guesses: measured walls instead of a schematic plan, levels instead of an assumed height, and building phases kept apart.

## What is next

I would like to build one of these places from an excavation report with a plan as well, if the Authority approves the use and the publication. Then two reconstructions of the same place can stand side by side, one from open sources and one from an excavation report, and show what changed.

## How it was made

A language model that runs on my computer reads the description and lists facts, each with its quote. The walls are measured on the plan. Heights, roofs and materials come from the description, or from rules of the period when it does not give them. Then Stable Diffusion 1.5 paints over the 3D model. The plans of these places count as complete, so the networks that I trained to complete walls added no wall here.

The short texts and the schematic plans were prepared with an AI assistant from the sources below. No copyrighted drawing was copied.

## Sources and licences

- **Plans from books (public domain):** E. Pierotti, *Jerusalem Explored* (1864); G. Dehio and G. von Bezold, *Die kirchliche Baukunst des Abendlandes*.
- **Measurements and descriptions:** L.-H. Vincent and F.-M. Abel, *Jérusalem nouvelle* (1914–1926), measurements only; G. Jeffery, *A Brief Description of the Holy Sepulchre* (1919); Theoderich, about 1172, translated by A. Stewart; the [churches database of the Hebrew University](https://dig.corps-cmhl.huji.ac.il/); Wikipedia; [BiblePlaces](https://www.bibleplaces.com/cardo/); [the Sheep Pools, after S. Gibson](https://ferrelljenkins.blog/2020/07/09/the-pool-of-bethesda/). The full page has the links of every place beside it.
- **Map:** © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL.
- **Ground heights:** produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30.
