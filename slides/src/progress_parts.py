"""Text blocks of the progress deck that depend on work still running (papers table, version 6). Read by build_decks.py."""

PAPERS = """<table class="pad tight">
<tr><th style="width:15%">Paper</th><th style="width:13%">Task</th><th style="width:20%">Method and data</th><th style="width:17%">Metric and result</th><th style="width:15%">Limitation</th><th>What we take</th></tr>
<tr><td><b>Raster-to-Vector</b>, Liu et al., ICCV 2017<br><span class="mut">354 citations</span></td><td>Floor plan image to vector walls and rooms</td><td>CNN junction heatmaps + integer programming; 870 annotated plans</td><td>Wall junctions: precision 94.7%, recall 91.7%</td><td>Axis-aligned walls only; needs labels</td><td>Walls as a graph. Our walls are not axis-aligned, and we have no labels</td></tr>
<tr><td><b>CubiCasa5K</b>, Kalervo et al., SCIA 2019<br><span class="mut">263 citations</span></td><td>Parse rooms and icons</td><td>Multi-task hourglass CNN; 5,000 annotated plans</td><td>Room mean IoU 57.5% (49.3% after polygons)</td><td>Modern real-estate plans</td><td>The scale of labels this needs is why we use synthetic truth</td></tr>
<tr><td><b>de las Heras et al.</b>, IJDAR 2014<br><span class="mut">153 citations</span></td><td>Walls and rooms in any notation</td><td>Patch statistics for walls, then a structural graph; 122 plans, 4 notations</td><td>Wall Jaccard above 0.8 on textured sets, 0.71 on parallel lines</td><td>Each notation needs labelled examples</td><td>Our 4 drawing styles are notations; each one comes from the generator</td></tr>
<tr class="us"><td><b>Versailles-FP</b>, Swaileh et al., ICDAR 2021<br><span class="mut">11 citations</span></td><td>Walls in 17th–18th century plans</td><td>U-Net; 500 plans, masks from filters corrected by hand</td><td>Mean IoU 88.1%, Dice 93.3% (5-fold)</td><td>Hollow walls fail (Dice 34%)</td><td>Closest to us: two-line walls are the hard case here too</td></tr>
<tr><td><b>MAE</b>, He et al., CVPR 2022<br><span class="mut">17,201 citations</span></td><td>Self-supervised pretraining</td><td>Mask 75% of image patches, reconstruct them; ImageNet-1K</td><td>87.8% top-1 (ViT-H)</td><td>Natural photos, not drawings</td><td>Hide part, predict it: the training task of our layout prior</td></tr>
</table>
<div class="note" style="margin-top:26px;width:1700px"><p class="t-s"><b>The gap:</b> we found no published method that reads excavation plans automatically. The closest works use modern or palace plans with thousands of labels, or detect symbols on topographic maps. Our neighbour rule in version 6 follows the area-Voronoi page segmentation of Kise et al. (CVIU 1998).</p></div>"""
PAPERS_SRC = "Results as stated in each paper; Versailles-FP from its arXiv version. Citations: OpenAlex, 15 Dec 2026. Also relevant: House-GAN (ECCV 2020), Garcia-Molsosa et al. (Archaeol. Prospection 2021)."
PAPERS_NOTE = "Five papers and what each changed. Raster-to-Vector and CubiCasa read modern floor plans, but they need hundreds to thousands of annotated plans and assume straight, axis-aligned walls. De las Heras shows each drawing notation needs its own examples, which for us come from the generator. Versailles is the closest: old plans, a U-Net, and hollow two-line walls are where it fails, as in our data. MAE gave the training task of the layout prior. We found no method for excavation plans, which is the gap."
V6_TITLE = "Version 6: natural neighbours and W chains, a negative result"
V6_BODY = """<div class="abs g2" style="left:110px;top:160px;width:1700px;gap:30px">
<div class="sheet" style="padding:16px 22px"><h4>6a · Natural neighbours instead of KNN</h4><p class="t-xs mut" style="margin-top:6px">Two components are neighbours only if a Delaunay edge joins them, so nothing lies between them (after Kise et al. 1998). No K. The graph halves: 338,145 edges instead of 623,700, with the same AUC (0.99).</p></div>
<div class="sheet" style="padding:16px 22px"><h4>6b · 6a + chains anchored on W labels</h4><p class="t-xs mut" style="margin-top:6px">A second stage gets chain features: is the component on a predicted wall chain that reaches a W label, how far, how long. In training, 95% of nodes on an anchored chain are wall, against 18% elsewhere.</p></div>
</div>
<div class="abs" style="left:110px;top:400px;width:1000px">
<table class="pad tight">
<tr><th style="width:22%">New test sets</th><th class="n">IoU</th><th class="n">Continuous walls</th><th class="n">Stray, m² (median)</th></tr>
<tr><td>5.2 (adopted)</td><td class="n">0.764 / 0.769</td><td class="n">86.7% / 85.6%</td><td class="n">0.18 / 0.29</td></tr>
<tr><td>6a</td><td class="n">0.761 / 0.768</td><td class="n">86.4% / 85.5%</td><td class="n red">0.25 / 0.40</td></tr>
<tr><td>6b</td><td class="n">0.765 / 0.770</td><td class="n">86.3% / 85.3%</td><td class="n">0.20 / 0.31</td></tr>
</table>
<p class="t-xs mut" style="margin-top:10px">Seeds 200000 / 240000, 64 plans each, set before the run. To replace 5.2 a variant must, on both sets, raise IoU, lose at most 1 point of continuity and add at most 0.02 m² of stray.</p>
<div class="note" style="margin-top:22px"><p class="t-s"><b>Decision: both fail; version 5.2 stays.</b> 6a: lower IoU and more stray on both sets. 6b: stray +0.03 on one set, and on real plans the share of L labels inside the mask rose in 3 of 12.</p></div>
</div>
<div class="abs" style="left:1170px;top:400px;width:640px">
<h3>What the W link showed</h3>
<ul class="tick" style="margin-top:16px">
<li class="t-s"><b>Chains find walls, but walls the first stage already had.</b> Stage-2 AUC 0.990 vs 0.993; continuity of walls whose W was read: 0.889 vs 0.899.</li>
<li class="t-s"><b>The W signal is real when there is more of it.</b> With every W label read, 5.2 rises to 0.770 / 0.775 IoU, more than 6b.</li>
<li class="t-s"><b>So the simple feature wins:</b> distance from each component to the nearest W label, already in version 5.</li>
</ul></div>
<p class="src">07_plan_measure/results/v6_criteria.md (rules written before any code), v6_results.json, v6a_training.json, v6b_training.json. Thresholds tuned on the tuning sets only.</p>"""
V6_NOTE = "You asked me to change the neighbour rule and to tie walls to the W label, so I ran both as an experiment with rules written first. Natural neighbours, from a Delaunay triangulation, halve the graph with the same accuracy, but they bridge gaps that K nearest never offered, and the masks get dirtier. W chains are almost always wall, ninety-five percent, but they are walls the model had already found, so they add almost nothing. With every W label read all versions improve, and version 5.2 the most: the simple distance-to-W feature already uses the signal. Both variants fail the rule, so version 5.2 stays. A negative result, decided before I saw it."
V6_PLAN = "Done 15 Dec: version 6 (natural neighbours, W chains) failed its pre-registered rule; version 5.2 stays. Next: the round-4 misses, i.e. drawing styles the generator lacks, then QA round 5"
