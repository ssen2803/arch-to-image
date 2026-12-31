# 30 of the 50 real test buildings

These are the test buildings whose licence allows sharing. With them you can score a method on real plans without downloading anything.

![Each building, and one of its three digs below it](plans.png)

*Top of each pair: the building (walls in black, inside in grey). Below: one of its three digs. Blue walls were found, white was dug, grey is unknown. The method has to complete the grey part.*

| File | Buildings | Digs | Source and licence |
|---|---|---|---|
| `umm_el_jimal_houses.npz` | 6 | 18 | Traced for this project from H. C. Butler, *Syria*, PES II.A.3, 1913. Public domain |
| `umm_el_jimal_churches.npz` | 13 | 39 | Same |
| `pompeii_houses.npz` | 11 | 33 | Derived from OpenStreetMap, © OpenStreetMap contributors. This file is available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |

**Arrays** (masks are packed with `np.packbits(..., axis=-1)`; one cell is 25 cm):

- `plans` (buildings, 3, 128, 128): walls, inside, court. No source marks the courts of these 30 buildings, so the third mask is empty.
- `digs` (digs, 2, 128, 128): walls that were found, and the area that is known.
- `of` (digs): the building of each dig.
- `facts` (digs, 22, 8): what a typical report says about the building, as numbers. The rows are described in [`facts2_data.py`](../../../06_layout_prior/src/facts2_data.py).
- `names` (buildings): the name in Butler, or the OpenStreetMap id.

**Score the simple rule** (walls that face each other across up to 6 metres are joined, and a cut wall goes on for 4.5 metres):

```bash
cd 06_layout_prior
python src/samples.py score
```

| | Houses, Umm idj-Djimal | Churches, Umm idj-Djimal | Houses, Pompeii |
|---|---|---|---|
| F1 of the hidden wall lines, simple rule | 0.351 | 0.310 | 0.428 |

The other 20 test buildings (Shivta, Jordan) come from drawings that I may not redistribute. The results for all 50 are in [`06_layout_prior/results/dig_v3/`](../../../06_layout_prior/results/dig_v3).
