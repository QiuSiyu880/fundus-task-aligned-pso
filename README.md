# Task-Aligned Objective for Retinal Image Enhancement

Course project for *Applied Artificial Intelligence in Biomedical Applications*.
Siyu Qiu · 60399106 · supervisor Alan · 2026-12-04

---

## What this is

A fundus image is `I = L · R`: illumination times reflectance. The standard way to
enhance it is to divide out the illumination and then tune five parameters
(illumination blur, gain, gamma, clip, unsharp amount) by hand, scoring the result
with a **generic image-quality index** that needs no reference image.

This project measures what happens when you replace that index with a
**task-aligned detectability index**, and then lets a swarm search find the
optimum under both.

The finding is not that one optimiser is faster than another. It is that **the two
objectives disagree**, measurably and reproducibly, and that the disagreement has
a clinical consequence.

## The one number

Over 120 sampled parameter settings, the correlation between the generic quality
index `J` and the detectability index `D` is

```
r = -0.617
```

Negative. Optimising the obvious thing moves the image **away** from the task.
The hand-tuned default in the textbook chain gains ~76 % on `J` and loses ~12 % of
its detectability in the process.

## Results

| What | Result |
|---|---|
| Conflict | `r = -0.617` over 120 settings; hand-tuned default `J 0.620 / D 4.42` vs raw `J 0.353 / D 5.03` |
| Search at 240 evaluations, 5 seeds | PSO on `D` **8.94 ± 0.77** vs GA 8.41 ± 0.64 vs random 8.42 ± 0.37 |
| Paired tests | PSO − random **+6.2 %** (Wilcoxon p = 0.44, 3/5 seeds); PSO − GA **+6.3 %** (p = 0.06, 5/5) |
| Ablation (particles / iterations, matched budget) | 24/10 → 8.23, 12/20 → 8.40, 10/24 → 8.49, 8/30 → 8.66 |
| Held-out implants | PSO on `D` **11.46**, raw 8.49, hand-tuned 6.48, PSO on `J` **3.55** |
| Detection rate at z > 5, held-out | 78 % / 71.5 % / 66.5 % / 17.5 % for `D`-opt / raw / hand / `J`-opt |
| Fuzzy triage, identical 9 rules | `D`-optimum → score 51, *re-capture / re-check*; `J`-optimum → score 20, *"normal, routine follow-up"* |

Two of these are deliberately unflattering and are reported as such: five seeds
cannot separate PSO from random search significantly, and the ablation went the
opposite way to the prediction (more particles beat more iterations).

## Why the quality optimum is dangerous, not just worse

It has the **higher** `J` of the two optima. It is the setting a quality-driven
pipeline would ship. Its response gain is **negative** (−0.57): the lesions were
suppressed rather than enhanced. Fed into the same nine fuzzy rules, it is the
setting that sends the patient home.

That is the whole argument for measuring the objective instead of assuming it.

## Method

- **Optics**: illumination–reflectance model, flat-field division on the red-free
  green channel (haemoglobin absorption 540–570 nm), σ-blur estimate, gain, gamma,
  percentile clip, unsharp mask. Five parameters, four orders of magnitude.
- **Generic objective `J`**: 0.40 entropy + 0.25 local contrast + 0.15 sharpness
  − 0.12 noise − 0.08 saturated pixels. Reference-free, as in the literature.
- **Task-aligned objective `D`**: an observer-style d′ on a synthetic phantom with
  known lesion positions, `D = mean_i (c_i − median(A_i)) / (1.4826 · MAD(A_i))`,
  core 2 px, annulus 5–12 px.
- **Search**: PSO (lecture notes LN10/LN11) in a unit hypercube with inertia
  annealed 0.9 → 0.4; GA (LN08) and random search as equal-budget controls,
  240 evaluations each, 5 seeds.
- **Decision layer**: Mamdani inference (LN04/LN05), 3 inputs, 9 rules, min
  implication, max aggregation, centroid defuzzification.

Nothing outside the lecture notes is used: no deep networks, no GPU, no external
dataset download.

## Files

```
code/drpso.py       optics model + PSO with inertia annealing
code/objectives.py  the generic index J and the task-aligned index D
code/evaltools.py   metrics: contrast table, held-out z-scores, detection rates
code/run_final.py   every experiment in one run, writes out/results.json
out/results.json    the single source of truth for every number above
figs/               the four figures, rebuilt from results.json
```

## Reproduce

```bash
pip install -r requirements.txt
python code/run_final.py
```

That runs the conflict test, the optimiser comparison, the ablation, the held-out
validation and the fuzzy triage, then writes `out/results.json` and the four
figures into `figs/`. It takes roughly 20 minutes on 16 cores.

`out/results.json` is committed, so the figures can be rebuilt in seconds without
re-running the search:

```bash
python code/run_final.py --figs
```

The fundus image is the one bundled with scikit-image (`skimage.data.retina()`,
with `skimage.data.microaneurysms()` as its annotation mask), so the repository
needs no dataset download and no credentials.

## Limitations

One public image, no patient-level statistics. Lesions are Gaussian phantoms, not
confirmed microaneurysms — the annotations shipped with the image do not align
with the visible lesions (AUC 0.47), which is why the phantom is used at all. The
default setting is unusable without the search, so the comparison is against a
straw man by construction; that is stated rather than hidden.

## Licence

Code MIT. The fundus image is public-domain material redistributed for coursework;
check the original source before any further use.