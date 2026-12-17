# Final report: plan (course change of 2026-12-08)

## What changed
The course replaced the final presentation with a **final report only**:
- paper format, **at least 5 pages of A4**, single-spaced, 10 pt, two columns;
- **due 2026-12-24**;
- submit the report plus related files if needed (code link: github.com/pnu-salih/Turning-is-Not-Stereo);
- the instructor asks us to put more effort into the experiments and into how complete the report is.

Effect on our plan: there is no "open observation" slide any more. The big-turn result
(`outputs/check_real_turns/turns.png`, plus the black-free synthetic turns) goes into the paper as its own short
subsection, labelled an open observation, alongside the limitations. The title stays.

## Page budget (two columns, 10 pt: about 900-1,000 words per page without figures)

| Section | Content | Source | Pages |
| --- | --- | --- | --- |
| Abstract | question, stereo gain, 3 findings, numbers | REPORT Summary | 0.2 |
| 1 Introduction | turning the head vs stepping sideways; why it matters for 3D foundation models; 3 contributions | proposal | 0.6 |
| 2 Related work | DUSt3R/MASt3R; monocular vs multi-view depth; small baseline and pure-rotation geometry; uncertainty and calibration of learned confidence | to write, needs references | 0.5 |
| 3 Method | 3.1 stereo gain G(I,J) and median scaling; 3.2 data: 7-Scenes, DSAC* rendered depth, alignment check (Fig A); 3.3 pair sampling over baseline × rotation (Fig A); 3.4 synthetic pure rotation H = K R K⁻¹, black-free version; 3.5 counterfactual second views; 3.6 "does it know" signals and AUROC | S1-S3, S7, S8, extra checks | 1.0 |
| 4.1 Gain vs baseline | Fig 1 + Table 1: 2% → 28% of the error | S5, S9 | 0.7 |
| 4.2 Pose vs classical | DUSt3R vs SIFT + essential matrix, translation direction per bin | S6 | 0.3 |
| 4.3 Fake second views | Fig 2 + Table 2: grey/mirror/other room ≈ no view; zoomed crop +33% | S7 | 0.5 |
| 4.4 Does DUSt3R know? | Fig 3 + Table 3: confidence AUROC 0.36, motion 0.76, order 0.67; why (Spearman) | S8 | 0.6 |
| 4.5 Open observation: big turns | black-free synthetic 20-30° (≤ 12%), controls, real turns (CIs include 0) | extra checks 1-2 | 0.4 |
| 5 Discussion and limitations | 3 indoor scenes, heads 1 sequence, median scaling, τ choice | REPORT | 0.4 |
| 6 Conclusion | | | 0.2 |
| References | about 12-15 entries | | 0.3 |
| **Total** | | | **about 5.7** |

The 5-page minimum is met with the results we already have, before any extra experiment.

## Optional extra experiments ("focus on experiments"), cheapest first
1. **Add fire and pumpkin** (their train depth is in the kept 30.5 GB archive): 3 → 5 scenes, answers the
   "only 3 scenes" limitation. Extract + rerun S4-S8 on the new pairs; roughly one evening of background GPU time
   (to be estimated before starting).
2. **Second model: MASt3R** (checkpoint already in the feasibility folder): does the same curve hold for a newer
   model? Same pairs, same scripts with a model switch.
3. **Phone-capture case study** (needs the student to film): real-world check outside 7-Scenes.

## Format
Not decided yet. No LaTeX is installed on this machine. Options: LaTeX on Overleaf (a standard two-column 10 pt
template such as IEEE conference) or Word.
