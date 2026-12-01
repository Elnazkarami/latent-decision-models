# Changelog

User-facing changes by release: what you can do with the package, and any correction to a published result. Day-to-day development is in the git history.

## Unreleased

**Figures:**
- `ldm figures` draws the result figures as SVG, only from the reports and the trial table (optional `[plots]` extra): EEG time course, EEG + behavior fusion, confidence by accuracy, fMRI pilot, and the comparison with the original publication. They are embedded in the [research report](docs/REPORT.md) and the detailed pages, and a test checks that the committed figures match a fresh build.
- A ds007474 figure shows the group-level model comparison (summary statistics only; the OSF source has no license).

**Analysis change:**
- ds002158: sub-20 is now excluded from the primary behavioral analyses (baseline and confidence model), as it already was from all neural analyses: its side labels cannot be verified. This decision was made after the results were known. The 20-subject results become sensitivity analyses (`configs/*_with_sub-20.yaml`), and no conclusion changes. Headline values: behavior MAE 0.137 (was 0.136), GEE interaction −1.92, p = 0.003 (was −1.73, p = 0.006). The comparison with the original paper keeps all 20 subjects.

**Corrections to reported results:**
- ds007474: the hybrid's held-out advantage over model-free learning is 1,083 log-likelihood units (1,083.5), not 1,084 as previously printed. This was a rounding error; the interval and the conclusion are unchanged.

## 0.1.1 (2026-11-26)

**Citation:** author name and ORCID added to `CITATION.cff` and the package metadata.

**Fixes:**
- The ds007474 loader ignores hidden files. Before, macOS `._*` metadata files on exFAT/FAT drives were read as behavior files and loading failed.

**Reproducibility:**
- [`reproduce/cleanroom.sh`](reproduce/cleanroom.sh) regenerates every committed report from a fresh clone. It can reuse an earlier, hash-checked OSF download (`OSF_LOCAL`) when the OSF API is unavailable. Results: [validation, part 2](docs/VALIDATION.md).

## 0.1.0 (2026-11-25)

First release.

**What it provides:**
- **Task adapters** for OpenNeuro ds002158 (confidence after one's own and observed decisions; behavior, EEG, fMRI) and ds007474 (two-step task; behavior from OSF). They validate strictly and align events to recordings by timing.
- **Confidence modeling:** behavioral baselines with subject-disjoint evaluation, a second-order signal-detection model with recovery studies, and metacognitive sensitivity.
- **Two-step reinforcement learning:** model-free, model-based and hybrid models, win-stay/lose-shift and arbitration variants, empirical-Bayes fitting, and recovery on real task schedules.
- **In-scanner EEG:** gradient and heartbeat artifact removal (template subtraction, OBS, ICA), a planted-signal retention test, epochs, and leave-one-run-out / leave-one-subject-out decoding with permutation and group tests.
- **fMRI:** metadata audit without downloading images, design diagnostics, budgeted derivative downloads, single-trial (LSS) ROI estimates with optional HRF derivatives, positive controls, and a timing diagnostic.
- **Behavior + EEG fusion:** stacked linear and small PyTorch models.
- **[Research report](docs/REPORT.md):** every result with its evidence level.

**Corrections to reported results:**
- The ds002158 fusion write-up first quoted the earlier "confidence beyond behavior" EEG decoder as r = 0.16. It is r = 0.08 within subject. The fusion conclusion is unchanged.
- Fixes from a code review before this release changed no reported numbers. They covered undefined-score p-values, Holm families with untested cells, and crashes in edge cases.
