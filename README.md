# Thyroid Hormone Receptor Beta Agonism in MASH: Hepatic Versus Cardiac Transcriptomics, FAERS Safety, and Isoform Selectivity

Passed internal AI review (2026-12-07).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24947013.svg)](https://doi.org/10.5281/zenodo.24947013)
[![Verified Reproducible](https://img.shields.io/badge/Verified-Reproducible-16a34a.svg)](PROOF_CERTIFICATE.json)
[![CI Verify](https://github.com/jmbailey-bio/THRB-Resmetirom-MASH-Cardiometabolic/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/THRB-Resmetirom-MASH-Cardiometabolic/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Author:** Jacob M. Bailey (Independent Researcher, ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772))  
**Date:** December 7, 2026  
**Preprint:** [`THRB_Resmetirom_MASH_Cardiometabolic_Preprint.pdf`](THRB_Resmetirom_MASH_Cardiometabolic_Preprint.pdf) | [`THRB_Resmetirom_MASH_Cardiometabolic_Preprint.md`](THRB_Resmetirom_MASH_Cardiometabolic_Preprint.md)  
**Preprint DOI:** [10.5281/zenodo.24947013](https://doi.org/10.5281/zenodo.24947013)

---

## Overview

This repository provides a reproducible four-pillar empirical investigation of selective thyroid hormone receptor beta (`THRB`) agonism in metabolic dysfunction-associated steatohepatitis (MASH), spanning Open Targets genetics, zero-overlap hepatic versus cardiac human transcriptomics, 2025–2026 official FDA FAERS pharmacovigilance, ten-structure dual-isoform (`THRB` vs. `THRA`) 1,000-point X-ray Shrake–Rupley SASA ablation, and rigid-crystal analog screening with mandatory same-isoform controls.

### Headline Empirical Findings

1. **Like-for-Like Hepatic-Versus-Cardiac Isoform Inversion (`N = 817` unique GSMs, 0 overlap):** Across length-normalized RNA-seq cohorts, hepatic *THRB* exceeds *THRA* by 4.27- to 5.60-fold (`GSE213621` FPKM-rescaled TPM and `GSE130970` Salmon TPM) while remaining abundantly expressed in MASH despite *PPARA* (Hedges' *g* = −0.97, HKSJ *q* = 0.019; *k* = 5) and *ABCB11* (−1.30, *q* = 0.019; *k* = 4, *N* = 169) depletion, whereas University of Colorado Anschutz left ventricles (`GSE116250`, RPKM) invert to *THRB*/*THRA* = 0.292 (14.6- to 19.2-fold length-normalized shift). Matched Affymetrix `GPL11532` probes (`THRB` = `8085797`, `THRA` = `8007008`) independently replicate this inversion (`+0.73` in `GSE48452` liver vs. `−1.57` log2 units in `GSE57338` UPenn myocardium), and full 18-gene LOCO sensitivity preserves directionality for *PPARA*, *ABCB11*, *COL1A1*, *COL3A1*, and *TIMP1* across every omitted study.
2. **Lower Cardiac `THRA`-Linked Reporting, Multiplicative Statin DDI Interaction, & GLP-1RA Balance (`N = 1,899,130` FAERS cases, 2025Q3–2026Q3):** Across 50,422 single-agent primary-suspect reports using collinearity-guarded IRLS models (omitting 97.3%-missing resmetirom sex under a >85% positivity guard; 94.1% Madrigal PSP provenance), resmetirom (`n = 1,573`) shows 97.4% lower atrial fibrillation/flutter reporting (adjOR 0.026, *q* = 5.23e−04) and 78.0% lower palpitations/tachycardia (adjOR 0.220, *q* = 2.21e−08) than levothyroxine (`n = 4,227`), and 96.2% lower fluid retention/heart failure (adjOR 0.038, *q* = 1.60e−17) than pioglitazone (`n = 80`). Within MASH-restricted resmetirom reports, FDA-capped statins (`n = 285`) show a 4.70-fold adjusted myopathy/CPK signal (*q* = 0.026) backed by positive multiplicative `Resmetirom × Capped_Statin` interactions versus levothyroxine (OR 6.20, *q* = 0.010) and semaglutide (OR 3.23, *p* = 0.016, *q* = 0.057), while statin-adjusted negative controls (*q* ≥ 0.74) and concomitant GLP-1RAs (`n = 186`; all *q* ≥ 0.80) remain null.
3. **Single-Residue R1 Selectivity Decomposition Across 10 Human X-Ray Structures (`1,000`-Point SASA):** Retaining modified canonical polymer residues (`2H79 M388C [CAS388]`, `CAS392`, `3GWS CAS*`, `8RQN CAF434`), `THRB Asn331` ↔ `THRA Ser277` is the sole divergent contact ≤4.5 Å across all 242 pocket contacts. Selective agonists gain +1.39% (`8RQN`/`8RQO`) to +1.68% (`1NAX`/`1NAV`) extra R1 burial versus −0.53% for native T3 (`3GWS`/`2H79`), associated with `Asn331`-linked repositioning to engage `Arg320` (`1.02%` in `1NAX` vs. `0.00%` exclusive `Arg266` burial in `1NAV`), with 0.000% coactivator and crystallographic symmetry-mate burial deltas across all 10 structures and 13/20 ClinVar Pathogenic/Likely Pathogenic variants within 4.5 Å.
4. **Rigid-Crystal Analog Screening With Same-Isoform Controls (`THRB-OPT-1..6`):** Six clash-free, zero-alert (PAINS/Brenk/Ro5 = 0) lower-lipophilicity in-silico hypotheses across Series A (`8RQN`, Crippen cLogP 1.05–1.46, rigid `THRB` 3.19–4.10 Å) and Series B (`9IX5`, cLogP 2.50–3.10, rigid `9IX5` 3.46–3.58 Å) are archived strictly as computational hypotheses. Mandatory same-isoform rigid negative control (`THRB 8RQN → 9IX5`, 0.82–0.93 Å clash at conserved `Met442`) matches rigid `THRA 8RQO` (0.53–0.92 Å at `Met388`), showing cross-chemotype induced-fit remodeling rather than THRA-specific steric exclusion.

---

## Repository Structure & Reproducibility

| Pillar | Script | Tracked CSV Outputs |
| :--- | :--- | :--- |
| **Pillar 1** | [`geo_thrb_mash_atlas.py`](geo_thrb_mash_atlas.py) | `thrb_genetics_trials_summary.csv`, `thrb_human_variants.csv`, `geo_thrb_cohort_audit.csv`, `geo_thrb_expression_results.csv` |
| **Pillar 2** | [`faers_thrb_mash_analysis.py`](faers_thrb_mash_analysis.py) | `fda_thrb_label_comparison.csv`, `faers_thrb_cohort_audit.csv`, `faers_thrb_results.csv`, `faers_thrb_combo_benchmark.csv`, `faers_thrb_multivariable_audit.csv`, `faers_thrb_durations.csv` |
| **Pillar 3** | [`pdb_thrb_thra_selectivity_sasa.py`](pdb_thrb_thra_selectivity_sasa.py) | `pdb_thrb_sasa_summary.csv`, `pdb_thrb_atom_sasa.csv`, `pdb_thrb_pocket_contacts.csv`, `pdb_thrb_variants_distance.csv` |
| **Pillar 4** | [`validate_thrb_analogs_rdkit.py`](validate_thrb_analogs_rdkit.py) | `thrb_analog_candidates.csv` |
| **Figures & PDF** | [`make_thrb_figures.py`](make_thrb_figures.py), [`build_pdf.py`](build_pdf.py) | `figures/Figure1..4*.png`, `THRB_Resmetirom_MASH_Cardiometabolic_Preprint.pdf` |

### Clean-Room Reproduction (Python 3.12)

```bash
python3 -m venv .cache/venv
.cache/venv/bin/pip install numpy pandas scipy statsmodels matplotlib biopython rdkit requests markdown pillow pymupdf
.cache/venv/bin/python -B geo_thrb_mash_atlas.py
.cache/venv/bin/python -B faers_thrb_mash_analysis.py   # auto-downloads 2025Q3-2026Q3 FDA FAERS ZIPs if absent
.cache/venv/bin/python -B pdb_thrb_thra_selectivity_sasa.py
.cache/venv/bin/python -B validate_thrb_analogs_rdkit.py
.cache/venv/bin/python -B make_thrb_figures.py
.cache/venv/bin/python -B build_pdf.py
```

## License

Released under the [MIT License](LICENSE).
