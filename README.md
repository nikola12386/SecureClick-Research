# SecureClick Research

Reproducibility artifacts accompanying **Cross-Dataset and Temporal Evaluation of Phishing URL Detection Under Strict False-Positive Constraints**, prepared for submission to IT 2027. Author: Nikola Petrović (ALFA BK University, Belgrade, Serbia).

The study evaluates compact URL/host lexical features and character TF-IDF using source-validation thresholds in within-corpus, cross-corpus and chronological scenarios. Archived DNS and retrospective sensitivity analyses are exploratory. The code scores URL strings offline; never visit URLs from either dataset.

## 1. Data and environment

See [dataset provenance and terms](DATASETS.md). No raw datasets, per-record predictions, score caches, or raw DNS/IP identities are distributed. Obtain the datasets directly from their publishers under the applicable terms. The original frozen sample and source-file checksums are in `reference/phase3/audit.json`.

The observed run environment (Windows, Python 3.15.0, NumPy 2.5.5, scikit-learn 1.10.0, tldextract packaged PSL) is recorded in `reference/phase3/environment.txt` and `requirements.txt`. These are the recorded versions, not a guarantee of installation on other platforms or later dates.

From PowerShell, create or use a compatible local environment:

```powershell
py -3.15 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py verify_release.py
& $py -m unittest discover -s tests -v
```

The unit tests use invented inputs and do not reproduce the study metrics. All frozen source checksums must match before a dataset replay.

## 2. Local sample reconstruction

Place the exact original samples under the ignored `data/` directory, as `phreshphish_sample.csv` and `deepurlbench_phase2.csv`, together with their original `.manifest.json` companions. For new local collection from the pinned datasets, the original scripts are:

```powershell
& $py collect_phreshphish.py --revision eca603e0ecd4f698f8d4d226c088659e72681239 --seed 2027 --train-per-class 3000 --test-per-class 2000 --max-scan-per-split 40000 --output data/phreshphish_sample.csv
& $py phase2_collect.py --parquet data/urls_with_dns.parquet --output data/deepurlbench_phase2.csv
```

Download the pinned DeepURLBench Parquet file (described in DATASETS.md) directly from its publisher; `phase2_collect.py` checks the expected Parquet SHA-256. The sampled CSV hashes must match before any replay. The original manifests are also archived in `reference/manifests/`. A newly created manifest records a new collection timestamp: preserve it separately if you use the historical frozen manifest for replay, and do so only after establishing identical CSV bytes and all other manifest parameters. Do not replace historical timestamps with new ones or claim a different data version reproduces the original run.

```powershell
& $py verify_release.py --samples
```

## 3. Replaying the study

The original main and phase-2 aggregate audit records are under `reference/legacy/`. They are read-only inputs to subsequent scripts. Output directories must not already exist.

```powershell
# Replay the original core (writes new local results)
& $py phase3_evaluate.py --original-results reference/legacy/main --deep-results reference/legacy/phase2 --bootstrap 5000 --output results/phase3_replay

# Audit historical results against the immutable references.
# The archived strict replay originally stopped at small AP differences.
& $py secureclick_final_audit.py --original-results reference/legacy/main --deep-results reference/legacy/phase2 --reference reference/phase3 --output results/final_audit_replay

# Run the approved historical extension using its exact reviewed replay archive files.
& $py secureclick_final_extension.py --original-results reference/legacy/main --deep-results reference/legacy/phase2 --reference reference/phase3 --replay reference/final_extension --output results/final_extension_replay
```

The last command verifies the exact historical replay bytes before fitting the fixed n-gram baseline and validation diagnostic. The strict reproduction report is retained unchanged. The original strict replay did not meet its numerical tolerance because of small ranking-metric differences; displayed AP/AUC and reported confusion counts were verified. Do not interpret the archived continuation as bitwise reproduction.

### Additional exploratory checks

```powershell
# Fixed source-training refits are explicit; the test cohorts remain fixed.
& $py secureclick_rev11_analysis.py --original-results reference/legacy/main --deep-results reference/legacy/phase2 --reference reference/phase3 --extension reference/final_extension --refit-missing --output results/rev11_replay

# Read-only audits: no additional model fitting.
& $py secureclick_rev13_diagnostic.py --original-results reference/legacy/main --deep-results reference/legacy/phase2 --reference reference/phase3/audit.json --output results/rev13_replay
& $py secureclick_rev16_host_audit.py --original-results reference/legacy/main --deep-results reference/legacy/phase2 --reference reference/phase3/audit.json --output results/rev16_replay
```

The original HGB/M4 validation replay and cache-only scripts are included. They require the original private diagnostic JSON/cache, which contains anonymous per-record values and is intentionally not distributed. Use `validation_blocker_summary.py` to reconstruct the aggregate comparison from the original source-training and validation records without that private cache. This additional aggregate-only entry point was extracted from the archived replay procedure for packaging; it has not been executed on the original data here. It verifies all six original source hashes and the original sample checksums before fitting, then checks the published blocker counts and DNS summaries. Run:

```powershell
& $py validation_blocker_summary.py --audit reference/phase3/audit.json --output results/validation_blocker_summary.json
```

Figure 1 as embedded in the manuscript is included in `figures/Fig1_as_in_manuscript.png`. `generate_fig1_matrix_legacy.py` preserves an earlier plotting implementation with the original scenario-letter labels (optional Matplotlib dependency; not used for any experiment).

## 4. Preserved aggregate artifacts

| Folder | Content |
| --- | --- |
| `reference/legacy/` | Initial within-source and chronological/cross-source aggregate audits and metrics |
| `reference/phase3/` | Core results, monthly results, DNS sensitivity, bootstrap, frozen scientific environment |
| `reference/final_extension/` | Approved replay report, character baseline, rankings and blocker aggregates |
| `reference/rev11_analysis/` | Paired F1 and validation domain-cap case study |
| `reference/rev13_diagnostic/` | Domain distribution and host shift |
| `reference/rev16_host_audit/` | Host raw-feature AUC and domain concentration |
| `reference/manifests/` | The two original manifest objects extracted from the frozen audit |

The release integrity check verifies those files against the included manifest. It does not retrain a classifier or establish upstream label validity. The actual study data and exact scientific run environment are required for numeric reproduction.

## 5. Rights and citation

The code is publicly visible for inspection; no separate open-source license is granted. Third-party software and datasets retain their respective terms. Cite the accompanying manuscript if available, and this repository using [CITATION.cff](CITATION.cff). No DOI or acceptance status is asserted.
