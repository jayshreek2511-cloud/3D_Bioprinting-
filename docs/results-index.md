# Experimental results index

The linked phase directories contain the underlying seed records, configurations, machine-readable metrics, and plots. The [verified tables](../research_phase12/verified_results/) consolidate results for readers. Use the source phase ledgers when checking precision and training exposure.

| Phase | Evidence |
| --- | --- |
| 1 | [Dataset audit, duplicate and leakage analyses](../research_audit/reports/MASTER_DATASET_AUDIT.md) |
| 2 | [Simulation feasibility and counterfactual trials](../research_pilots/reports/MASTER_PILOT_REPORT.md) |
| 3 | [Baselines, simulation checks, and preliminary learning](../research_trials/reports/MASTER_TRIAL_REPORT.md) |
| 4 | [Matched controls and baseline replication](../research_phase4/reports/MASTER_PHASE4_REPORT.md) · [counterfactual failures](../research_phase4/reports/COUNTERFACTUAL_FAILURE_ANALYSIS.md) |
| 5 | [Geometry supervision, specificity controls, and negative findings](../research_phase5/reports/MASTER_PHASE5_REPORT.md) |
| 6 | [Selective classification, error review, and stress tests](../research_phase6/reports/MASTER_PHASE6_REPORT.md) |
| 7 | [Distribution, interventions, and referral evidence](../research_phase7/MASTER_PHASE7_REPORT.md) |
| 8A | [Architecture audit](../research_phase8a/MASTER_PHASE8A_REPORT.md) · [split feasibility and small-data protocol](../research_phase8a_addendum/MASTER_PHASE8A_ADDENDUM.md) |
| 8B | [Spatial resolution and attention controls](../research_phase8b/MASTER_PHASE8B_REPORT.md) · [complete numeric rows](../research_phase12/verified_results/phase8b.csv) |
| 8C | [Pretrained backbones and convergence](../research_phase8c/MASTER_PHASE8C_REPORT.md) · [complete numeric rows](../research_phase12/verified_results/phase8c.csv) |
| 9 | [Scaling, source composition, and stopped arms](../research_phase9/MASTER_PHASE9_REPORT.md) |
| 10 | [Full-data training, matched controls, and adaptive inference](../research_phase10/MASTER_PHASE10_REPORT.md) |
| 11 | [Frozen reserved-test report](../research_phase11/MASTER_PHASE11_REPORT.md) · [lock](../research_phase11/FINAL_TEST_LOCK.json) · [predictions and statistics](../research_phase11/results/) |
| 12 | [Verified experimental tables](../research_phase12/verified_results/) · [statistical verification](../research_phase12/STATISTICAL_VERIFICATION.md) |

## Dataset size and training exposure

| Separate protocol | Fit image counts | Numerical evidence |
| --- | --- | --- |
| Small spatial and matched pretrained studies | 500, 1,000, 2,000, 4,000 where evaluated | [Spatial trials](../research_phase12/verified_results/phase8b.csv) · [pretrained trials](../research_phase12/verified_results/phase8c.csv) · [small source design](../research_phase12/verified_results/phase9_small_source.csv) |
| Nested balanced scaling | 4,000, 10,000, 25,000, 50,000, 100,000 | [Seed and exposure rows](../research_phase12/verified_results/phase9_balanced.csv) · [intervals and summaries](../research_phase12/verified_results/phase9_balanced_seed_summary.csv) |
| Matched real-only versus mixed source | 50,000 and 100,000 | [Complete controlled results](../research_phase12/verified_results/phase10_source_control.csv) · [contrasts](../research_phase12/verified_results/matched_source_contrasts_observed.csv) · [protocol](../research_phase10/REAL_ONLY_TRAINING_RESULTS.md) |
| Full natural mixed roster | 480,725 | [Seed and exposure rows](../research_phase12/verified_results/phase10_full_mixed.csv) · [summary](../research_phase12/verified_results/phase10_full_mixed_seed_summary.csv) |
| Full real-only roster | 322,543 | [Seed and exposure rows](../research_phase12/verified_results/phase10_full_real.csv) · [summary](../research_phase12/verified_results/phase10_full_real_seed_summary.csv) |
| Frozen official test | 122,380 test images | [Per-model metrics](../research_phase11/results/classification.json) · [paired uncertainty](../research_phase11/results/statistics.json) · [confusion matrices](../research_phase11/figures/official_confusion.png) |

[Principal scaling table](../research_phase12/verified_results/principal_scaling.csv) · [Small-data curves](../research_phase12/figures/05_small_data.png) · [Larger-scale curves](../research_phase12/figures/06_large_scale.png) · [Source comparisons](../research_phase12/figures/07_source.png)

The full-cohort contrast differs in data source, cohort size, and exposure. Use the matched source arms for controlled interpretation. Earlier descriptive seed intervals and later seed ranges are retained with their original definitions. Paired image-level bootstrap intervals on the official test quantify a different source of variability.

[Protocol-specific scaling chart](../research_phase12/figures/16_protocol_scaling.png) · [Hybrid controls](../research_phase12/figures/18_hybrid_controls.png) · [Latency](../research_phase12/figures/19_latency_all.png) · [Per-class results](../research_phase12/figures/20_class_metrics.png) · [Development and test gap](../research_phase12/figures/21_dev_test_gap.png)
