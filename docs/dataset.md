# Dataset acquisition

Use [Kelly et al., Synthetic and real imagery of extrusion from bioprinter](https://doi.org/10.5281/zenodo.13939763), version 1. Download `sub-buildplate-images.zip` from Zenodo. The expected MD5 is `daed76ffe746e7c163a4107e846b05ea`. The upstream code snapshot is [aiPRINT Publication](https://doi.org/10.5281/zenodo.13981630).

Run the [Phase 1 acquisition and audit instructions](../research_audit/scripts/REPRODUCE.md) from the repository root. Leave the downloaded data under `research_audit/raw_data/` locally. Allow at least 25 GB for acquisition and extraction. Full-data training may require substantially more scratch space. Use the authoritative fit and evaluation rosters under each phase. Keep the reserved official test frozen and use it only for reproducing the predefined evaluation.
