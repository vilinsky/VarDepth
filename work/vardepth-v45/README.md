# VarDepth

VarDepth combines read likelihoods and reference-panel haplotype context for autosomal diploid SNV and short-indel inference. This development branch contains the **0.45.0-dev1 caller**, the **v46 assay-specific indel filter**, its v44/v45 parent policies, and benchmarks on public HG005 and HG002 data. The parent article snapshot is Git commit 96b56f8ef197e378403411006b9bcd20a494ccda.

The reference context is probabilistic. The implementation does not replace the FASTA with an imputed genome or remap all reads to a personalised reference.

## Contents

- `caller/`: development caller with indexed local assembly, source, build scripts, configuration and weights. The prebuilt modules are platform-specific. `RELEASE_LOCK.json` records the development caller file hashes and identifies the frozen parent lock.
- `filter/`: canonical scoring of complete diploid nonreference calls, native scorer and original `model44.json`. Select an indel policy explicitly with a compatible model JSON.
- `benchmark/`: article aggregate block counts and replay, with separate paired filter and assembly pilots. No individual callsets, BAM/CRAM files, reference panel genotypes or raw training matrices are included.
- `docs/`: methods and reproducibility notes.

## Filter calls with v46

Run from the repository root with NumPy and pysam. First produce the v42 sensitivity VCF for the sample and chromosome. Use the raw caller VCF with its original allele catalog as input to that step. Supply a new output path for each command.

```sh
python filter/select_calls42.py --source calls.vcf.gz --profile sensitivity --output sensitivity.vcf.gz
python filter/apply46.py --source sensitivity.vcf.gz --output wes.filtered.vcf.gz --assay wes --capture design.bed.gz
```

| `--assay` | BED argument | Decision for eligible short indels |
|---|---|---|
| `wgs` | Omit | v45 high-depth policy throughout, with its v44 fallback |
| `lowpass` | Omit | Low-coverage classifier at all depths, cutoff 0.45 |
| `wes` | `--capture` | v45 inside capture, WES classifier outside, cutoff 0.40 |
| `hybrid` | `--capture` | v45 inside capture, hybrid classifier outside, cutoff 0.425 |

`design.bed` or `design.bed.gz` is the laboratory capture design on the input reference. Routing uses the original VCF anchor `POS−1` in a zero-based half-open BED interval. A deletion with its anchor outside the target follows the outside policy even when it overlaps a target. The 100-bp exclusion used for reporting off-target accuracy applies only to the benchmark. Both outside classifiers operate at all observed depths. Inside capture the v45 high-depth policy applies when `max(DP, ADP) ≥ 10`.

The sparse model changes `FILTER` on eligible short indel calls. `GT`, phase and genotype likelihoods remain available in the output. `FORMAT/V44P` reports the parent v44 correctness estimate where evaluated and can be missing when v44 skipped scoring. The new classifier probability is internal. Read the final decision from `FILTER`. The CLI writes the compressed VCF, its `.tbi` index and a `.filter.json` receipt. The WGS recipe returns a v45 receipt.

The default policy file `filter/model46_sparse.json` has SHA-256 `21075e5b01f2b1d6bec3e2962ecf7a50dcd76eb7b19cd34d4ada40c5c267f2fc`. `--policy` accepts a compatible alternate sparse policy for the three sparse-mode recipes. Inference requires the sensitivity VCF, bundled weights and the capture BED for the two capture assays. The fitting and genomic calibration steps are described in the [training guide](training/README.md#sparse-indels-in-v46).

### Optional balanced indel reranking

`filter/apply46r.py` takes the same source sensitivity VCF, assay and capture BED. In WES and hybrid it ranks eligible 1–50 bp indels outside capture by their v46 score. Within each chromosome-aligned 1 Mb bin it can exchange a rejected v45 call for an accepted call with a lower score. The frozen budget permits one exchange per 200 eligible records, rounded down. The number of accepted eligible indels per bin is conserved. Genomic recall and F1 depend on which records match truth. Supply complete bins when partitioning inputs for parallel processing. The WGS and lowpass recipes emit the original v45 VCF and index byte for byte.

```sh
python filter/apply46r.py --source sensitivity.vcf.gz --output hybrid.reranked.vcf.gz --assay hybrid --capture design.bed.gz
```

The default budget policy is `filter/model46r.json` with SHA-256 `08942ec8597b539e72fd5e9db4e943797f1ad87ab1c0b0ec2425f35fa79df320`. The receipt for active reranking includes the number of exchanges, the parent VCF fingerprint and the total wall and CPU time for filtering.

## Development benchmark

On HG002 chr22, v46r short-indel F1 in WES was 78.935% on [20,21) Mb and 84.477% on [21,23) Mb. In low-coverage WGS plus WES outside capture and its 100-bp flanks, F1 was 86.954% and 85.597%, respectively. The first interval informed the design of v46r. Its settings were selected on HG005 and frozen before the second HG002 interval was scored. Low-coverage WGS and WGS retained their respective v45 calls. The QUILT2 run emitted SNPs, so its head-to-head comparison concerns SNPs. The [v46 report](benchmark/outputs/v46-compact/REPORT_RU.md) gives matched counts, DeepVariant results and the earlier v46 threshold experiment.

In the HG005 chr20 replay, WES short-indel F1 reached 81.311% with v46r, compared with 81.187% for v45 and 81.430% for the earlier v44 workflow. The [v45 compact benchmark](benchmark/outputs/v45-compact/REPORT_RU.md) documents the previous cycle, with its separate measurements for filtering and local assembly. See the [benchmark commands](benchmark/README.md) for both cycles.

On the diagnostic HG002 interval [20,21) Mb, v45 missed 28 of 186 confident short indels in low-coverage WGS. RTG also classified all 28 as missed before the v45 filter. After left-aligning the sequence alleles, 18 truth records had no matching alternate allele in the sensitivity VCF catalog, seven had the expected alleles with a different or missing diploid genotype, and three multiallelic records had partial or split allele matches. These counts describe the caller output on this interval. The [diagnostic script](benchmark/pilot46/audit_lowpass_fn.py) reproduces the two RTG comparisons and allele-level counts.

## Parent article benchmark

The matched chromosome 18/20 analysis uses HG005, previously exposed during development. Low-coverage WGS SNV F1 is 97.0151%, versus 96.4418% for QUILT2 and 96.6754% for GLIMPSE2. Low-coverage indel F1 is 92.6084%, versus 91.8321% for GLIMPSE2. In WGS, VarDepth is above the tested GATK pipeline and below DeepVariant. The expanded target analysis also remains below DeepVariant. These results do not establish independent-person generalisation, clinical utility, universal superiority, or phase accuracy.

Primary comparisons concern chr18 and chr20. The separate target-only summary uses 22 autosomes for low-coverage WGS/WES/hybrid, and 12 matched completed WGS autosomes. Missing QUILT2 WGS and indel results remain missing. Complete counts, pointwise regional intervals and all measured filter times are in `benchmark/outputs/paper-check-20260929/`.

## Replay the aggregate analysis

Use Python 3.12 and NumPy 2.3.5. From a fresh checkout:

```sh
python -m venv .venv-analysis
. .venv-analysis/bin/activate
python -m pip install -r benchmark/requirements.txt
cd benchmark
python analyze.py
```

The script validates 534 count tensors against 41,118 metadata rows and replays 10,000 paired block bootstrap repetitions, including 1/2/4-Mb sensitivities. It verifies 153 earlier aggregate rows. No cloud access or genomic files are required. The replay regenerates `ANALYSIS.json` and `SOURCE_PARITY.json` (the timestamp changes).

## Run inference

Consult `caller/README.md` and the recorded dependency files. The tested caller environment is Linux x86_64 with CPython 3.12; native and post-processing dependencies are recorded separately. Binary redistribution preserves the tested artifact but is not a portable wheel. A rebuild on another platform needs separate technical verification. Source syntax, model identity and aggregate replay have been checked; a fresh end-to-end installation was not rerun for this publication package.

Required external inputs are indexed aligned BAM/CRAM, matching reference FASTA, a phased reference panel excluding the target and close relatives, and a compatible genetic map. There is no FASTQ alignment stage. Original panel assets are not distributed with this repository.

```sh
/path/to/post-python caller/vardepth45.py \
  --native-python /path/to/native-python \
  --bam sample.bam --reference GRCh38.fa \
  --panel unrelated.chr20.bcf --genetic-map chr20.gmap.gz \
  --sample SAMPLE --chrom chr20 --threads 8 --phase-workers 4 \
  --out result-chr20
```

To follow the benchmark's sensitivity-then-v44 sequence, using a Python environment with NumPy and pysam:

```sh
python filter/select_calls42.py --source result-chr20/calls.vcf.gz \
  --output sensitivity.chr20.vcf.gz --profile sensitivity
python filter/apply44.py --source sensitivity.chr20.vcf.gz \
  --output filtered.chr20.vcf.gz --model filter/model44.json
```

The filter computes local coverage and the v44 model inputs from complete diploid nonreference calls after trimming unused alternative alleles. It writes decisions back to the original allele catalog and preserves unscored reference, incomplete and hard-filtered records. The output includes both passing and filtered calls. V44P is a development-calibrated binary correctness score, not a GP vector or clinical confidence measure. Filtering preserves genotype evidence and phase; the receipt includes invariant hashes. Filter input paths must be new output files.

For the experimental high-depth indel model, use `--model filter/model45_indel.json` with the same raw-allele sensitivity VCF. Its indel evidence uses the original read-support denominator and diploid genotype catalog; retain unused alternative alleles in the input. Eligible indel decisions may change when DP or ADP is at least 10. The published v44 probability remains in FORMAT/V44P. See `training/README.md` for model fitting and `benchmark/README.md` for the paired comparison.

The optional `filter/fast45.py` entry point accepts the same arguments as `filter/apply44.py`. It compares both complete typed record snapshots and reuses the canonical SHA-256 encoding when they match.

For the assayed WES and low-coverage WGS + WES workflows, restrict the experimental high-depth decision to the capture BED. The following command reads the complete sensitivity VCF to compute whole-window depth, applies the indel model inside the original VCF anchor intervals and retains the corrected v44 policy elsewhere:

```sh
python filter/fast45.py --source sensitivity.chr20.vcf.gz --output filtered.chr20.vcf.gz \
  --model filter/model45_indel.json --indel-regions capture.bed.gz
```

For WGS, omit `--indel-regions` to apply the trained high-depth policy throughout. For low-coverage WGS, use `--model filter/model44.json` without capture intervals.

Optional native tree scoring:

```sh
c++ -O3 -std=c++17 -shared -fPIC filter/native44.cpp -o filter/libnative44.so
python filter/native44.py --source sensitivity.chr20.vcf.gz \
  --output native-filtered.chr20.vcf.gz --model filter/model44.json \
  --library filter/libnative44.so
```

In the parent single-core comparison, switching to the optional native scorer decreased complete-filter runtime by 4.0–5.1%. This does not measure total calling speed or speed relative to other callers.

## Model and rights

The v44 model SHA-256 is `cd5d44ebdc52ac2aee97bb08113529267dbbb40a3ecc2d6c413873a083c4602b`. The original model and coverage thresholds are unchanged. The optional development policies for indels are described in the training instructions and evaluated separately from this base model.

Code and weights are publicly inspectable at the author's request. An open-source licence has not yet been selected; no additional reuse licence is granted by this snapshot. Third-party dependencies retain their own licences. The manuscript and study remain research materials, not a clinically validated product.

Contact: Valery Ilinsky, Eligens SIA, valery@eligens.io. Valery Ilinsky is a shareholder of Eligens SIA.

## Experimental v47 genotype reconciliation

The v47 branch adds fragment-level genotype evidence and sequence-preserving decomposition of compound calls. The caller and upstream v46r filters are used as the input pipeline. [The study report](benchmark/outputs/v47-context/REPORT_RU.md) records 15 development cycles and a held-out regional comparison with DeepVariant and QUILT2 across six conditions. The confirmed changes vary by assay and variant class.

`caller/split_context47.py` accepts one indexed, single-sample v46r VCF in the reference coordinates and emits PASS records. It splits a compound call only when its two input haplotype sequences reconstruct exactly. A local phase set records the original relation between split components. The bundled `caller/policy47.json` selects this representation for all six tested assays.

`caller/reconcile47.py` takes the split baseline, BAM, reference, and the candidate VCFs listed by the selected profile in `policy47.json`. For coverage labels use `lowpass`, `wgs2`, `wgs8`, `wgs`, `wes` or `hybrid`. The first two intermediate labels are for WGS near 2× and 8× in this evaluation. In the example, the variables identify precomputed likelihood and candidate VCFs from the matched sample and region. Each requires an index.

```sh
python caller/split_context47.py --source v46r.vcf.gz --reference chr22.fa \
  --chrom chr22 --bounds 26000000 29000000 --out split.vcf.gz
python caller/reconcile47.py prepare --baseline split.vcf.gz --reference chr22.fa \
  --bam sampled.bam --sample HG002 --chrom chr22 --begin 26000000 --end 29000000 \
  --assay lowpass --evidence native=raw.vcf.gz --evidence glimpse=glimpse.vcf.gz \
  --evidence glimpse-flat=glimpse-flat.vcf.gz --evidence pileup=pileup.vcf.gz \
  --evidence pileup2=pileup2.vcf.gz --evidence freebayes=freebayes.vcf.gz --out evidence.npz
python caller/reconcile47.py apply --baseline split.vcf.gz --reference chr22.fa \
  --policy caller/policy47.json --table evidence.npz --out v47.vcf.gz
```

Supply the matching capture BED to `prepare` in WES and hybrid modes. The reconciler produces a PASS callset with an index and an input hash receipt. New genotype decisions carry a model score in `FORMAT/V47P`. They are unphased for later phasing. A C++ compiler is needed for the temporary compound projection build. See the [regional reproducibility guide](benchmark/pilot47/README.md) for the evidence parameters, training scheme, comparator presets and verification.
