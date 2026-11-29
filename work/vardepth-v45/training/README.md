# Historical filter training recipes

These original scripts document feature extraction, v43 tree fitting and v44 calibration/threshold selection. They retain the original research filesystem paths and are for inspection, not a portable automatic training command. They require source callsets, benchmark labels and intermediate feature matrices, which are not redistributed here. Put filter/ on PYTHONPATH when adapting the scripts. No scripts in this directory are run by aggregate replay. Historical chromosome splits do not establish independent-person validation: HG005 and evaluated outcomes were development-exposed.

## High-depth indel experiment

Use the untrimmed, single-sample, indexed chromosome VCFs from the caller for original-allele modelling. LowQual candidates must be present. The v44 feature vector always uses the canonical nonreference genotype. Version 2 evaluates the auxiliary read counts and genotype posterior against the entire original allele list. Version 1 supports an explicitly separate experiment on already-trimmed callsets. Its AD and GP denominators are conditional on retained alleles. Both versions change only acceptance of eligible 1–50 bp indels at effective depth of at least 10.

For the registered HG005 pilot, prepare `sources.json` as a list of objects with the keys `assay`, `chrom` and `source`. Supply a chr16 and a chr14 entry per available assay. Example entry:

```json
{"assay": "wgs", "chrom": "chr16", "source": "/data/wgs/chr16/calls.vcf.gz"}
```

Run these commands from the repository root with NumPy, pysam, scikit-learn and RTG Tools 3.13 installed. The exercise uses chr16 for training and chr14 for choosing a single threshold. Enter the GIAB high-confidence BED, HG005 truth VCF and the reference SDF corresponding to the same assembly.

```sh
python training/label_indel45.py --sources sources.json --base-model filter/model44.json \
  --truth truth.vcf.gz --confident confident.bed --reference-sdf reference.sdf \
  --rtg rtg --directory development --evidence-view original \
  --start 22000000 --end 32000000 --jobs 2
python training/train_indel45.py fit --manifest development/manifest.json \
  --base-model filter/model44.json --output model45.learned.json
python filter/apply44.py --source evaluation/calls.vcf.gz --output evaluation/filtered.vcf.gz \
  --model model45.learned.json
```

Tagged candidate IDs link the input genotype to diploid RTG query TP/FP decisions, allowing the truth allele to have a different representation. Unassessed calls and hard-filtered genotypes are excluded. Classifier inputs contain neither coordinates nor assay names. Calibration maximizes F1 among labelled emitted candidates and requires a nondecreasing score in each sufficiently populated assay. Whole-region F1 must be measured separately with fresh haplotype comparison because filtering interacting variants can change their matches.

To prepare the optional conservative policy with no fitting, use `python training/indel_candidate.py --base-model filter/model44.json --evidence-view original --output model45.consensus.json`. The missing-witness and cross-view regression tests run with `python -m unittest discover -s training/tests`.

## Sparse indels in v46

The bundled sparse policy was fitted on HG005 with Python 3.9.6, NumPy 2.0.2, pysam 0.23.3, scikit-learn 1.6.1 and threadpoolctl 3.6.0. The WES genomic calibration used RTG Tools 3.13. The classifiers use canonical diploid calls, allelic-support and posterior features, and sequence features from each called indel. Coverage context uses the 50-kb bin containing the original anchor. Assay and capture membership select a classifier. Coordinates, sample identity and GIAB labels are excluded from the model inputs.

1. Supply six indexed HG005 v42 sensitivity callsets, one each for `lowpass`, `wes` and `hybrid` on chr16 and chr14. The fitting callsets had already been projected to complete nonreference genotypes with unused ALTs removed. Supply the assay BED, HG005 reference truth VCF and index, GIAB confident BED, and the matching GRCh38 RTG reference SDF.
2. Prepare the tagged sensitivity query and RTG split TP/FP files with `training/label_indel45.py --evidence-view canonical`, once per window, using separate output directories. Use `[45,75)` then `[22,32)` Mb. Use chr16 to fit and chr14 to choose thresholds. Each labelled example must have a matching source ID, position, alleles and genotype in the tagged query. Training reads all depths from the tagged VCF.
3. Create `data.json` with arrays `train` and `calibration`, each with six entries. Each entry supplies `assay`, `chrom`, `start`, `end`, `source` (the chromosome-wide v42 VCF), `query` (the matching `query.vcf.gz`) and `vcfeval` (the directory with `tp.vcf.gz` and `fp.vcf.gz`). Enter the two windows in the order above within each assay. For example, one training entry is `{"assay":"wes","chrom":"chr16","start":45000000,"end":75000000,"source":"wes.chr16.sensitivity.vcf.gz","query":"labels-45-75/wes_chr16/query.vcf.gz","vcfeval":"labels-45-75/wes_chr16/vcfeval"}`.
4. Run the fit and the WES-only threshold calibration from the repository root, providing new paths for the JSON outputs.

```sh
python training/train_sparse46.py --manifest data.json --capture capture.bed \
  --base filter/model44.json --high-model filter/model45_indel.json \
  --output initial.json --report fit.json
python training/calibrate_wes46.py --initial initial.json --source wes.chr14.sensitivity.vcf.gz \
  --truth giab.vcf.gz --confident giab.bed --capture capture.bed --sdf reference.sdf \
  --rtg-jar RTG.jar --output final.json --report wes-thresholds.json
```

`train_sparse46.py` fits a separate histogram gradient boosting classifier per assay. For WES and hybrid it uses calls with the original anchor outside the capture BED. It chooses the first cutoff using F1 on emitted, labelled candidates. `calibrate_wes46.py` then holds all trees fixed, applies the WES filter to the actual VCF at 12 cutoffs from 0.15 to 0.70, and compares PASS calls against GIAB. This includes truth events that the caller missed. The final cutoff maximizes pooled short-indel F1 among settings that match or exceed v45 in each calibration window and improve on v45 overall. The frozen thresholds are 0.45 for lowpass, 0.425 for hybrid and 0.40 for WES. WGS uses its v45 parent directly. `filter/apply46.py` reads only inference inputs.

With the exact archived labelled inputs, the initial model SHA-256 is `7f1b7c4d1826ed96efa81ffae76d18358763eaaaab9ba23721ec341f281f066e`. The final model is `21075e5b01f2b1d6bec3e2962ecf7a50dcd76eb7b19cd34d4ada40c5c267f2fc`. The model records fingerprints of the input callsets, tagged queries, TP/FP files, truth, masks, RTG jar and parent models. Recreating labels with a different tag convention or recompressing a VCF changes its byte fingerprint and the enclosing JSON. Compare the fitted trees and thresholds separately when recreating those intermediate files. The runtime policy and output field semantics are documented in the [inference guide](../README.md#filter-calls-with-v46).

## Choosing the balanced indel exchange budget

`training/train_recall46.py` keeps the v46 classifiers fixed. Supply a JSON object keyed by assay (`lowpass`, `wes`, `hybrid`) and then by chromosome (`chr14`, `chr16`), with the paths to the corresponding indexed HG005 sensitivity VCFs. Use the same assembly, capture BED, confident BED, truth VCF, RTG 3.13 jar and reference SDF as in the v46 calibration.

```sh
python training/train_recall46.py --sources sources.json --capture capture.bed \
  --truth giab.vcf.gz --confident giab.bed --sdf reference.sdf --rtg-jar RTG.jar \
  --policy recall-policy.json --report recall-calibration.json
python training/train_recall46.py --sources sources.json --capture capture.bed \
  --truth giab.vcf.gz --confident giab.bed --sdf reference.sdf --rtg-jar RTG.jar \
  --test-policy recall-policy.json --report recall-held-regions.json
```

The first command tests 0.5%, 1%, 2% and 5% exchange caps on HG005 chr14 [22,32) and [45,75) Mb. The endpoints are short-indel F1 and recall in all confident regions for WES and lowpass, and in confident regions more than 100 bp from capture for hybrid. Each endpoint must match or exceed v45 in each window, and pooled F1 must improve. Among qualifying caps the procedure ranks pooled F1, then pooled recall, then smaller cap. If none qualify, it retains v45. The bundled caps are 0.5% for WES and hybrid and zero for lowpass. The second command assesses the frozen policy on HG005 chr14 [32.5,44.5) and chr16 [77.5,87.5) Mb. HG005 is a development sample throughout.
