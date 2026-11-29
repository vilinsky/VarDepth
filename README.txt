VarDepth v51 • reviewer software and regional example
Valery Ilinsky, Eligens SIA, valery@eligens.io

The example takes read alignments from a matched exome and low-pass whole genome and an independent 929-donor phased panel. It produces diploid germline genotype calls for the one-megabase GRCh38 chr22 interval 29,000,001–30,000,000 (inclusive) in HG00097. The example has no truth genotypes and has no network dependency after installation. The reference and panel retain their genomic coordinates.

Installation

Unzip Supplementary-Software.zip and Supplementary-Demo-Data.zip in the same new directory. Use Linux x86-64 with Python 3.11, a C++17 compiler exposed as c++, pkg-config and HTSlib headers. The timed host used Ubuntu, Python 3.11.18, the distribution FreeBayes 1.3.6, Bioconda GLIMPSE2 2.0.1 (package glimpse-bio), and samtools/bcftools 1.23.1. Two explicit package lists reproduce the HTS utilities and imputation programs used in the successful Linux run.

    micromamba create -y -p ./hts-tools -f demo-linux-hts-current.lock
    micromamba create -y -p ./imputation-tools -f demo-linux-bioconda.lock
    python3.11 -m venv ./python-env
    . ./python-env/bin/activate
    python -m pip install -r python-requirements.txt
    python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
    export PATH="$PWD/hts-tools/bin:$PWD/imputation-tools/bin:$PATH"
    export PKG_CONFIG_PATH="$PWD/hts-tools/lib/pkgconfig:${PKG_CONFIG_PATH:-}"

Install FreeBayes, pkg-config and a C++ compiler through the system package manager if needed. Verify that pkg-config --modversion htslib, freebayes --version and bcftools --version succeed. Allow several minutes for package installation on a four-core Linux workstation with a working package mirror. Source Data includes a separately timed installation into new environments on Ubuntu 22.04.5 x86-64; local package caches and mirror speed affect elapsed time. Allow approximately 5 GB for the environments and intermediate files. A CPU suffices.

Run and verify

    python demo.py run --platform linux
    python demo.py check --platform linux

Results are written to work/nmeth-v51-20261129/study/HG00097-1/v51/hybrid/calls.vcf.gz with its index, and component logs and receipts are retained in the case directory. The demo checks all distributed input checksums. It compares the complete multiset of PASS nonreference genotype calls against the independently timed run, keeping genotype dosage and ignoring phasing and VCF header differences. The Linux comparison should report 1,161 expected genotypes. The check returns a nonzero status and the two discordance counts if the output differs. The main macOS data yielded 1,160 and had one Linux-only genotype after projection and normalization. A macOS user reproducing the archived Intel HTSlib configuration can select --platform macos. The evaluation in the paper additionally normalizes both sides identically and uses haplotype-aware RTG scoring against the separately obtained assembly benchmark.

In the matched Linux experiment this core required 84.11 seconds of elapsed time, 186.30 CPU seconds and 605 MiB maximum resident memory for an individual process with four cores available. Timing includes output generation and the per-sample GLIMPSE2 panel split. Building the population panel from public genotypes and downloading inputs are separate. Running the command again uses completed component receipts. Use a new extraction directory for a fresh run. The full-depth WGS path also needs matched GATK and Strelka assemblies and reference-confidence records as described in the Methods.

Applying the regional workflow to your data

Prepare an indexed BAM aligned to the same GRCh38 FASTA as the panel. For the hybrid assay merge the exome and low-pass genome from one person with samtools merge. Preserve their common sample identifier and mate information. Under work/nmeth-v51-20261129/study/CASE/data, follow the example directory structure. Provide a properly indexed phased panel with allele frequencies, matching reference sequence and index, genetic map, capture.bed, test.bed and INPUTS.json with sample, chromosome, zero-based half-open core and padded input bounds. A core is scored inside the padded input. Derive capture.bed from exome depth with prepare_inputs.py. Then run python work/nmeth-v51-20261129/run_study.py --sets CASE --modes hybrid --jobs 1 in the configured environment with VARDEPTH_BUILD_PANEL_IO=1. The supplied regional drivers cover chromosomes 22 and 20. The underlying callers accept chromosome and interval arguments. For a different chromosome adapt the benchmark inputs, reference dictionary and map explicitly. Check sample identity and call counts before aggregation. The manuscript’s region-level simulation and reference materials are listed in Source Data.

File map

work/vardepth-v45/ contains the frozen source and weights at git commit baf9bb3545e71aafc877be4e7f14999556b19c25. The directory name is historical. caller/indel51.py implements the final refinement. Code, input policies and the caller release lock are verified separately. work/nmeth-v51-20261129/ contains the study drivers and exact v47 and v48 policies. The stage, panel, inference, scoring, summary and discordance programs correspond to the stages in Online Methods. build_replication.py prepares the chromosome 20 benchmark drivers from the same sources. The accompanying Source Data gives study protocols, sample identifiers, input URLs and metrics. The expected/ directory contains sole-sample genotype multisets with chromosome, one-based position, reference, the two called allele strings in lexical order, and multiplicity.

Data and software terms

Source project: https://github.com/vilinsky/VarDepth. The supplied source and weights are available to examine and reproduce the study. No additional general reuse licence is granted by the archived project. Third-party packages retain their original licences. The example uses public IGSR/NYGC sequencing, the HGDP panel and GRCh38. Respect the originating projects’ data use and attribution terms. No genotype interpretation or clinical use was assessed.
