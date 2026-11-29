# VarDepth v51

VarDepth combines imputed haplotypes with short-read evidence to call diploid SNPs and short indels. This research release includes the caller, model weights, coverage-dependent filters and scripts used to evaluate exome, low-pass genome, combined exome and low-pass genome, and high-coverage genome data.

## Installation and inference

The Linux instructions specify Python 3.11, the C++ build tools, the exact HTS and GLIMPSE2 packages, and the commands for processing a regional example or preparing other inputs. The worked example uses the paper’s separate Supplementary Demo Data archive. [Installation and worked example](README.txt)

The [calling workflow](work/nmeth-v51-20261129/run_study.py) applies the study policies. The [v51 refinement](work/vardepth-v45/caller/indel51.py) reconciles indel genotypes in the WGS workflow. The matched exome, low-pass and combined workflows retain their previously specified policies.

## Reproducibility

The development revision used for the experiments was `baf9bb3545e71aafc877be4e7f14999556b19c25`. The public tag packages its source and models together with the study drivers. In an independent installation the Linux example reproduced all 1,161 expected nonreference genotypes. [Software checksums](SOFTWARE-SHA256.txt) · [Model checksums](MODEL-SHA256.txt)

The historical directory name `work/vardepth-v45` is retained for compatibility with the evaluated workflow. Software terms are in the installation guide. The QUILT2 comparator scripts retain their upstream licence. [Third-party notices](third-party/README.md)
