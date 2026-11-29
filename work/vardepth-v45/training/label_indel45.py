"""Create representation-aware indel training labels from raw chromosome callsets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['sources', 'base-model', 'reference-sdf', 'truth', 'confident', 'directory']:
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--rtg', default='rtg', help='RTG executable or wrapper')
    parser.add_argument('--evidence-view', choices=('original', 'canonical'), required=True)
    parser.add_argument('--start', type=int, required=True, help='0-based inclusive')
    parser.add_argument('--end', type=int, required=True, help='0-based exclusive')
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    sources = json.loads(args.sources.read_text())
    if not sources or any(item['chrom'] not in ('chr14', 'chr16') for item in sources):
        raise ValueError('This experiment uses chr16 for fitting and chr14 for calibration')
    if len({(item['assay'], item['chrom']) for item in sources}) != len(sources):
        raise ValueError('Duplicate assay and chromosome')
    if any(not item['assay'].isalnum() for item in sources):
        raise ValueError('Expected alphanumeric assay names')
    for chrom in ('chr14', 'chr16'):
        subset = args.directory / f'{chrom}.bed'
        with args.confident.open() as stream, subset.open('w') as bed:
            for row in stream:
                if row.startswith(('#', 'track', 'browser')) or not row.strip():
                    continue
                c, a, b = row.split()[:3]
                if c == chrom:
                    lo, hi = max(args.start, int(a)), min(args.end, int(b))
                    if lo < hi:
                        bed.write(f'{c}\t{lo}\t{hi}\n')
        if not subset.stat().st_size:
            raise ValueError(f'No confident bases on {chrom}')
    model = json.loads(args.base_model.read_text())
    def label(case):
        chrom, assay = case['chrom'], case['assay']
        directory = (args.directory / f'{assay}_{chrom}').resolve()
        # Each bcftools projection uses its own process and temporary files.
        command = [sys.executable, str(Path(__file__).with_name('train_indel45.py')), 'prepare',
                   '--source', case['source'], '--base-model', str(args.base_model),
                   '--chrom', chrom, '--start', str(args.start), '--end', str(args.end),
                   '--directory', str(directory), '--evidence-view', args.evidence_view]
        with (args.directory / f'{assay}_{chrom}.prepare.log').open('w') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        match = directory / 'vcfeval'
        padding = model['context_window_bp']
        region = f'{chrom}:{max(1,args.start-padding+1)}-{args.end+padding}'
        command = [args.rtg, 'vcfeval', '--threads', '1', '--no-roc', '--output-mode', 'split',
                   '--region', region, '-e', str(args.directory / f'{chrom}.bed'), '-b', str(args.truth),
                   '-c', str(directory / 'query.vcf.gz'), '-t', str(args.reference_sdf), '-o', str(match)]
        with (directory / 'vcfeval.log').open('w') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        return {'assay':assay, 'features':str(directory/'features.npz'), 'vcfeval':str(match)}
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        evidence = list(workers.map(label, sources))
    manifest = {split:[record for record,case in zip(evidence,sources) if case['chrom']==chrom]
                for split,chrom in [('train','chr16'),('calibration','chr14')]}
    (args.directory/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
