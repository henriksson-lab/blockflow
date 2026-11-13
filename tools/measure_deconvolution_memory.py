#!/usr/bin/env python3
"""Measure release deconvolution RSS scaling and split/storage overhead.

Uses the benchmark driver's streamed synthetic observations and real four-array
Zarr scratch storage. No whole source image is allocated in disk cases. Run
separately from compiler jobs or other CPU/disk benchmarks.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


def command(args, env):
    result = subprocess.run(args, text=True, capture_output=True, env=env)
    if result.returncode:
        raise RuntimeError(f'{args!r}\n{result.stdout}\n{result.stderr}')
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--keep-scratch', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    out = args.out.resolve()
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, RAYON_NUM_THREADS='1')
    command(['cargo','build','--release','-p','blockflow-deconvolution-ome-zarr','--bin','deconvolution_bench'],env)
    binary = repo/'target/release/deconvolution_bench'
    records = []
    cases = [
        ('disk-small', (28,58,88), 2, 'disk', 2),
        ('disk-medium', (60,122,184), 2, 'disk', 2),
        ('disk-large', (124,250,376), 2, 'disk', 2),
        ('disk-more-iterations', (60,122,184), 8, 'disk', 2),
        ('resident-whole', (32,64,96), 4, 'whole', 1),
        ('resident-split', (32,64,96), 4, 'split', 1),
        ('disk-split', (32,64,96), 4, 'disk', 1),
        ('resident-whole-medium', (64,128,192), 4, 'whole', 1),
        ('resident-tuned-medium', (64,128,192), 4, 'split', 1),
        ('disk-tuned-medium', (64,128,192), 4, 'disk', 1),
    ]
    for name, shape, iterations, mode, workers in cases:
        rss = out/f'{name}.rss'
        work = out/name
        memory_mb = 16 if mode == 'disk' else 256
        invocation = [str(binary),'--shape',','.join(map(str,shape)),'--psf-shape','5,7,9',
            '--iterations',str(iterations),'--method','shb','--workers',str(workers),'--memory-mb',str(memory_mb)]
        if mode != 'whole':
            invocation += ['--block', '32,64,96' if 'tuned' in name else '16,32,48']
        if mode == 'disk':
            invocation += ['--disk',str(work)]
        response = command(['/usr/bin/time','-f','%M','-o',str(rss),*invocation],env)
        record = json.loads(response.strip().splitlines()[-1])
        record.update(case=name,workers_requested=workers,memory_budget_bytes=memory_mb*(1<<20),peak_rss_kib=int(rss.read_text().strip()))
        if mode == 'disk':
            record['scratch_arrays'] = sorted(p.name for p in work.iterdir())
            record['scratch_stored_bytes'] = sum(p.stat().st_size for p in work.rglob('*') if p.is_file())
            if len(record['scratch_arrays']) != 4:
                raise RuntimeError('Unexpected scratch image count')
            if not args.keep_scratch:
                shutil.rmtree(work)
        records.append(record)
        (out/f'{name}.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True)
    disk = records[:4]
    footprint = {r['report']['memory']['admitted_bytes'] for r in disk}
    summary = {
        'scope':'Streamed synthetic source, real uncompressed Zarr state, release binary, no compiler active during measurements.',
        'block_zyx':[16,32,48], 'psf_zyx':[5,7,9],
        'disk_memory_budget_bytes':16*(1<<20),
        'largest_observation_bytes':124*250*376*4,
        'latent_volume_ratio_large_over_small':64,
        'observed_volume_ratio_large_over_small':(124*250*376)/(28*58*88),
        'peak_rss_ratio_large_over_small':disk[2]['peak_rss_kib']/disk[0]['peak_rss_kib'],
        'peak_rss_ratio_8_over_2_iterations':disk[3]['peak_rss_kib']/disk[1]['peak_rss_kib'],
        'admitted_bytes_constant_with_volume_and_iterations':len(footprint)==1,
        'resident_split_over_whole_time_ratio':records[5]['seconds']/records[4]['seconds'],
        'disk_over_resident_split_time_ratio':records[6]['seconds']/records[5]['seconds'],
        'tuned_resident_split_over_whole_time_ratio':records[8]['seconds']/records[7]['seconds'],
        'tuned_disk_over_resident_split_time_ratio':records[9]['seconds']/records[8]['seconds'],
        'records':records,
    }
    (out/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='records'},indent=2))
    if len(footprint)!=1:
        raise SystemExit('Admission changed with volume/iteration count; inspect results')


if __name__=='__main__':
    main()
