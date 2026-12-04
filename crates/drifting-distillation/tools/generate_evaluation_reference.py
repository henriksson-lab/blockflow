#!/usr/bin/env python3
"""Evaluate unmodified pinned MIT coverage/kNN helpers on deterministic feature banks."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess

PIN = '9615f037562c2ea57cf163381d7103bd01a778a2'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'tests/fixtures/evaluation.json')
    args = parser.parse_args()
    actual = subprocess.check_output(['git', '-C', str(args.upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != PIN:
        raise SystemExit(f'Expected {PIN}, got {actual}')
    import torch
    torch.set_num_threads(1)
    def load(name):
        spec = importlib.util.spec_from_file_location(name, args.upstream / f'src/evaluation/{name}.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    cov, knn = load('coverage'), load('knn')
    def features(rows):
        return torch.tensor(rows, dtype=torch.float32).reshape(-1, 2)
    def finite(value):
        return value if math.isfinite(value) else None
    coverage = []
    def add(name, real, synth, k):
        coverage.append(dict(name=name, real=real, synth=synth, k=k, expected=finite(cov.coverage(features(real), features(synth), k))))
    add('strict_boundary', [[1, 0], [0, 1], [-1, 0]], [[0, 1]], 1)
    add('duplicates_zero_radius', [[1, 0], [1, 0], [0, 1]], [[1, 0]], 1)
    add('zero_and_nonunit_vectors', [[0, 0], [2, 0], [1, 1], [-3, 2]], [[0, 0], [4, 3]], 2)
    add('empty_synthetic', [[1, 0], [0, 1]], [], 1)
    add('empty_real', [], [[1, 0]], 1)
    add('too_few_real', [[1, 0], [0, 1]], [[1, 0]], 2)
    add('cdist_matrix_multiply_branch', [[math.sin(i * .73), math.cos(i * .37)] for i in range(31)], [[1, 2], [-2, 1], [0, 0]], 4)
    support = [[1, 0], [1, 0], [0, 1], [-1, 0], [0, -2], [1, 1]]
    slabels = [2, 1, 1, 0, 2, 0]
    queries = [[1, 0], [0, 1], [-1, 0], [0, -1], [0, 0], [2, 2], [1, -.2]]
    qlabels = [1, 1, 0, 2, 0, 0, 2]
    cases = []
    for k in (1, 2, 3, 20):
        for chunk in (1, 3, 100):
            cases.append(dict(name=f'cosine_duplicates_k{k}_chunk{chunk}', query=queries, support=support, query_labels=qlabels, support_labels=slabels, k=k, chunk_size=chunk, expected=knn.knn_accuracy(features(queries), torch.tensor(qlabels), features(support), torch.tensor(slabels), k, chunk)))
    per = dict(feats=[[1, 0], [0, 1], [-1, 0], [0, -1]], labels=[7, 2, 7, 9], qfeats=[[1, 1], [-1, 1], [1, -1], [0, 1], [0, -1], [3, 2]], qlabels=[7, 7, 7, 2, 2, 88], k=1)
    per['expected'] = {str(k): finite(v) for k, v in cov.per_class_coverage(features(per['feats']), torch.tensor(per['labels']), features(per['qfeats']), torch.tensor(per['qlabels']), per['k']).items()}
    reference = dict(upstream_commit=PIN, torch=torch.__version__, coverage=coverage, knn=cases, per_class=per)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reference, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
