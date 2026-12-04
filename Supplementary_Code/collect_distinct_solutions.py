"""
collect_distinct_solutions.py

Reruns Genolve+ (Genolve_.py) for seeds 0..N-1 with constraints, and once
without constraints, and saves every DISTINCT solution (operation multiset)
with one representative ordering and its intermediate genomes to JSON. Used to
draw Figures S1 (constrained) and S2 (unconstrained).

Usage (from the repository root):
    python Supplementary_Code/collect_distinct_solutions.py -s FJSA.txt -t MTZ.txt \
        -r weight_ratios.txt -f frag.txt -n 300 -workers 8 -out results_v2/distinct_solutions.json
"""
import argparse
import json
import os
import sys
import tempfile
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import Genolve_ as G  # noqa: E402


def _job(args):
    genomeA, genomeB, ratios, frags, seed, constrained, tmpdir = args
    out = os.path.join(tmpdir, f"{'c' if constrained else 'u'}{seed}.txt")
    r = G._run_core(genomeA, genomeB, ratios, frags, out, seed, max_solutions_to_print=0,
                    constraints_enabled=constrained)
    return {'seed': seed, 'constrained': constrained, 'num_solutions': r['num_solutions'],
            'min_events': r['min_events'], 'distinct': r['distinct_solutions']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-s', required=True)
    ap.add_argument('-t', required=True)
    ap.add_argument('-r', required=True)
    ap.add_argument('-f', required=True)
    ap.add_argument('-n', type=int, default=300)
    ap.add_argument('-workers', type=int, default=4)
    ap.add_argument('-out', required=True)
    a = ap.parse_args()
    A, B, R, F = G.read_csv(a.s), G.read_csv(a.t), G.read_csv(a.r), G.flatten_csv(a.f)
    with tempfile.TemporaryDirectory() as td:
        jobs = [(A, B, R, F, 0, False, td)] + [(A, B, R, F, k, True, td) for k in range(a.n)]
        with Pool(a.workers) as pool:
            res = list(pool.imap(_job, jobs))
    with open(a.out, 'w') as fh:
        json.dump({'source': A, 'target': B, 'unconstrained': res[0], 'constrained': res[1:]}, fh)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
