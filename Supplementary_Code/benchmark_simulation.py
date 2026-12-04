"""
benchmark_simulation.py

Simulation benchmark for Genolve+: does weighting operations by the Hi-C /
intergenic constraints recover a known rearrangement history better than
unweighted parsimony?

Design (simulate under the model, then test robustness)
-------------------------------------------------------
For each replicate:
1. Ancestor A: n_blocks synteny blocks on n_chrom linear chromosomes.
2. Descendant B: A after k random rearrangements (inversion, transposition,
   reciprocal translocation, fusion, fission), chosen uniformly. B is only used
   as the endpoint; the history that "nature" followed is drawn in step 3.
3. True history: the Genolve+ state space from A to B is built with the
   constraint model under a "true" prior seed s0 (which fixes the sampled block
   lengths and intergenic orientation/length at every adjacency). Among all
   most-parsimonious histories (minimum number of events), one is drawn with
   probability proportional to exp(-beta * C), where C is its total constraint
   cost. beta sets how strongly evolution follows the constraint model:
   beta = 0 -> it ignores it (null: constraints carry no information);
   beta = inf -> it always takes the cheapest parsimonious history.
4. Reconstruction:
   - Unconstrained: all minimum-cost solutions with every multiplier = 1.
   - Constrained, oracle priors: minimum-cost solutions under seed s0.
   - Constrained, re-sampled priors (the realistic case): R independent seeds;
     reported per seed (mean accuracy) and as a consensus (the solution
     selected most often across the R seeds, ties split evenly).
5. Scores. A "solution" is an operation multiset (orderings collapsed, as in
   the manuscript). For a method returning a set S of tied solutions, the
   expected accuracy of picking one of them at random is 1/|S| if the true
   solution is in S, else 0. The same is computed at the level of event
   composition (counts per operation type).

Outputs: per-replicate TSV and a summary table (mean accuracy with 95% bootstrap
intervals per method, k and beta).

Usage (from the repository root):
    python Supplementary_Code/benchmark_simulation.py --out results_v2/benchmark \
        --n_blocks 12 --n_chrom 3 --k 3 5 7 --reps 50 --resample 20 --workers 12
"""
import argparse
import collections
import math
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.setrecursionlimit(100000)

from networkx import all_shortest_paths, shortest_path_length  # noqa: E402

import Path_network  # noqa: E402
from Biological_Constraints import Constraints  # noqa: E402
from Genome_extremities_and_adjacencies import Extremities_and_adjacencies  # noqa: E402
from Path_node import Node  # noqa: E402

EVENTS = {'trp0': 0, 'trp1': 1, 'trp2': 2}
BETAS = [0.0, 2.0, 4.0, 6.0, 10.0, math.inf]
PATH_CAP = 500_000


# ----------------------------------------------------------------- genomes
def random_ancestor(n_blocks, n_chrom, rng):
    cuts = sorted(rng.sample(range(2, n_blocks - 1), n_chrom - 1)) if n_chrom > 1 else []
    bounds = [0] + cuts + [n_blocks]
    return [list(range(bounds[i] + 1, bounds[i + 1] + 1)) for i in range(n_chrom)]


def _rev(seg):
    return [-x for x in reversed(seg)]


def evolve(genome, k, rng, max_chrom, op_weights=None):
    g = [list(c) for c in genome]
    done = []
    while len(done) < k:
        ops = ['inv', 'trp']
        if len(g) >= 2:
            ops += ['b_trl', 'fus']
        if len(g) < max_chrom and any(len(c) >= 2 for c in g):
            ops.append('fis')
        op = rng.choices(ops, weights=[(op_weights or {}).get(o, 1.0) for o in ops])[0]
        if op == 'inv':
            c = rng.choice([c for c in g])
            i, j = sorted(rng.sample(range(len(c) + 1), 2))
            c[i:j] = _rev(c[i:j])
        elif op == 'trp':
            c = rng.choice([c for c in g if len(c) >= 2] or g)
            if len(c) < 2:
                continue
            i, j = sorted(rng.sample(range(len(c) + 1), 2))
            if j - i == len(c) and len(g) == 1:
                continue
            seg = c[i:j]
            del c[i:j]
            if not c:
                g.remove(c)
            dest = rng.choice(g)
            p = rng.randrange(len(dest) + 1)
            dest[p:p] = seg if rng.random() < 0.5 else _rev(seg)
        elif op == 'b_trl':
            a, b = rng.sample(range(len(g)), 2)
            if len(g[a]) < 2 or len(g[b]) < 2:
                continue
            i, j = rng.randrange(1, len(g[a])), rng.randrange(1, len(g[b]))
            g[a], g[b] = g[a][:i] + g[b][j:], g[b][:j] + g[a][i:]
        elif op == 'fus':
            a, b = rng.sample(range(len(g)), 2)
            ca, cb = g[a], g[b]
            new = ca + (cb if rng.random() < 0.5 else _rev(cb))
            g = [c for idx, c in enumerate(g) if idx not in (a, b)] + [new]
        elif op == 'fis':
            c = rng.choice([c for c in g if len(c) >= 2])
            i = rng.randrange(1, len(c))
            g.remove(c)
            g += [c[:i], c[i:]]
        done.append(op)
    return g, done


def canonical(genome):
    out = []
    for c in genome:
        a, b = tuple(c), tuple(_rev(c))
        out.append(min(a, b))
    return sorted(out)


# ----------------------------------------------------------------- Genolve+ core
def build(A, B, seed, constrained):
    ext = Extremities_and_adjacencies()
    adjA, adjB = ext.ordered_and_sorted_adjacencies(A), ext.ordered_and_sorted_adjacencies(B)
    start, target = Node(adjA), Node(adjB)
    table = {hash(str(start.state)): start, hash(str(target.state)): target}
    weights = [1.0] * 9
    random.seed(seed)
    cons = Constraints(B, A, seed=seed, constraints_enabled=constrained)
    Path_network.build_hash_table(start, table, adjB, weights, B, A, cons)
    net = Path_network.build_network(table)
    for u, v, d in net.edges(data=True):
        op, typ = u.children_operations[d['op_index']]
        d['events'] = EVENTS.get(typ, 1)
        d['key'] = repr((typ, op))
        d['type'] = typ
    return net, start, target


def solution_of(net, path):
    keys, types = [], collections.Counter()
    for u, v in zip(path, path[1:]):
        d = net[u][v]
        keys.append(d['key'])
        if d['type'] != 'trp0':
            types[d['type']] += 1
    return tuple(sorted(keys)), tuple(sorted(types.items()))


def min_cost_solutions(net, s, t):
    sols, n = {}, 0
    for path in all_shortest_paths(net, s, t, weight='weight'):
        key, comp = solution_of(net, path)
        sols[key] = comp
        n += 1
        if n >= PATH_CAP:
            return sols, True
    return sols, False


def sample_parsimonious(net, s, t, betas, rng):
    """Sample one most-parsimonious path per beta, P(path) ~ exp(-beta * cost)."""
    d_from = shortest_path_length(net, s, weight='events')
    rev = net.reverse(copy=False)
    d_to = shortest_path_length(rev, t, weight='events')
    m = d_from[t]
    on = {n for n in net if n in d_from and n in d_to and d_from[n] + d_to[n] == m}
    succ = {n: [v for v in net.successors(n) if v in on and d_from[n] + net[n][v]['events'] + d_to[v] == m]
            for n in on}
    # topological order by (d_from, then DFS) -- zero-event edges (trp0) need a real topo sort
    import networkx as nx
    sub = nx.DiGraph()
    for n in on:
        for v in succ[n]:
            sub.add_edge(n, v)
    order = list(nx.topological_sort(sub))
    out = {}
    for beta in betas:
        if math.isinf(beta):  # cheapest parsimonious, ties uniform
            best = {t: 0.0}
            for n in reversed(order):
                if n is t:
                    continue
                best[n] = min(net[n][v]['weight_float'] + best[v] for v in succ[n])
            cur, path = s, [s]
            while cur is not t:
                opts = [v for v in succ[cur] if abs(net[cur][v]['weight_float'] + best[v] - best[cur]) < 1e-9]
                cur = rng.choice(opts)
                path.append(cur)
        else:  # log-partition DP
            logZ = {t: 0.0}
            for n in reversed(order):
                if n is t:
                    continue
                vals = [-beta * net[n][v]['weight_float'] + logZ[v] for v in succ[n]]
                mx = max(vals)
                logZ[n] = mx + math.log(sum(math.exp(x - mx) for x in vals))
            cur, path = s, [s]
            while cur is not t:
                vs = succ[cur]
                lw = np.array([-beta * net[cur][v]['weight_float'] + logZ[v] for v in vs])
                p = np.exp(lw - lw.max())
                cur = vs[rng.choices(range(len(vs)), weights=p)[0]]
                path.append(cur)
        cost = sum(net[u][v]['weight_float'] for u, v in zip(path, path[1:]))
        out[beta] = solution_of(net, path) + (cost,)
    # cheapest parsimonious cost (for the cost-gap diagnostic)
    best = {t: 0.0}
    for n in reversed(order):
        if n is not t:
            best[n] = min(net[n][v]['weight_float'] + best[v] for v in succ[n])
    return out, m, best[s]


def score(sols, truth_key, truth_comp):
    """Expected accuracy of a uniform pick among tied solutions (scenario, composition)."""
    n = len(sols)
    if n == 0:
        return 0.0, 0.0
    sc = (1.0 / n) if truth_key in sols else 0.0
    comp = sum(1 for c in sols.values() if c == truth_comp) / n
    return sc, comp


def consensus(per_seed_sols):
    votes, cvotes = collections.Counter(), collections.Counter()
    comp_of = {}
    for sols in per_seed_sols:
        for k, c in sols.items():
            votes[k] += 1 / len(sols)
            comp_of[k] = c
    if not votes:
        return {}, {}
    top = max(votes.values())
    tops = {k: comp_of[k] for k, v in votes.items() if abs(v - top) < 1e-12}
    for sols in per_seed_sols:
        for c in sols.values():
            cvotes[c] += 1 / len(sols)
    return tops, cvotes


# ----------------------------------------------------------------- one replicate
def replicate(job):
    k, rep, a = job
    rng = random.Random(10_000 * k + rep)
    A = random_ancestor(a.n_blocks, a.n_chrom, rng)
    for _ in range(100):
        B, ops = evolve(A, k, rng, a.n_chrom + 2, a.op_weights)
        if canonical(B) != canonical(A):
            break
    t0 = time.time()
    s0 = 1_000_000 + 1000 * k + rep
    net_true, s, t = build(A, B, s0, True)
    truths, m, min_cost = sample_parsimonious(net_true, s, t, BETAS, rng)
    oracle, cap_o = min_cost_solutions(net_true, s, t)
    net_u, su, tu = build(A, B, s0, False)
    uncon, cap_u = min_cost_solutions(net_u, su, tu)
    resampled = []
    cap_r = False
    for r in range(a.resample):
        net_r, sr, tr = build(A, B, 2_000_000 + 100_000 * k + 1000 * rep + r, True)
        sols, cap = min_cost_solutions(net_r, sr, tr)
        resampled.append(sols)
        cap_r |= cap
    cons_top, cons_comp_votes = consensus(resampled)
    rows = []
    for beta, (tkey, tcomp, tcost) in truths.items():
        row = {'k': k, 'rep': rep, 'beta': beta, 'min_events': m, 'n_uncon': len(uncon), 'n_oracle': len(oracle),
               'n_resampled_mean': float(np.mean([len(x) for x in resampled])),
               'capped': int(cap_o or cap_u or cap_r), 'truth_cost_gap': round(tcost - min_cost, 6), 'runtime_s': round(time.time() - t0, 1)}
        row['uncon'], row['uncon_comp'] = score(uncon, tkey, tcomp)
        row['oracle'], row['oracle_comp'] = score(oracle, tkey, tcomp)
        sc = [score(x, tkey, tcomp) for x in resampled]
        row['resampled'] = float(np.mean([x[0] for x in sc]))
        row['resampled_comp'] = float(np.mean([x[1] for x in sc]))
        row['consensus'] = (1.0 / len(cons_top)) if tkey in cons_top else 0.0
        if cons_comp_votes:
            topc = max(cons_comp_votes.values())
            tc = [c for c, v in cons_comp_votes.items() if abs(v - topc) < 1e-12]
            row['consensus_comp'] = (1.0 / len(tc)) if tcomp in tc else 0.0
        else:
            row['consensus_comp'] = 0.0
        row['truth_in_uncon'] = int(tkey in uncon)
        rows.append(row)
    return rows


METHODS = ['uncon', 'oracle', 'resampled', 'consensus']
LABEL = {'uncon': 'Unconstrained parsimony', 'oracle': 'Constrained, true priors',
         'resampled': 'Constrained, re-sampled priors (single run)',
         'consensus': 'Constrained, re-sampled priors (consensus)'}


def boot_ci(x, rng, n=2000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (math.nan, math.nan)
    b = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='output prefix')
    ap.add_argument('--n_blocks', type=int, default=12)
    ap.add_argument('--n_chrom', type=int, default=3)
    ap.add_argument('--k', type=int, nargs='+', default=[3, 5, 7])
    ap.add_argument('--reps', type=int, default=50)
    ap.add_argument('--resample', type=int, default=20)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--op_weights', default='',
                    help="relative frequency of simulated event types, e.g. 'trp=4' (default: all equal; "
                         "types: inv, trp, b_trl, fus, fis)")
    a = ap.parse_args()
    a.op_weights = {kv.split('=')[0]: float(kv.split('=')[1]) for kv in a.op_weights.split(',') if kv}

    jobs = [(k, r, a) for k in a.k for r in range(a.reps)]
    rows = []
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(replicate, jobs), 1):
            rows += res
            print(f'\r{i}/{len(jobs)} replicates', end='', file=sys.stderr, flush=True)
    print(file=sys.stderr)
    rows.sort(key=lambda r: (r['k'], r['rep'], r['beta']))
    cols = list(rows[0].keys())
    with open(a.out + '.replicates.tsv', 'w') as fh:
        fh.write('\t'.join(cols) + '\n')
        for r in rows:
            fh.write('\t'.join(str(r[c]) for c in cols) + '\n')

    rng = np.random.default_rng(1)
    lines = [f'Genolve+ simulation benchmark: {a.n_blocks} blocks, {a.n_chrom} chromosomes, '
             f'event-type weights {a.op_weights or "equal"}, '
             f'{a.reps} replicates per k, {a.resample} re-sampled prior seeds',
             'Accuracy = expected probability of returning the true solution (operation multiset), '
             'picking uniformly among tied solutions; mean [95% bootstrap CI].', '']
    for level, suf in (('Scenario', ''), ('Event composition', '_comp')):
        lines.append(f'== {level} ==')
        lines.append('k\tbeta\t' + '\t'.join(LABEL[m] for m in METHODS) + '\tmedian n_uncon\tmedian n_oracle')
        for k in a.k:
            for beta in BETAS:
                sub = [r for r in rows if r['k'] == k and r['beta'] == beta]
                cells = []
                for mth in METHODS:
                    v = [r[mth + suf] for r in sub]
                    lo, hi = boot_ci(v, rng)
                    cells.append(f'{np.mean(v):.3f} [{lo:.3f}, {hi:.3f}]')
                lines.append(f'{k}\t{beta}\t' + '\t'.join(cells) +
                             f"\t{np.median([r['n_uncon'] for r in sub]):.0f}\t{np.median([r['n_oracle'] for r in sub]):.0f}")
        lines.append('')
    lines.append('Cost of the true history above the cheapest parsimonious history (median; fraction with gap 0):')
    for beta in BETAS:
        g = [r['truth_cost_gap'] for r in rows if r['beta'] == beta]
        lines.append(f'  beta={beta}: {np.median(g):.3f}; {np.mean([x < 1e-9 for x in g]):.2f}')
    capped = sum(r['capped'] for r in rows if r['beta'] == 0.0)
    lines.append(f'Replicates with path enumeration capped at {PATH_CAP:,}: {capped}')
    lines.append(f"Median runtime per replicate: {np.median([r['runtime_s'] for r in rows]):.1f} s")
    open(a.out + '.summary.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
