"""
breakpoint_overlap_analysis.py

Genome-wide tests of breakpoint co-localisation with (a) H3K9ac ChIP-exo peaks
and (b) SGD genomic features, in reference (sacCer3) coordinates.

Tests
1. Bin-based hypergeometric (upper tail, P(X >= k)): genome split into
   --bin bp bins; K = bins containing a breakpoint, n = bins containing a
   feature, k = bins containing both, N = all bins. Reported per chromosome
   (Bonferroni over chromosomes tested) and pooled genome-wide.
2. Permutation test: each breakpoint is moved uniformly at random along its own
   chromosome keeping its length (features fixed); statistic = number of
   breakpoints overlapping a feature (any overlap, after padding features by
   --pad bp). Empirical one-sided p = (1 + #null >= obs) / (1 + n).
   p_depletion = (1 + #null <= obs) / (1 + n) tests the opposite direction.
   Also reports the median distance from breakpoints to the nearest peak vs null.

Usage:
    python breakpoint_overlap_analysis.py breakpoints.bed peaks.bed chrom.sizes \
        [--gff features.gff] [--bin 1000] [--pad 500] [--n 10000] [--seed 1]
"""
import argparse
from collections import defaultdict
from math import exp, lgamma, log

import numpy as np


def read_bed(path):
    d = defaultdict(list)
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith(('#', 'track', 'browser')):
                continue
            f = line.split('\t') if '\t' in line else line.split()
            d[f[0]].append((int(f[1]), int(f[2])))
    return d


def read_sizes(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if len(f) >= 2 and f[1].replace(',', '').isdigit():
                out[f[0]] = int(f[1].replace(',', ''))
    return out


def read_gff(path, types):
    """types: {label: set(gff feature types)} -> {label: {chrom: [(s,e)]}} (0-based half-open)."""
    out = {k: defaultdict(list) for k in types}
    with open(path) as fh:
        for line in fh:
            if line.startswith('##FASTA'):
                break
            if line.startswith('#'):
                continue
            f = line.rstrip('\n').split('\t')
            if len(f) < 9:
                continue
            for label, ts in types.items():
                if f[2] in ts:
                    out[label][f[0]].append((int(f[3]) - 1, int(f[4])))
    return out


def merge(iv, pad=0, L=None):
    out = []
    for s, e in sorted(iv):
        s, e = max(0, s - pad), e + pad
        if L is not None:
            e = min(e, L)
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def overlaps_any(starts, ends, merged):
    """True where [start, end) overlaps any merged interval."""
    if len(merged) == 0:
        return np.zeros(len(starts), dtype=bool)
    i = np.searchsorted(merged[:, 0], ends, side='left')  # intervals starting < end
    j = np.maximum(i - 1, 0)
    return (i > 0) & (merged[j, 1] > starts)


def nearest_distance(pos, points):
    if len(points) == 0:
        return np.full(len(pos), np.inf)
    i = np.searchsorted(points, pos)
    left = np.abs(pos - points[np.clip(i - 1, 0, len(points) - 1)])
    right = np.abs(points[np.clip(i, 0, len(points) - 1)] - pos)
    return np.minimum(left, right)


def log_nCr(n, r):
    if r < 0 or r > n:
        return float('-inf')
    return lgamma(n + 1) - lgamma(r + 1) - lgamma(n - r + 1)


def hyper_upper(N, n, K, k):
    """P(X >= k), X ~ Hypergeom(N, K, n)."""
    if k <= 0:
        return 1.0
    lo, hi = k, min(n, K)
    if lo > hi:
        return 0.0
    den = log_nCr(N, n)
    terms = [log_nCr(K, x) + log_nCr(N - K, n - x) - den for x in range(lo, hi + 1)]
    m = max(terms)
    return min(1.0, exp(m) * sum(exp(t - m) for t in terms))


def bins_of(intervals, binw):
    s = set()
    for a, b in intervals:
        s.update(range(a // binw, (max(b, a + 1) - 1) // binw + 1))
    return s


def analyse(name, bps, feats, sizes, chroms, a, rng, point_features=False):
    print(f'\n### {name}')
    # ---- hypergeometric per chromosome + pooled
    rows, tot = [], [0, 0, 0, 0]
    for c in chroms:
        L = sizes[c]
        N = (L + a.bin - 1) // a.bin
        Kb = bins_of(bps.get(c, []), a.bin)
        nb = bins_of(feats.get(c, []), a.bin)
        if not Kb:
            continue
        K, n, k = len(Kb), len(nb), len(Kb & nb)
        p = hyper_upper(N, n, K, k) if n else float('nan')
        exp_k = K * n / N
        rows.append((c, N, n, K, k, exp_k, p))
        for i, v in enumerate((N, n, K, k)):
            tot[i] += v
    tested = [r for r in rows if r[2] > 0]
    m = len(tested)
    print(f'Hypergeometric, {a.bin} bp bins (upper tail; Bonferroni over {m} chromosomes with features)')
    print('chrom\tN_bins\tn_feature\tK_breakpoint\tk_both\texpected_k\tp\tp_bonf')
    for c, N, n, K, k, ek, p in rows:
        pb = min(1.0, p * m) if n else float('nan')
        print(f'{c}\t{N}\t{n}\t{K}\t{k}\t{ek:.2f}\t{p:.3g}\t{pb:.3g}')
    N, n, K, k = tot
    print(f'POOLED\t{N}\t{n}\t{K}\t{k}\t{K * n / N:.2f}\t{hyper_upper(N, n, K, k):.3g}\tNA')

    # ---- permutation (genome-wide; each breakpoint stays on its chromosome, keeps length)
    obs = 0
    null = np.zeros(a.n)
    obs_d, null_d = [], []
    for c in chroms:
        if c not in bps:
            continue
        L = sizes[c]
        merged = merge(feats.get(c, []), pad=a.pad, L=L)
        bp = np.array(sorted(bps[c]), dtype=np.int64)
        s, e = bp[:, 0], bp[:, 1]
        obs += int(overlaps_any(s, e, merged).sum())
        lengths = np.maximum(e - s, 1)
        S = (rng.random((a.n, len(s))) * (L - lengths)).astype(np.int64)
        E = S + lengths
        null += overlaps_any(S.ravel(), E.ravel(), merged).reshape(a.n, len(s)).sum(axis=1)
        if point_features:
            pts = np.array(sorted((x + y) // 2 for x, y in feats.get(c, [])), dtype=np.int64)
            obs_d.append(nearest_distance((s + e) // 2, pts))
            null_d.append(nearest_distance(((S + E) // 2), pts.reshape(-1)) if len(pts) else np.full(S.shape, np.inf))
    p = (1 + np.sum(null >= obs)) / (1 + a.n)
    p_low = (1 + np.sum(null <= obs)) / (1 + a.n)
    nb = sum(len(bps[c]) for c in chroms if c in bps)
    print(f'Permutation ({a.n} draws, features padded +/-{a.pad} bp, any overlap): '
          f'observed {obs}/{nb} ({100 * obs / nb:.1f}%), expected {null.mean():.2f} '
          f'({100 * null.mean() / nb:.1f}%), fold {obs / null.mean() if null.mean() else float("inf"):.2f}, '
          f'p_enrichment = {p:.3g}, p_depletion = {p_low:.3g}')
    if point_features and obs_d:
        od = np.concatenate(obs_d)
        nd = np.concatenate([x if x.ndim == 2 else x for x in null_d], axis=1)
        od_f = od[np.isfinite(od)]
        med_obs = np.median(od_f)
        med_null = np.median(np.where(np.isfinite(nd), nd, np.nan), axis=1)
        p_d = (1 + np.sum(med_null <= med_obs)) / (1 + a.n)
        print(f'Median distance to nearest peak: observed {med_obs / 1000:.1f} kb, '
              f'null median {np.nanmedian(med_null) / 1000:.1f} kb, one-sided p (closer than chance) = {p_d:.3g}')
    return obs, nb, null.mean(), p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('breakpoints')
    ap.add_argument('peaks')
    ap.add_argument('chrom_sizes')
    ap.add_argument('--gff')
    ap.add_argument('--bin', type=int, default=1000)
    ap.add_argument('--pad', type=int, default=500)
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--exclude', default='chrM', help='comma-separated chromosomes to skip')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    bps = read_bed(a.breakpoints)
    peaks = read_bed(a.peaks)
    sizes = read_sizes(a.chrom_sizes)
    excl = set(a.exclude.split(','))
    chroms = [c for c in sizes if c not in excl]
    print(f'{sum(len(v) for c, v in bps.items() if c in chroms)} breakpoints; '
          f'{sum(len(v) for c, v in peaks.items() if c in chroms)} H3K9ac peaks; '
          f'chromosomes without peaks: {", ".join(c for c in chroms if c not in peaks) or "none"}')
    analyse('H3K9ac peaks', bps, peaks, sizes, chroms, a, rng, point_features=True)

    if a.gff:
        types = {
            'gene': {'gene'},
            'mRNA': {'mRNA'},
            'CDS': {'CDS'},
            'exon': {'CDS', 'noncoding_exon', 'five_prime_UTR_intron'} - {'five_prime_UTR_intron'},
            'tRNA': {'tRNA_gene', 'tRNA'},
            'rRNA': {'rRNA_gene', 'rRNA'},
            'ARS': {'ARS'},
        }
        gff = read_gff(a.gff, types)
        pad0 = a.pad
        a.pad = 0
        for label in types:
            analyse(f'SGD feature: {label}', bps, gff[label], sizes, chroms, a, rng)
        a.pad = pad0


if __name__ == '__main__':
    main()
