"""
permutation_overlap_test.py

Chromosome-aware permutation test for overlap between breakpoint intervals and
feature intervals (e.g. H3K9ac peaks), as a more rigorous alternative to the
per-bin hypergeometric test.

Null model: each breakpoint interval is placed uniformly at random on its OWN
chromosome, keeping its length, within the allowed (mappable) regions. Peaks
stay fixed. This preserves the number of breakpoints per chromosome and their
interval lengths, so it controls for interval length and chromosome size. An
optional mask BED restricts placement to mappable/aligned regions, and an
optional --stratify BED (e.g. gene bodies or promoters) restricts each
breakpoint to the same stratum (inside vs outside) as observed, controlling
for gene/promoter density.

Overlap uses the manuscript's criterion: a breakpoint overlaps if >= --min_frac
(default 0.5) of its length is covered by peaks.

Inputs are BED files (chrom, start, end; 0-based, half-open) and a chrom-sizes
file (chrom<TAB>length). Chromosome names must match across files.

Usage:
    python permutation_overlap_test.py breakpoints.bed h3k9ac_peaks.bed chrom.sizes \
        [--mask mappable.bed] [--stratify genes.bed] [--n 10000] [--seed 1] [--min_frac 0.5]

Output: per-chromosome and genome-wide observed overlap, mean expected
overlap under the null, fold enrichment, empirical one-sided p-value
((1 + #null >= observed) / (1 + n)), and Bonferroni-adjusted p-values.
"""
import argparse
from collections import defaultdict

import numpy as np


def read_bed(path):
    d = defaultdict(list)
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith(('#', 'track', 'browser')):
                continue
            f = line.split()
            d[f[0]].append((int(f[1]), int(f[2])))
    return {c: sorted(v) for c, v in d.items()}


def read_sizes(path):
    sizes = {}
    with open(path) as fh:
        for line in fh:
            if line.strip():
                c, L = line.split()[:2]
                sizes[c] = int(L)
    return sizes


def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def coverage_fraction(starts, ends, peaks):
    """Fraction of each [start, end) covered by merged peak intervals (vectorised via prefix sums)."""
    if len(peaks) == 0:
        return np.zeros(len(starts))
    ps, pe = peaks[:, 0], peaks[:, 1]
    cum = np.concatenate([[0], np.cumsum(pe - ps)])

    def covered_upto(x):
        i = np.searchsorted(ps, x, side='right')  # peaks starting <= x
        full = cum[np.maximum(i - 1, 0)]
        last = np.where(i > 0, np.clip(x - ps[np.maximum(i - 1, 0)], 0, pe[np.maximum(i - 1, 0)] - ps[np.maximum(i - 1, 0)]), 0)
        return np.where(i > 0, full + last, 0)

    lengths = np.maximum(ends - starts, 1)
    return (covered_upto(ends) - covered_upto(starts)) / lengths


def allowed_starts(length, chrom_len, regions):
    """Intervals of valid start positions so [s, s+length) lies inside one allowed region."""
    out = []
    for s, e in regions:
        e = min(e, chrom_len)
        if e - s >= length:
            out.append((s, e - length + 1))
    return out


def sample_positions(rng, length, regions, size):
    if not regions:
        return None
    widths = np.array([e - s for s, e in regions], dtype=float)
    idx = rng.choice(len(regions), size=size, p=widths / widths.sum())
    lo = np.array([regions[i][0] for i in idx])
    w = np.array([regions[i][1] - regions[i][0] for i in idx])
    return lo + (rng.random(size) * w).astype(np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('breakpoints')
    ap.add_argument('peaks')
    ap.add_argument('chrom_sizes')
    ap.add_argument('--mask', help='BED of regions where breakpoints may be placed (e.g. mappable/aligned)')
    ap.add_argument('--stratify', help='BED of a covariate (e.g. genes); placement keeps inside/outside status')
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--min_frac', type=float, default=0.5)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    bps, peaks_raw, sizes = read_bed(a.breakpoints), read_bed(a.peaks), read_sizes(a.chrom_sizes)
    mask = read_bed(a.mask) if a.mask else None
    strat = read_bed(a.stratify) if a.stratify else None

    rows = []
    g_obs, g_null = 0, np.zeros(a.n)
    for chrom in sorted(bps, key=lambda c: (len(c), c)):
        if chrom not in sizes:
            print(f'# skipping {chrom}: not in chrom sizes')
            continue
        L = sizes[chrom]
        peaks = merge(peaks_raw.get(chrom, []))
        bp = np.array(bps[chrom], dtype=np.int64)
        s, e = bp[:, 0], bp[:, 1]
        obs = int((coverage_fraction(s, e, peaks) >= a.min_frac).sum())

        base = merge(mask.get(chrom, [])) if mask else np.array([[0, L]])
        base = [tuple(x) for x in base]
        if strat:
            sm = merge(strat.get(chrom, []))
            inside = coverage_fraction(s, e, sm) >= 0.5
            # complement of strata within base regions
            def intersect(A, B):
                out, i, j = [], 0, 0
                while i < len(A) and j < len(B):
                    lo, hi = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
                    if lo < hi:
                        out.append((lo, hi))
                    if A[i][1] < B[j][1]:
                        i += 1
                    else:
                        j += 1
                return out
            comp, prev = [], 0
            for x0, x1 in sm:
                if x0 > prev:
                    comp.append((prev, x0))
                prev = max(prev, x1)
            if prev < L:
                comp.append((prev, L))
            regions_in = intersect(base, [tuple(x) for x in sm])
            regions_out = intersect(base, comp)
        else:
            inside = np.zeros(len(s), dtype=bool)
            regions_in, regions_out = base, base

        null = np.zeros(a.n)
        for k in range(len(s)):
            length = int(e[k] - s[k])
            regs = allowed_starts(length, L, regions_in if inside[k] else regions_out)
            pos = sample_positions(rng, length, regs, a.n)
            if pos is None:
                continue
            null += coverage_fraction(pos, pos + length, peaks) >= a.min_frac
        p = (1 + np.sum(null >= obs)) / (1 + a.n)
        exp = null.mean()
        rows.append((chrom, len(s), obs, exp, obs / exp if exp > 0 else float('inf'), p))
        g_obs += obs
        g_null += null

    m = len(rows)
    print('chrom\tn_breakpoints\tobserved_overlap\texpected_overlap\tfold_enrichment\tp_empirical\tp_bonferroni')
    for c, n, o, ex, fe, p in rows:
        print(f'{c}\t{n}\t{o}\t{ex:.1f}\t{fe:.2f}\t{p:.2e}\t{min(1.0, p * m):.2e}')
    gp = (1 + np.sum(g_null >= g_obs)) / (1 + a.n)
    gexp = g_null.mean()
    print(f'GENOME\t{sum(r[1] for r in rows)}\t{g_obs}\t{gexp:.1f}\t{g_obs / gexp if gexp else float("inf"):.2f}\t{gp:.2e}\tNA')
    print(f'# n = {a.n} permutations; minimum attainable p = {1 / (1 + a.n):.1e}')


if __name__ == '__main__':
    main()
