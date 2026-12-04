"""
mauve_breakpoints_to_bed.py

Derives Mauve LCB-boundary breakpoints for one genome of a pairwise
progressiveMauve alignment and lifts them to a reference assembly (e.g.
S288C/sacCer3) so they can be compared with reference-coordinate annotations
such as H3K9ac ChIP-exo peaks.

Steps
1. Parse the .xmfa: each LCB gives an interval per genome in Mauve's
   concatenated coordinates (contigs joined in FASTA order, 1-based).
2. Convert to per-contig coordinates with the genome's .fai index (contig order
   and lengths). Verified by comparing the first aligned bases to the FASTA.
3. On each contig, sort LCBs; every gap between consecutive LCBs is a
   breakpoint interval (Mauve-derived breakpoint). Only LCBs present in both
   genomes are used; sequence aligned in one genome only is treated as gap. Each breakpoint is flagged
   'rearrangement' when the two flanking LCBs are NOT adjacent and co-linear in
   the other genome, and 'colinear' otherwise (an indel/unaligned gap that
   Mauve split, but that does not change block order).
4. Lift-over: the flank sequences (--flank bp) immediately left and right of
   each breakpoint are mapped to the reference with minimap2; the breakpoint is
   placed between the inner ends of the two mapped flanks (or at a single flank
   end if only one maps uniquely, or if they map to different chromosomes).

Output BED (0-based half-open, reference coordinates):
chrom start end name genome_contig:start-end class

Usage:
    python mauve_breakpoints_to_bed.py alignment.xmfa genome1.fna genome2.fna \
        reference.fa --genome 1 --out breakpoints.bed [--flank 1000] [--min_mapq 20]
"""
import argparse
import os
import re
import subprocess
import tempfile
from collections import defaultdict

HEADER = re.compile(r'^>\s*(\d+):(\d+)-(\d+)\s+([+-])')
ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII',
         'XIII', 'XIV', 'XV', 'XVI']


def read_fai(fasta):
    if not os.path.exists(fasta + '.fai'):
        subprocess.run(['samtools', 'faidx', fasta], check=True)
    names, lens = [], []
    with open(fasta + '.fai') as fh:
        for line in fh:
            f = line.split('\t')
            names.append(f[0])
            lens.append(int(f[1]))
    return names, lens


def to_contig(pos, names, lens):
    """Concatenated 1-based coordinate -> (contig, 1-based position)."""
    off = 0
    for n, L in zip(names, lens):
        if pos <= off + L:
            return n, pos - off
        off += L
    raise ValueError(pos)


def parse_xmfa(path):
    blocks, cur = [], {}
    with open(path) as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            if line.startswith('='):
                if cur:
                    blocks.append(cur)
                cur = {}
                continue
            m = HEADER.match(line)
            if m:
                g, s, e, strand = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
                if e > 0:
                    cur[g] = (s, e, strand)
    if cur:
        blocks.append(cur)
    return blocks


def fetch(fasta, region):
    out = subprocess.run(['samtools', 'faidx', fasta, region], check=True,
                         capture_output=True, text=True).stdout
    return ''.join(out.splitlines()[1:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('xmfa')
    ap.add_argument('genome1')
    ap.add_argument('genome2')
    ap.add_argument('reference')
    ap.add_argument('--genome', type=int, default=1, choices=[1, 2])
    ap.add_argument('--out', required=True)
    ap.add_argument('--flank', type=int, default=1000)
    ap.add_argument('--min_mapq', type=int, default=20)
    a = ap.parse_args()

    fastas = {1: a.genome1, 2: a.genome2}
    idx = {g: read_fai(f) for g, f in fastas.items()}
    blocks = parse_xmfa(a.xmfa)
    me, other = a.genome, 3 - a.genome

    # per-genome LCB records in contig coordinates
    recs = {1: [], 2: []}
    for bi, b in enumerate(blocks):
        if not (1 in b and 2 in b):
            continue  # only LCBs shared by both genomes define breakpoints
        for g in (1, 2):
            if g in b:
                s, e, strand = b[g]
                c1, p1 = to_contig(s, *idx[g])
                c2, p2 = to_contig(e, *idx[g])
                if c1 != c2:  # block spans a contig junction (should not happen); clip to first contig
                    p2 = idx[g][1][idx[g][0].index(c1)]
                recs[g].append((c1, p1, p2, strand, bi))

    # order of LCBs in the other genome: neighbour test for co-linearity
    pos_other = {}
    by_contig_other = defaultdict(list)
    for c, s, e, strand, bi in recs[other]:
        by_contig_other[c].append((s, e, strand, bi))
    for c, lst in by_contig_other.items():
        lst.sort()
        for i, (s, e, strand, bi) in enumerate(lst):
            pos_other[bi] = (c, i, strand)
    strand_me = {bi: strand for c, s, e, strand, bi in recs[me]}

    def colinear(b1, b2):
        """b1 then b2 (left->right in genome `me`) adjacent & same relative order in the other genome."""
        if b1 not in pos_other or b2 not in pos_other:
            return False
        c1, i1, s1 = pos_other[b1]
        c2, i2, s2 = pos_other[b2]
        if c1 != c2:
            return False
        r1 = s1 if strand_me[b1] == '+' else ('-' if s1 == '+' else '+')
        r2 = s2 if strand_me[b2] == '+' else ('-' if s2 == '+' else '+')
        if r1 != r2:
            return False
        return (i2 - i1 == 1) if r1 == '+' else (i1 - i2 == 1)

    by_contig = defaultdict(list)
    for c, s, e, strand, bi in recs[me]:
        by_contig[c].append((s, e, bi))
    bps = []
    for c, lst in by_contig.items():
        lst.sort()
        for (s1, e1, b1), (s2, e2, b2) in zip(lst, lst[1:]):
            lo, hi = e1, s2 - 1  # breakpoint between last base of LCB1 and first of LCB2 (1-based closed -> 0-based [e1, s2-1))
            if hi < lo:
                lo, hi = min(e1, s2), max(e1, s2)
            cls = 'colinear' if colinear(b1, b2) else 'rearrangement'
            bps.append((c, lo, hi, cls))

    # lift-over via flank mapping
    clen = dict(zip(*idx[me]))
    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, 'flanks.fa')
        with open(fq, 'w') as out:
            for k, (c, lo, hi, cls) in enumerate(bps):
                L = clen[c]
                ls, le = max(1, lo - a.flank + 1), lo
                rs, re_ = hi + 1, min(L, hi + a.flank)
                if le - ls + 1 >= 200:
                    out.write(f'>{k}_L\n{fetch(fastas[me], f"{c}:{ls}-{le}")}\n')
                if re_ - rs + 1 >= 200:
                    out.write(f'>{k}_R\n{fetch(fastas[me], f"{c}:{rs}-{re_}")}\n')
        paf = subprocess.run(['minimap2', '-x', 'asm10', '--secondary=no', a.reference, fq],
                             check=True, capture_output=True, text=True).stdout
    hits = {}
    for line in paf.splitlines():
        f = line.split('\t')
        q, qlen, qs, qe, strand, t, tlen, ts, te, nm, alen, mapq = f[:12]
        if int(mapq) < a.min_mapq or (int(qe) - int(qs)) < 0.5 * int(qlen):
            continue
        k, side = q.split('_')
        # inner end = the end adjacent to the breakpoint
        if side == 'L':
            inner = int(te) if strand == '+' else int(ts)
        else:
            inner = int(ts) if strand == '+' else int(te)
        prev = hits.get((int(k), side))
        if prev is None or int(alen) > prev[2]:
            hits[(int(k), side)] = (t, inner, int(alen))

    n_ok = n_one = n_none = 0
    with open(a.out, 'w') as out:
        for k, (c, lo, hi, cls) in enumerate(bps):
            L, R = hits.get((k, 'L')), hits.get((k, 'R'))
            if L and R and L[0] == R[0] and abs(L[1] - R[1]) <= max(5 * (hi - lo) + 2000, 10000):
                s, e = sorted((L[1], R[1]))
                chrom = L[0]
                n_ok += 1
            elif L or R:
                chrom, p = (L or R)[:2]
                s, e = p, p
                n_one += 1
            else:
                n_none += 1
                continue
            if e <= s:
                e = s + 1
            out.write(f'{chrom}\t{s}\t{e}\tbp{k}\t{c}:{lo}-{hi}\t{cls}\n')
    print(f'{len(blocks)} LCBs; {len(bps)} breakpoints in genome {me} '
          f'({sum(b[3] == "rearrangement" for b in bps)} rearrangement, '
          f'{sum(b[3] == "colinear" for b in bps)} colinear)')
    print(f'lifted: {n_ok} both flanks, {n_one} one flank, {n_none} unmapped -> {a.out}')


if __name__ == '__main__':
    main()
