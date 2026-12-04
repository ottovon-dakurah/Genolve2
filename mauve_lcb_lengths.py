"""
mauve_lcb_lengths.py

Extracts REAL per-block lengths from a progressiveMauve/Mauve alignment, for
use with `Genolve_.py -block_lengths`. With real lengths, the Hi-C spatial
constraint is evaluated at the measured distance between an operation's cut
sites (locus-specific) instead of at distances built from sampled block sizes.

Input: the Mauve .xmfa alignment file. Each LCB is one alignment block,
terminated by a line containing only '='; each sequence in the block has a
header line '> seq_index:start-end strand path'. Blocks are numbered here in
the order they appear in the .xmfa (1, 2, 3, ...).

IMPORTANT: check that this numbering matches the block IDs in your Genolve+
genome files (e.g. FJSA.txt / MTZ.txt). If you exported the signed permutation
from the Mauve GUI, its numbering follows the LCB order; confirm on two or
three blocks before using the output. Use --min_length to drop the small
blocks that were excluded by your LCB-weight threshold so the numbering lines
up, or edit the output by hand.

Usage:
    python mauve_lcb_lengths.py alignment.xmfa --genome 1 > block_lengths.csv
    python Genolve_.py ... -block_lengths block_lengths.csv

Output CSV: block_id,length_bp (length in the chosen genome; --genome mean
averages over all genomes present in that block).
"""
import argparse
import re

HEADER = re.compile(r'^>\s*(\d+):(\d+)-(\d+)\s+([+-])')


def parse_xmfa(path):
    blocks, current = [], {}
    with open(path) as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            if line.startswith('='):
                if current:
                    blocks.append(current)
                current = {}
                continue
            m = HEADER.match(line)
            if m:
                seq, start, end = int(m.group(1)), int(m.group(2)), int(m.group(3))
                if end > 0:  # 0-0 means the genome is absent from this block
                    current[seq] = end - start + 1
    if current:
        blocks.append(current)
    return blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('xmfa')
    ap.add_argument('--genome', default='1', help="genome index in the xmfa (1, 2, ...) or 'mean'")
    ap.add_argument('--min_length', type=int, default=0, help='skip blocks shorter than this (bp)')
    ap.add_argument('--require_all', action='store_true',
                    help='keep only blocks present in every genome (conserved LCBs)')
    a = ap.parse_args()

    blocks = parse_xmfa(a.xmfa)
    n_genomes = max((max(b) for b in blocks if b), default=0)
    print('block_id,length_bp')
    bid = 0
    for b in blocks:
        if a.require_all and len(b) < n_genomes:
            continue
        if a.genome == 'mean':
            length = sum(b.values()) / len(b) if b else 0
        else:
            length = b.get(int(a.genome), 0)
        if length < max(1, a.min_length):
            continue
        bid += 1
        print(f'{bid},{int(round(length))}')


if __name__ == '__main__':
    main()
