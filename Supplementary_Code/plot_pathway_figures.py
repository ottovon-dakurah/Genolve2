"""
plot_pathway_figures.py

Draws Figure S1 (constrained Genolve+ solutions across seeded realizations) and
Figure S2 (unconstrained solutions) from the JSON written by
collect_distinct_solutions.py.

Usage:
    python Supplementary_Code/plot_pathway_figures.py results_v2/distinct_solutions.json out_dir/
Writes Figure_S1.{png,pdf} and Figure_S2.{png,pdf}.
"""
import collections
import json
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ACCENT = '#2a78d6'      # categorical slot 1 (single series / highlight)
BLOCK = '#ecebe6'       # unchanged block fill
EDGE = '#8a8983'
INK = '#1f1f1d'
MUTED = '#6b6a64'
GRID = '#e3e2dc'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': EDGE,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': INK,
                     'svg.fonttype': 'none', 'pdf.fonttype': 42})

OP_NAMES = {'trp0': 'Transposition: excision', 'trp1': 'Transposition: reinsertion',
            'trp2': 'Transposition: reinsertion (2 events)', 'b_trl': 'Balanced translocation',
            'u_trl': 'Unbalanced translocation', 'fus': 'Fusion', 'fis': 'Fission', 'inv': 'Inversion',
            'ins': 'Insertion', 'dele': 'Deletion', 'dup': 'Duplication'}
SHORT = [('trp1', 'trp'), ('trp2', 'trp(2)'), ('b_trl', 'b-trl'), ('u_trl', 'u-trl'), ('fus', 'fus'),
         ('fis', 'fis'), ('inv', 'inv'), ('ins', 'ins'), ('dele', 'del'), ('dup', 'dup')]


def events(c):
    return (c['inv'] + c['trp1'] + 2 * c['trp2'] + c['b_trl'] + c['u_trl'] + c['fis'] + c['fus']
            + c['ins'] + c['dele'] + c['dup'])


def comp_key(c):
    return tuple((k, c[k]) for k, _ in SHORT if c.get(k))


def comp_label(key):
    c = dict(key)
    parts = [f"{c[k]} {s}" for k, s in SHORT if c.get(k)]
    n = sum(v for k, v in key) + c.get('trp2', 0)
    return ' · '.join(parts) + f"  ({n} events)"


def neighbours(genome):
    """block -> (chromosome-local left neighbour, right neighbour) with signs, for change detection."""
    out = {}
    for chrom in genome:
        blocks = [b for b in chrom if b != 'o']
        circ = 'o' in chrom
        for i, b in enumerate(blocks):
            left = blocks[i - 1] if i > 0 else (blocks[-1] if circ else None)
            right = blocks[i + 1] if i < len(blocks) - 1 else (blocks[0] if circ else None)
            out[abs(b)] = (b, left, right, circ)
    return out


def draw_steps(ax, genomes, ops, title):
    """One row per genome state; changed blocks highlighted."""
    n = len(genomes)
    ax.set_xlim(-0.2, 1)
    ax.axis('off')
    ax.set_title(title, loc='left', fontsize=9, color=INK, pad=6, x=0.0)
    bw, gap, h = 1.12, 0.7, 0.62
    label_w = 11.5
    maxw = max(sum(len([b for b in c if b != 'o']) * 1.12 + gap for c in g) for g in genomes)
    ax.set_xlim(0, label_w + maxw + 0.5)
    ax.set_ylim(-0.6, n - 0.4)
    ax.invert_yaxis()
    prev = None
    for row, g in enumerate(genomes):
        nb = neighbours(g)
        if row == 0:
            lab = 'FJSA40.2 (source)'
        else:
            lab = f"{row}. {OP_NAMES.get(ops[row - 1][0], ops[row - 1][0])}"
        if row == n - 1:
            lab += '  → MTZ13.12'
        ax.text(0, row, lab, va='center', ha='left', fontsize=7, color=INK if row in (0, n - 1) else MUTED)
        x = label_w
        for chrom in g:
            circ = 'o' in chrom
            blocks = [b for b in chrom if b != 'o']
            x0 = x
            for b in blocks:
                changed = prev is not None and (abs(b) not in prev or prev[abs(b)] != nb[abs(b)])
                ax.add_patch(FancyBboxPatch((x, row - h / 2), bw - 0.12, h, boxstyle='round,pad=0,rounding_size=0.12',
                                            facecolor=ACCENT if changed else BLOCK, edgecolor='none'))
                ax.text(x + (bw - 0.12) / 2, row, str(b), ha='center', va='center', fontsize=5.8,
                        color='white' if changed else INK)
                x += 1.12
            if circ:  # circular intermediate: bracket underneath
                ax.plot([x0 + 0.05, x - 0.17], [row + h / 2 + 0.08] * 2, color=ACCENT, lw=1.2)
                ax.text(x - 0.05, row + h / 2 + 0.08, '○', fontsize=6, va='center', color=ACCENT)
            x += gap
        prev = nb


def bar_panel(ax, labels, values, title, xlabel, annotate=True):
    y = range(len(labels))
    ax.barh(list(y), values, height=0.62, color=[ACCENT if l not in ('Mixed',) and not l.startswith('Other') else '#b9b8b0' for l in labels],
            edgecolor='white', linewidth=2)
    ax.set_yticks(list(y))
    ax.set_yticklabels(['Realizations selecting >1 composition' if l == 'Mixed' else l for l in labels], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=7.5, color=MUTED)
    ax.set_title(title, loc='left', fontsize=9, color=INK, pad=6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.spines['left'].set_color(GRID)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)
    if annotate:
        m = max(values)
        for yi, v in zip(y, values):
            ax.text(v + m * 0.01, yi, f"{v:,}", va='center', fontsize=7, color=INK)
        ax.set_xlim(0, m * 1.12)


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    D = json.load(open(src))
    cons = D['constrained']
    n_seeds = len(cons)

    # ---------------- Figure S1 ----------------
    sole = collections.Counter()
    mixed = 0
    exact = collections.Counter()
    rep = {}
    for r in cons:
        comps = {comp_key(d['counts']) for d in r['distinct']}
        if len(comps) == 1:
            sole[next(iter(comps))] += 1
        else:
            mixed += 1
        for d in r['distinct']:
            k = tuple(sorted(o[0] + o[1] for o in d['ops']))
            exact[k] += 1
            rep.setdefault(k, d)
    items = sole.most_common()
    common = [(k, v) for k, v in items if v >= 3]
    rare = [(k, v) for k, v in items if v < 3]
    labels = [comp_label(k) for k, _ in common]
    values = [v for _, v in common]
    if rare:
        labels.append(f'Other compositions ({len(rare)} types, 10–14 events)')
        values.append(sum(v for _, v in rare))
    if mixed:
        labels.append('Mixed')
        values.append(mixed)
    assert all(9 <= sum(c for _, c in k) <= 14 for k, _ in rare)
    assert sum(values) == n_seeds
    top_key, top_n = exact.most_common(1)[0]
    top = rep[top_key]

    fig = plt.figure(figsize=(7.5, 10.2))
    ax = fig.add_axes([0.40, 0.765, 0.56, 0.2])
    bar_panel(ax, labels, values, f'a   Event composition of the selected solution ({n_seeds} seeded realizations)',
              'Realizations')
    ax2 = fig.add_axes([0.0, 0.05, 1.0, 0.66])
    draw_steps(ax2, top['genomes'], top['ops'],
               f'b   Most frequently selected solution (selected in {top_n} of {n_seeds} realizations): one ordering')
    fig.text(0.01, 0.005, 'Blocks are Mauve synteny blocks (sign = orientation); highlighted blocks have a new neighbour after '
             'that step; ○ marks a circular intermediate.\ntrp = transposition, b-trl / u-trl = balanced / unbalanced '
             'translocation, fus = fusion, fis = fission, ins = insertion, del = deletion.',
             fontsize=6.5, color=MUTED, va='bottom')
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'Figure_S1.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # ---------------- Figure S2 ----------------
    u = D['unconstrained']
    by = collections.defaultdict(list)
    for d in u['distinct']:
        by[comp_key(d['counts'])].append(d)
    keys = sorted(by, key=lambda k: -len(by[k]))
    labs = [comp_label(k) for k in keys]
    nsol = [len(by[k]) for k in keys]
    nord = [sum(d['n_orderings'] for d in by[k]) for k in keys]
    assert sum(nsol) == len(u['distinct']) and sum(nord) == u['num_solutions']
    # representative: most-ordered solution of the most common composition that differs from S1(b)
    cand = sorted(by[keys[0]], key=lambda d: -d['n_orderings'])
    s1key = top_key
    rep2 = next(d for d in cand if tuple(sorted(o[0] + o[1] for o in d['ops'])) != s1key)

    fig = plt.figure(figsize=(7.5, 10.2))
    a = fig.add_axes([0.42, 0.80, 0.27, 0.14])
    bar_panel(a, labs, nsol, f'a   Distinct solutions (n = {len(u["distinct"])})', 'Distinct solutions')
    b = fig.add_axes([0.71, 0.80, 0.27, 0.14])
    bar_panel(b, labs, nord, f'b   Orderings (n = {u["num_solutions"]:,})', 'Minimum-cost event sequences')
    plt.setp(b.get_yticklabels(), visible=False)
    b.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 1000:.0f}k' if v else '0'))
    c = fig.add_axes([0.0, 0.05, 1.0, 0.68])
    draw_steps(c, rep2['genomes'], rep2['ops'],
               f'c   One unconstrained solution, {comp_label(comp_key(rep2["counts"])).replace("  (", " (")}: one of its '
               f'{rep2["n_orderings"]:,} orderings')
    fig.text(0.01, 0.005, 'All constraint multipliers set to 1. All 46 solutions have the parsimony minimum of nine events. '
             'Highlighted blocks have a new neighbour after that step;\n○ marks a circular intermediate. Abbreviations as '
             'in Figure S1.', fontsize=6.5, color=MUTED, va='bottom')
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'Figure_S2.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('S1 top exact scenario selected in', top_n, 'realizations; compositions:', list(zip(labels, values)))
    print('S2:', list(zip(labs, nsol, nord)))


if __name__ == '__main__':
    main()
