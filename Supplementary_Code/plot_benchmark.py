"""
plot_benchmark.py

Figure for the Genolve+ simulation benchmark: probability of recovering the
true rearrangement scenario as a function of beta (how strongly the simulated
history follows the constraint model), for each reconstruction method.

Usage:
    python Supplementary_Code/plot_benchmark.py out_prefix \
        "label|path/to/run.replicates.tsv|k" [...]
Writes out_prefix.png and out_prefix.pdf.
"""
import csv
import math
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

METHODS = [('uncon', 'Unconstrained parsimony', '#2a78d6', 'o'),
           ('oracle', 'Constrained, true priors', '#eb6834', 's'),
           ('consensus', 'Constrained, re-sampled priors (consensus of 20)', '#1baf7a', '^'),
           ('resampled', 'Constrained, re-sampled priors (single run)', '#eda100', 'D')]
INK, MUTED, GRID, EDGE = '#1f1f1d', '#6b6a64', '#e3e2dc', '#8a8983'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': EDGE,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'pdf.fonttype': 42})


def load(path, k):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter='\t'):
            if int(r['k']) == k:
                rows.append(r)
    return rows


def ci(x, rng, n=4000):
    x = np.asarray(x, float)
    b = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    out = sys.argv[1]
    panels = [s.split('|') for s in sys.argv[2:]]
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5, 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for idx, (ax, (label, path, k)) in enumerate(zip(axes, panels)):
        rows = load(path, int(k))
        betas = sorted({float(r['beta']) for r in rows})
        xs = np.arange(len(betas))
        for key, name, color, marker in METHODS:
            m, lo, hi = zip(*[ci([float(r[key]) for r in rows if float(r['beta']) == b], rng) for b in betas])
            ax.fill_between(xs, lo, hi, color=color, alpha=0.08, linewidth=0)
            ax.plot(xs, m, color=color, lw=2, marker=marker, ms=5, markeredgecolor='white',
                    markeredgewidth=1, label=name, zorder=3)
        n_un = np.median([float(r['n_uncon']) for r in rows if float(r['beta']) == 0.0])
        reps = len({r['rep'] for r in rows})
        ax.set_xticks(xs)
        ax.set_xticklabels(['∞' if math.isinf(b) else f'{b:g}' for b in betas])
        ax.set_title(f'{"abc"[idx]}   {label}', loc='left', fontsize=8.5, color=INK, pad=4)
        ax.text(0.02, 0.98, f'{k} events, {reps} replicates\nmedian {n_un:.0f} tied unconstrained solutions',
                transform=ax.transAxes, fontsize=6.5, color=MUTED, va='top')
        ax.set_ylim(0, 1)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('P(true scenario recovered)', fontsize=7.5, color=INK)
    fig.supxlabel('β: how strongly the simulated true history follows the constraint costs (0 = not at all; ∞ = always the cheapest)',
                  fontsize=7, color=MUTED, y=0.1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    print('wrote', out)


if __name__ == '__main__':
    main()
