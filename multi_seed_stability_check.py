"""
multi_seed_stability_check.py

Driver script to check how sensitive Genolve+ results are to the random seed
used for orientation-aware intergenic-length sampling
(Biological_Constraints.sample_yeast_intergenic_length / get_or_sample_intergenic_length).

WHY THIS MATTERS
Intergenic lengths in the current pipeline are still simulated (drawn from
orientation-specific distributions), not real per-locus annotation for
FJSA40.2/MTZ13.12. A single run with one seed is therefore one particular
draw from that synthetic length landscape. This script runs the SAME
genomeA/genomeB comparison across many seeds and reports whether the
headline patterns (in particular: what fraction of sampled intergenic
regions end up classified divergent / tandem / convergent, and how often the
anchor bonus fires) are stable across seeds, or whether they vary a lot --
which would mean a single seed's numbers shouldn't be reported in the
manuscript as if they were a stable finding.

WHAT THIS SCRIPT DOES
For each seed, it:
  1. Builds a fresh, seeded Constraints instance for the fixed genomeA/genomeB
     pair (memoization is per-instance, so each seed gets its own independent
     cache -- this is intentional, so seeds don't leak into each other).
  2. Runs the full build_hash_table() / build_network() pipeline.
  3. Reports:
       - network size (nodes/edges explored)
       - cheapest source->target path length (edges) and total weight, as a
         proxy for "edit distance" / overall pathway cost
       - the distribution of divergent/tandem/convergent classifications
         across every intergenic region sampled during the run (this is the
         statistic that directly underlies the manuscript's "100% tandem, 0%
         divergent/convergent" claim -- this script lets you check whether
         that split is stable across seeds or seed-dependent)
       - how often the anchor bonus (>=800bp AND anchor_orientation) fired
       - how many unique loci were memoized (sanity check that memoization is
         actually active)

WHAT THIS SCRIPT DOES NOT DO
It does not reproduce the manuscript's "133,296 pathways" / "16,786,320
pathways" style statistics. Those numbers come from whatever downstream
path-enumeration/statistics code counts and scores ALL near-optimal paths
through the state-space network (not among the files reviewed so far:
Path_node.py, Path_network.py, Genome_extremities_and_adjacencies.py,
Biological_Constraints.py). If you can share that script, this driver can be
extended to loop it across seeds too, so the actual manuscript-reported
numbers get a proper stability check rather than just the network-level
proxies below.

USAGE
    python multi_seed_stability_check.py
Edit SEEDS / GENOME_A / GENOME_B / OPERATION_WEIGHTS below as needed. Runtime
scales with (number of seeds) x (size of the search tree), so for a genome as
large as the manuscript's 23-block comparison, start with a small number of
seeds (5-10) to gauge runtime before scaling up to 50+.
"""

import statistics
from collections import Counter

import networkx as nx

from Path_node import Node
from Path_network import build_hash_table, build_network
from Genome_extremities_and_adjacencies import Extremities_and_adjacencies
from Biological_Constraints import Constraints

# ---------------------------------------------------------------------------
# CONFIGURATION -- edit as needed
# ---------------------------------------------------------------------------

# Default: the FJSA40.2 (source) / MTZ13.12 (target) 23-block permutation
# matrices used in the manuscript. Replace with your actual genomeA/genomeB
# if these have changed.
GENOME_A = [[1, 4, 2], [3, 5], [6], [8], [9, -13, 11], [12, 14],
            [15, 17, 22, 18], [19, 16, 20], [21, 7, 10, 23]]
GENOME_B = [[1, 2], [3, 4, 5], [6, 7], [8, 9, 10], [11], [12, 13, 14],
            [15, 16, 17, 18], [19, 20], [21, 22, 23]]

# Relative operation-type weights (inv, trp, b_trl, u_trl, fis/dup,
# fus/ins/dele), passed through unchanged to build_hash_table. Keep these in
# sync with whatever you actually run for the manuscript.
OPERATION_WEIGHTS = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

# Which orientation is treated as the structural/cohesin anchor -- keep in
# sync with the Constraints default / manuscript Methods text.
ANCHOR_ORIENTATION = 'convergent'

# Seeds to test. Start small (5-10) to check runtime on your actual genome
# size before scaling up to 50+ for a more precise stability estimate.
SEEDS = list(range(5))  # ~30s/seed at full 23-block manuscript scale; raise once runtime is confirmed acceptable

# ---------------------------------------------------------------------------


def run_one_seed(seed, genomeA=GENOME_A, genomeB=GENOME_B,
                  weights=OPERATION_WEIGHTS, anchor_orientation=ANCHOR_ORIENTATION):
    """Runs the pathway search once for a single seed and collects summary stats."""
    get_adj = Extremities_and_adjacencies()
    adjA = get_adj.ordered_and_sorted_adjacencies(genomeA)
    adjB = get_adj.ordered_and_sorted_adjacencies(genomeB)

    intergen = Constraints(genomeB, genomeA, anchor_orientation=anchor_orientation, seed=seed)

    root = Node(adjA)
    hash_table = {hash(str(root.state)): root}
    build_hash_table(root, hash_table, adjB, weights, genomeB, genomeA, intergen)

    network = build_network(hash_table)

    # Locate the target node (state matches the target adjacency list) for a
    # cheapest-path proxy statistic.
    target_node = None
    for n in network.nodes():
        if n.state == adjB:
            target_node = n
            break

    path_length_edges = None
    path_weight = None
    if target_node is not None and nx.has_path(network, root, target_node):
        path = nx.shortest_path(network, root, target_node, weight='weight')
        path_length_edges = len(path) - 1
        path_weight = nx.shortest_path_length(network, root, target_node, weight='weight')

    # Aggregate orientation/anchor statistics logged during this run.
    orientation_counts = Counter()
    n_ops_with_irs = 0
    n_anchor_fires = 0
    for entry in intergen.sampled_orientations_log:
        if entry["IRs"]:
            n_ops_with_irs += 1
        for o in entry["IR_orientations"]:
            orientation_counts[o] += 1
        if entry["is_anchor"]:
            n_anchor_fires += 1

    total_irs = sum(orientation_counts.values())

    return {
        "seed": seed,
        "nodes_explored": network.number_of_nodes(),
        "edges_explored": network.number_of_edges(),
        "path_length_edges": path_length_edges,
        "path_weight": path_weight,
        "unique_loci_memoized": len(intergen._intergenic_cache),
        "total_irs_sampled": total_irs,
        "pct_divergent": 100 * orientation_counts.get("divergent", 0) / total_irs if total_irs else None,
        "pct_tandem": 100 * orientation_counts.get("tandem", 0) / total_irs if total_irs else None,
        "pct_convergent": 100 * orientation_counts.get("convergent", 0) / total_irs if total_irs else None,
        "n_ops_scored": len(intergen.sampled_orientations_log),
        "n_anchor_fires": n_anchor_fires,
        "pct_anchor_fires": 100 * n_anchor_fires / len(intergen.sampled_orientations_log)
                             if intergen.sampled_orientations_log else None,
    }


def _fmt(x, width, decimals=1):
    if x is None:
        return f"{'--':>{width}}"
    if isinstance(x, float):
        return f"{x:>{width}.{decimals}f}"
    return f"{x:>{width}}"


def main():
    print(f"Running {len(SEEDS)} seeds over genomeA/genomeB "
          f"({len(GENOME_A)} vs {len(GENOME_B)} chromosomes)...\n")

    results = [run_one_seed(seed) for seed in SEEDS]

    header = (f"{'seed':>5} {'nodes':>6} {'edges':>6} {'pathlen':>8} {'pathwt':>9} "
              f"{'loci':>5} {'%div':>6} {'%tan':>6} {'%conv':>6} {'%anchor':>8}")
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['seed']:>5} {_fmt(r['nodes_explored'],6)} {_fmt(r['edges_explored'],6)} "
              f"{_fmt(r['path_length_edges'],8)} {_fmt(r['path_weight'],9,4)} "
              f"{_fmt(r['unique_loci_memoized'],5)} {_fmt(r['pct_divergent'],6)} "
              f"{_fmt(r['pct_tandem'],6)} {_fmt(r['pct_convergent'],6)} "
              f"{_fmt(r['pct_anchor_fires'],8)}")

    print("\n--- Stability summary across seeds ---")

    def summarize(key, label, decimals=2):
        vals = [r[key] for r in results if r[key] is not None]
        if not vals:
            print(f"{label}: no data (no seed produced a value)")
            return
        print(f"{label}: mean={statistics.mean(vals):.{decimals}f}, "
              f"stdev={statistics.pstdev(vals):.{decimals}f} "
              f"(range {min(vals):.{decimals}f} - {max(vals):.{decimals}f})")

    summarize("path_length_edges", "Cheapest-path length (edges)")
    summarize("path_weight", "Cheapest-path total weight", decimals=4)
    summarize("pct_divergent", "% intergenic regions classified divergent")
    summarize("pct_tandem", "% intergenic regions classified tandem")
    summarize("pct_convergent", "% intergenic regions classified convergent")
    summarize("pct_anchor_fires", "% operations receiving the anchor bonus")

    if not any(r["path_length_edges"] is not None for r in results):
        print(
            "\nNote: no seed found a path from source to target in the explored "
            "network. If this is unexpected, check that GENOME_A/GENOME_B here "
            "match what your actual pipeline entry point uses, and that the "
            "search isn't being pruned/limited in a way this minimal driver "
            "doesn't replicate."
        )

    print(
        "\nReminder: this reports network-level proxies (cheapest-path length/"
        "weight, orientation distribution, anchor-fire rate), not the "
        "manuscript's 'N candidate pathways' statistic, which depends on "
        "downstream path-enumeration code not included in the files reviewed "
        "so far. See module docstring."
    )


if __name__ == "__main__":
    main()
