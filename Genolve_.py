"""
Genolve_.py

PATCH NOTES (this revision):

1. CRITICAL FIX -- classify_intergenic_type() / parse_and_classify_adjacencies()
   were an entirely separate, independent copy of divergent/tandem/convergent
   classification logic from the one already fixed in Biological_Constraints.py,
   and had the SAME root bug, in a more clear-cut form:

       sign_a = '-' if gene_a < 0 else '+'

   `gene_a`/`gene_b` here are extremity values pulled out of operation tuples.
   Extremities are always non-negative by construction (see
   Genome_extremities_and_adjacencies.gene_extremities() -- sign is stripped
   via abs() and re-encoded as extremity ORDER, not value sign). So
   `gene_a < 0` is unconditionally False, sign_a/sign_b are unconditionally
   '+', and every successful classification was unconditionally 'Tandem'.
   This -- not merely "few inverted blocks in this genome" -- is the primary,
   deterministic reason the manuscript's "Divergent/Convergent/Tandem" report
   came back 100% tandem.

   FIX: classify_intergenic_type() and parse_and_classify_adjacencies() are
   removed. Reporting now calls the SAME, already-fixed
   Constraints._lookup_strand() / Constraints.classify_orientation() used
   during the search itself (see Biological_Constraints.py), so there is one
   source of truth for orientation instead of two independently-broken copies.

2. Path_network.build_hash_table(...) was called without the `intergen`
   parameter, so this driver could not be seeded even in principle, and built
   a fresh (unseeded) Constraints() at every node internally (see
   Path_network.py patch notes from the previous revision). FIX: run() now
   builds ONE seeded Constraints instance up front and passes it through.

3. run() ignored the argparse arguments for source genome (-s), target genome
   (-t), weight ratios (-r), and fDNA fragments (-f) entirely, and instead
   read hardcoded absolute paths
   (/Users/otto/Genolve2/Text_files/FJSA.txt etc.). FIX: run() now reads the
   paths the user actually supplied on the command line.

4. NEW: -seed CLI argument for single-run reproducibility, and a new
   -stability_seeds CLI argument that runs the full pipeline once per seed
   (0..N-1) and writes a stability summary comparing the ACTUAL manuscript
   statistics (number of solutions, edit distance, event composition,
   Divergent/Convergent/Tandem breakpoint composition) across seeds -- see
   run_stability_check() below. This supersedes the standalone
   multi_seed_stability_check.py script for anything beyond a quick sanity
   check, because it uses the real per-path statistics this script computes,
   not network-level proxies.

PERFORMANCE NOTE: a single run at manuscript scale (23 blocks) took
~20-30s just for build_hash_table() in isolated testing, before
all_shortest_paths() enumeration (which is more expensive than a single
shortest_path() call) and the two full tqdm passes over every shortest path.
-stability_seeds N will run the ENTIRE pipeline N times. Start with a small N
(e.g., 3-5) to gauge total runtime on your machine before scaling up.
"""

from networkx import all_shortest_paths
from Path_node import Node
from Genome_extremities_and_adjacencies import Extremities_and_adjacencies
from Biological_Constraints import Constraints
import Path_network
import random
import statistics
import time
import argparse
import sys
import os
import itertools
from tqdm import tqdm

t0 = time.time()
bar_format = '{l_bar}{bar}| {n_fmt}/{total_fmt}'


def read_csv(file_path):
    """
    Reads a CSV file and returns a list of lists, where each inner list represents a row.
    Assumes the file is comma-separated.
    """
    with open(file_path, 'r') as file:
        return [list(map(int, line.strip().split(','))) for line in file]


def flatten_csv(file_path):
    """
    Reads a CSV file and flattens all rows into a single list of strings.
    """
    with open(file_path, 'r') as file:
        return [item for line in file for item in line.strip().split(',')]


def _classify_and_count_ir(item, intergen, counts):
    """
    NEW (patch, replaces classify_intergenic_type + parse_and_classify_adjacencies).

    Recursively walks an operation-details structure (the same kind of nested
    tuple structure Biological_Constraints._annotate_recursive() walks) and,
    for every genuine (extremity, extremity) adjacency pair found, looks up
    that locus's sampled orientation via `intergen` (the same Constraints
    instance used during the search, so this is guaranteed consistent with
    how operations were actually weighted) and classifies it divergent /
    convergent / tandem, incrementing the matching key in `counts`.

    This replaces THREE bugs across two revisions (see module docstring,
    patch note 1, and Biological_Constraints.py's ORIENTATION_PRIOR
    docstring):
    (a) the old `all(isinstance(x, int) for x in item)` gate, which
        incidentally filtered out most real adjacency pairs based on which
        extremity (integer "head" vs half-integer "tail") happened to land
        where;
    (b) the sign check on already-unsigned extremity values, which made
        every classification that DID get through unconditionally 'Tandem';
    (c) (orientation-prior revision) even after (a) and (b) were fixed, this
        function was still calling intergen._lookup_strand()/
        classify_orientation(), which derive orientation from Mauve
        block-sign -- not a valid signal for individual-gene intergenic
        orientation (see Biological_Constraints.py's ORIENTATION_PRIOR
        docstring), and for this specific genome pair, deterministically
        forced every classification back to 'tandem' regardless of (a)/(b)
        being fixed, because the target genome has no negative-signed blocks
        anywhere. This function now calls intergen.get_or_sample_intergenic()
        instead, which retrieves the SAME literature-grounded-prior-sampled
        (orientation, length) already used for weighting this exact locus
        (memoized, so this call does not resample -- it reads the cache
        populated during the search).

    Parameters:
    - item: a value from an operation-details tuple (may be a nested tuple, a
      bare extremity number, or (in principle) a string; only genuine
      (number, number) pairs are classified).
    - intergen: the Constraints instance used for this run (provides
      get_or_sample_intergenic()).
    - counts: a dict with keys 'divergent', 'convergent', 'tandem' -- updated
      in place.
    """
    if isinstance(item, tuple) and len(item) == 2 and all(
        isinstance(x, (int, float)) for x in item
    ):
        orientation, _length_bp = intergen.get_or_sample_intergenic(item[0], item[1])
        counts[orientation] += 1
    elif isinstance(item, tuple):
        for sub_item in item:
            _classify_and_count_ir(sub_item, intergen, counts)
    # else: bare telomere number, string, or other leaf -- nothing to classify.


def _run_core(genomeA, genomeB, weight_ratios, fragments, output_file, seed,
              anchor_orientation='convergent', max_paths=None, max_solutions_to_print=100,
              block_lengths=None, constraints_enabled=True):
    """
    NEW (patch): the actual computation previously inlined in run(), factored
    out so it can be called once for a normal single run, or in a loop (once
    per seed) for run_stability_check() below, without duplicating ~150 lines
    of logic.

    Parameters:
    - genomeA, genomeB: source/target genomes (already read from file).
    - weight_ratios: as read from the ratios file (list of lists; only
      weight_ratios[0] is used, matching original behaviour).
    - fragments: flattened list of foreign-DNA fragment strings.
    - output_file: path to write the full, verbose, per-solution report to
      (same format as the original script's single-run output).
    - seed: PATCH (new). Passed straight through to Constraints(..., seed=seed)
      -- None for a non-reproducible run, or an int for a reproducible one.
    - anchor_orientation: passed straight through to Constraints(...); kept as
      a parameter here (rather than hardcoded) so it stays easy to keep in
      sync with the manuscript Methods text if you change it.
    - max_paths: PATCH (new, critical for large genomes -- see module
      docstring "critical fix" note above the streaming loop). If None
      (default), all_shortest_paths() is enumerated exhaustively -- for a
      genome pair with many tied-weight paths this can mean hours of runtime
      even after the memory fix below. If set to an integer, enumeration
      stops after that many paths are found (via itertools.islice), and the
      output explicitly reports the count as capped, not exhaustive. Strongly
      recommended for any genome pair where you don't already know the tie
      count is small.
    - max_solutions_to_print: PATCH (new). Caps how many individual paths get
      a full, decoded, genome-by-genome breakdown written to the "Solutions:"
      section of the output file. Every path (up to max_paths, or all of them
      if max_paths is None) still contributes to the summary statistics
      (num_solutions, edit_distance, event composition, IR-type composition)
      regardless of this cap -- only the verbose per-path text dump is
      limited, since writing millions of full genome dumps to a text file is
      not usable output even when memory/runtime allow generating it.

    Returns: a dict of the same key summary statistics printed to
    output_file, for use by run_stability_check()'s cross-seed comparison
    (avoids having to re-parse the text output file). Includes 'exhaustive'
    (bool) so callers know whether num_solutions is a true total or a capped
    sample.
    """
    stdoutOrigin = sys.stdout
    try:
        sys.stdout = open(output_file, 'w')
        # PATCH: seed the module-level RNG used for the illustrative foreign-DNA
        # insertions in the printed solutions, so each seed's report is reproducible.
        if seed is not None:
            random.seed(seed)

        get_adjacencies = Extremities_and_adjacencies()

        adjacencies_genomeA = get_adjacencies.ordered_and_sorted_adjacencies(genomeA)
        adjacencies_genomeB = get_adjacencies.ordered_and_sorted_adjacencies(genomeB)

        # Create start and target node
        start_node = Node(adjacencies_genomeA)
        target_node = Node(adjacencies_genomeB)

        hash_table = {}
        hash_key_start = hash(str(start_node.state))
        hash_key_target = hash(str(target_node.state))
        hash_table.update({hash_key_start: start_node})
        hash_table.update({hash_key_target: target_node})

        max_number = max(weight_ratios[0])
        weights = []
        for element in weight_ratios[0]:
            if element == 0:
                weights.append(max_number ** 2)  # PATCH: was XOR (^), not a power
            else:
                weights.append(max_number / element)

        # PATCH: build ONE seeded Constraints instance up front, and pass it
        # into build_hash_table() so (a) this run is reproducible when a seed
        # is given, and (b) the SAME instance's strand maps / orientation
        # logic can be reused below for IR-type reporting (patch note 1),
        # instead of a second, independently-broken copy of the same logic.
        intergen = Constraints(genomeB, genomeA, anchor_orientation=anchor_orientation, seed=seed,
                               block_lengths=block_lengths, constraints_enabled=constraints_enabled)

        Path_network.build_hash_table(start_node, hash_table, adjacencies_genomeB, weights,
                                       genomeB, genomeA, intergen)

        network = Path_network.build_network(hash_table)

        # PATCH: attach each edge's event count (transposition excision 'trp0'
        # = 0, re-insertion 'trp1' = 1, 'trp2' = 2, every other operation = 1;
        # the same convention as the edit-distance formula below) and compute
        # the minimum possible number of events (parsimony distance), which
        # is deterministic and independent of the stochastic weighting.
        _EVENTS = {'trp0': 0, 'trp1': 1, 'trp2': 2}
        for u, v, data in network.edges(data=True):
            op_type = u.children_operations[data['op_index']][1]
            data['events'] = _EVENTS.get(op_type, 1)
        from networkx import shortest_path_length
        min_events = shortest_path_length(network, start_node, target_node, weight='events')

        # PATCH (critical fix -- this is what was causing "Killed"/OOM):
        # the previous version did
        #     shortest_paths = list(all_shortest_paths(...))
        # which fully materializes EVERY tied-for-shortest path in memory at
        # once (192,809,760 of them, in the run that triggered this patch)
        # before doing anything else, then iterated that list TWICE, building
        # a full decoded-genome dump (Paths_state) AND a second, unused,
        # duplicate structure (Paths_state_weight -- built but never actually
        # read anywhere downstream in the original script; removed here) for
        # every single one of those paths. That is what exhausts memory: it
        # is not a leak, it is genuinely too much data to hold at once.
        #
        # Root cause (see accompanying discussion): the weighting scheme
        # currently assigns each operation one of only a few discrete weight
        # values (a binary anchor/standard switch), so enormous numbers of
        # structurally different operation sequences tie for minimum total
        # path weight. all_shortest_paths() finds EVERY such tie. Continuous
        # weighting would likely shrink this number by orders of magnitude on
        # its own; that is a separate, deeper fix (see intergenic_weight()
        # discussion) from the memory fix below.
        #
        # FIX: stream through the generator ONCE, accumulating summary
        # statistics (event counts, IR-type counts, edit distance) for EVERY
        # path without ever holding more than one path in memory at a time,
        # and keep a full decoded-genome dump (for the "Solutions:" section
        # of the output file) for only the first `max_solutions_to_print`
        # paths -- writing a full genome-by-genome breakdown of 192 million
        # paths to a text file would not be usable even if memory allowed it.
        #
        # `max_paths`, if set, additionally BOUNDS total enumeration (via
        # itertools.islice on the generator) so the run terminates in bounded
        # time instead of potentially running for hours/days against a
        # 192-million-path tie set. When set, num_solutions/edit_distance/etc.
        # describe only the first `max_paths` ties found, NOT an exhaustive
        # count -- this is reported explicitly in the output so the number is
        # never silently misrepresented as exhaustive when it isn't.
        paths_iterator = all_shortest_paths(network, start_node, target_node, weight='weight')
        if max_paths is not None:
            paths_iterator = itertools.islice(paths_iterator, max_paths)

        tot_b_trl = tot_u_trl = tot_inv = tot_trp0 = tot_trp1 = tot_trp2 = tot_fus = tot_fis = tot_ins = tot_dele = tot_dup = 0
        ir_counts_total = {'divergent': 0, 'convergent': 0, 'tandem': 0}
        Paths_state = []
        distinct_solutions = {}
        distinct_representatives = []  # one entry per distinct solution (see below)
        _key_index = {}
        num_solutions_counted = 0
        exhaustive = (max_paths is None)

        progress = tqdm(paths_iterator, desc="Streaming shortest paths", bar_format=bar_format, ascii='-*',
                         total=max_paths)
        for path in progress:
            num_solutions_counted += 1

            path_ir_counts = {'divergent': 0, 'convergent': 0, 'tandem': 0}
            path_ops_key = []
            operation_counters = {
                'b_trl': 0, 'u_trl': 0, 'inv': 0, 'trp0': 0, 'trp1': 0, 'trp2': 0,
                'fus': 0, 'fis': 0, 'ins': 0, 'dele': 0, 'dup': 0
            }

            # PATCH: only build the full decoded-genome path_state (needed for
            # the "Solutions:" text dump) for the first max_solutions_to_print
            # paths -- this is the expensive, memory-hungry part per path.
            keep_full_state = num_solutions_counted <= max_solutions_to_print
            path_state = [] if keep_full_state else None

            for i in range(len(path)):
                current = path[i]
                if i == 0:
                    operation_type = 'none, this is the source genome'
                    operation = 'None'
                else:
                    # PATCH: use the operation actually stored on the edge (the
                    # cheapest one when several operations reach the same child),
                    # not the first matching child in the list.
                    x = network[path[i - 1]][current]['op_index']
                    operation_type = path[i - 1].children_operations[x][1]
                    operation_details = path[i - 1].children_operations[x][0]

                    if operation_type in operation_counters:
                        operation_counters[operation_type] += 1

                    # PATCH: real orientation classification via the shared,
                    # already-fixed Constraints instance (see
                    # _classify_and_count_ir() docstring, module docstring
                    # patch note 1) instead of the old buggy standalone
                    # classify_intergenic_type()/parse_and_classify_adjacencies().
                    # PATCH: count only the adjacencies this operation BREAKS
                    # (its breakpoints), not the new adjacencies it forms.
                    for _site in Constraints.cut_sites(operation_details):
                        if Constraints._is_extremity_pair(_site):
                            _classify_and_count_ir(_site, intergen, ir_counts_total)
                            _classify_and_count_ir(_site, intergen, path_ir_counts)
                    path_ops_key.append(repr((operation_type, operation_details)))

                    operation = operation_details

                if keep_full_state:
                    adjacencies = current.state
                    genome = get_adjacencies.find_genome(adjacencies)
                    path_state.append((genome, (operation_type, operation)))

            if keep_full_state:
                Paths_state.append(path_state)

            # PATCH: paths that apply the SAME set of operations in a different
            # order are one evolutionary scenario, not several. Record each
            # distinct operation multiset once.
            _key = tuple(sorted(path_ops_key))
            if _key not in distinct_solutions:
                distinct_solutions[_key] = (dict(operation_counters), dict(path_ir_counts))
                # Representative ordering of this distinct solution (first one
                # found), kept for plotting: operation list + decoded genomes.
                _rep_ops, _rep_genomes = [], []
                for _i, _node in enumerate(path):
                    _rep_genomes.append(get_adjacencies.find_genome(_node.state))
                    if _i > 0:
                        _x = network[path[_i - 1]][_node]['op_index']
                        _rep_ops.append((path[_i - 1].children_operations[_x][1],
                                         repr(path[_i - 1].children_operations[_x][0])))
                distinct_representatives.append({'counts': dict(operation_counters),
                                                 'ir': dict(path_ir_counts),
                                                 'ops': _rep_ops, 'genomes': _rep_genomes,
                                                 'n_orderings': 0})
                _key_index[_key] = len(distinct_representatives) - 1
            distinct_representatives[_key_index[_key]]['n_orderings'] += 1
            tot_b_trl += operation_counters['b_trl']
            tot_u_trl += operation_counters['u_trl']
            tot_inv += operation_counters['inv']
            tot_trp0 += operation_counters['trp0']
            tot_trp1 += operation_counters['trp1']
            tot_trp2 += operation_counters['trp2']
            tot_fus += operation_counters['fus']
            tot_fis += operation_counters['fis']
            tot_ins += operation_counters['ins']
            tot_dele += operation_counters['dele']
            tot_dup += operation_counters['dup']

        num_solutions = num_solutions_counted if num_solutions_counted > 0 else 1

        edit_distance = (
            float(tot_inv / num_solutions) + float(tot_trp1 / num_solutions)
            + float(2 * (tot_trp2 / num_solutions)) + float(tot_b_trl / num_solutions)
            + float(tot_u_trl / num_solutions) + float(tot_fis / num_solutions)
            + float(tot_fus / num_solutions) + float(tot_ins / num_solutions)
            + float(tot_dele / num_solutions) + float(tot_dup / num_solutions)
        )
        # PATCH: fixed. The formula previously counted tot_trp1 three times
        # (`trp1 + 2*trp1`) and never counted tot_trp2. A transposition is an
        # excision (trp0, 0 events) plus a re-insertion: trp1 (weight 0.5,
        # 1 event) or trp2 (weight 1.5, 2 events), matching the edge weights
        # 0.5 + 0.5 = 1 and 0.5 + 1.5 = 2 in Path_network.

        def _events(c):
            return (c['inv'] + c['trp1'] + 2 * c['trp2'] + c['b_trl'] + c['u_trl'] + c['fis']
                    + c['fus'] + c['ins'] + c['dele'] + c['dup'])
        num_distinct = len(distinct_solutions)
        _d = list(distinct_solutions.values())
        edit_distance_distinct = (sum(_events(c) for c, _ in _d) / num_distinct) if num_distinct else 0.0
        ir_distinct = {k: (sum(ir[k] for _, ir in _d) / num_distinct if num_distinct else 0.0)
                       for k in ('divergent', 'convergent', 'tandem')}
        _sm = [e['spatial_multiplier'] for e in intergen.sampled_orientations_log if 'spatial_multiplier' in e]
        spatial_varied = len({round(x, 6) for x in _sm}) if _sm else 0

        print('*****************************************************************************************Genome Evolution Analysis*******************************************************************************')
        print('\n')
        print('Source Genome: ', genomeA)
        print('Target Genome: ', genomeB)
        print('Seed: ', seed)
        print('\n')
        if exhaustive:
            print('Number of most likely biological paths (solutions), EXHAUSTIVE count: ', num_solutions_counted)
        else:
            print('Number of most likely biological paths (solutions), CAPPED at max_paths=', max_paths,
                  ' -- this is NOT an exhaustive count, search stopped early: ', num_solutions_counted)
        print('\n')
        print('Number of DISTINCT solutions (orderings of the same operations collapsed): ', num_distinct)
        print('Minimum possible number of events (parsimony distance): ', min_events)
        print('Average number of evolutionary events per solution (Edit Distance): ', edit_distance)
        print('Average number of events per DISTINCT solution: ', edit_distance_distinct)
        print('Distinct Hi-C spatial multiplier values used during the search: ', spatial_varied)
        print('\n')
        print('Average number of each event per solution:')
        print('Inversions: ', float(tot_inv / num_solutions), 'Transpositions_type 1: ',
              float(tot_trp1 / num_solutions), '  Transpositions_type 2: ', float(tot_trp2 / num_solutions),
              '  Balanced translocations: ', float(tot_b_trl / num_solutions), '  Unbalanced translocations: ',
              float(tot_u_trl / num_solutions), '  Fusions: ', float(tot_fus / num_solutions), '  Fissions: ',
              float(tot_fis / num_solutions),
              'Insertions: ', float(tot_ins / num_solutions), 'Deletions: ', float(tot_dele / num_solutions),
              'Duplications: ', float(tot_dup / num_solutions))

        print('\n')
        print('Rearrangement Breakpoints by Intergenic Region Type (Average per Solution):')
        pct_divergent_per_solution = float(ir_counts_total['divergent'] / num_solutions)
        pct_convergent_per_solution = float(ir_counts_total['convergent'] / num_solutions)
        pct_tandem_per_solution = float(ir_counts_total['tandem'] / num_solutions)
        print('Divergent (<- ->): ', pct_divergent_per_solution,
              '  Convergent (-> <-): ', pct_convergent_per_solution,
              '  Tandem (-> -> / <- <-): ', pct_tandem_per_solution)

        print('\n\n')
        if exhaustive:
            print('Solutions: (showing full genome-by-genome breakdown for the first ',
                  min(max_solutions_to_print, num_solutions_counted), ' of ', num_solutions_counted,
                  ' total solutions; summary statistics above reflect all of them)')
        else:
            print('Solutions: (showing full genome-by-genome breakdown for the first ',
                  min(max_solutions_to_print, num_solutions_counted),
                  ' of the first ', num_solutions_counted, ' solutions found before the max_paths=',
                  max_paths, ' cap was reached -- NOT exhaustive; summary statistics above reflect only '
                  'these ', num_solutions_counted, ' capped solutions)')
        path_counter = 1
        for path in Paths_state:
            print('\n')
            print('#Solution number ', path_counter)

            inserted_fragment = None
            chosen_chromosome_index = None
            inserted_fragments = []
            chosen_chromosome_indices = []

            for genome in path:
                new_genome = genome[0]
                operation = genome[1]

                valid_chromosomes = [chrom for chrom in new_genome if isinstance(chrom, list)]

                if valid_chromosomes:

                    if inserted_fragment is None:
                        num_fragments_to_insert = random.randint(1, 3)  # change number of FDNA fragments here
                        num_fragments_to_insert = min(num_fragments_to_insert, len(valid_chromosomes))

                        inserted_fragments = []
                        chosen_chromosome_indices = random.sample(range(len(valid_chromosomes)), num_fragments_to_insert)

                        for i in range(num_fragments_to_insert):
                            chosen_chromosome_index = chosen_chromosome_indices[i]
                            chosen_chromosome = valid_chromosomes[chosen_chromosome_index]
                            fragment = random.choice(fragments)

                            while fragment in inserted_fragments:
                                fragment = random.choice(fragments)

                            inserted_fragments.append(fragment)
                            position = random.randint(0, len(chosen_chromosome) - 1)
                            chosen_chromosome.insert(position, fragment)
                            new_genome[chosen_chromosome_index] = chosen_chromosome

                        inserted_fragment = inserted_fragments

                    for i, chosen_chromosome_index in enumerate(chosen_chromosome_indices):
                        if 0 <= chosen_chromosome_index < len(valid_chromosomes) and 0 <= chosen_chromosome_index < len(new_genome):
                            chosen_chromosome = valid_chromosomes[chosen_chromosome_index]
                            fragment = inserted_fragments[i]
                            if fragment not in chosen_chromosome:
                                position = random.randint(0, len(chosen_chromosome))
                                chosen_chromosome.insert(position, fragment)
                            new_genome[chosen_chromosome_index] = chosen_chromosome
                else:
                    print("No valid chromosomes available.")

                new_genome = tuple(new_genome) if isinstance(new_genome, tuple) else new_genome

                print(f"({new_genome}, {operation})")
            path_counter += 1

        print('\n\n')
        print('****************************************************************************************End of Analysis****************************************************************************************')
        print('*** ins = insertion, dele = deletion, dup = duplication, inv = inversion, fis = fission, fus = fusion, u_trl = unbalance translocation, b_trl = balance translocation, trp = transposition ***')

    finally:
        sys.stdout.close()
        sys.stdout = stdoutOrigin

    return {
        "seed": seed,
        "exhaustive": exhaustive,
        "max_paths": max_paths,
        "num_solutions": num_solutions,
        "edit_distance": edit_distance,
        "num_distinct_solutions": num_distinct,
        "edit_distance_distinct": edit_distance_distinct,
        "min_events": min_events,
        "ir_distinct": ir_distinct,
        "spatial_multiplier_distinct_values": spatial_varied,
        "tot_inv": tot_inv, "tot_trp1": tot_trp1, "tot_trp2": tot_trp2,
        "tot_b_trl": tot_b_trl, "tot_u_trl": tot_u_trl,
        "tot_fus": tot_fus, "tot_fis": tot_fis,
        "tot_ins": tot_ins, "tot_dele": tot_dele, "tot_dup": tot_dup,
        "pct_divergent_per_solution": pct_divergent_per_solution,
        "pct_convergent_per_solution": pct_convergent_per_solution,
        "pct_tandem_per_solution": pct_tandem_per_solution,
        "ir_counts_total": dict(ir_counts_total),
        "distinct_solutions": distinct_representatives,
    }


def _load_block_lengths(path):
    """
    PATCH (new). Optional real per-block lengths: a CSV/TSV with lines
    'block_id,length_bp' (e.g. produced by mauve_lcb_lengths.py). Returns
    {block_id: length_bp} or None.
    """
    if not path:
        return None
    lengths = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [p for p in line.replace('\t', ',').split(',') if p.strip()]
            try:
                lengths[int(parts[0])] = float(parts[1])
            except (ValueError, IndexError):
                continue  # header or malformed line
    return lengths


def _load_inputs(args):
    """
    Reads genomeA/genomeB/weight_ratios/fragments from the paths supplied on
    the command line (-s, -t, -r, -f), plus optional block lengths (-block_lengths).
    """
    genomeA = read_csv(args.source_genome)
    genomeB = read_csv(args.target_genome)
    weight_ratios = read_csv(args.ratios)
    fragments = flatten_csv(args.fDNA)
    block_lengths = _load_block_lengths(getattr(args, 'block_lengths', None))
    return genomeA, genomeB, weight_ratios, fragments, block_lengths


def _core_kwargs(args, block_lengths):
    return dict(max_paths=getattr(args, 'max_paths', None),
                max_solutions_to_print=getattr(args, 'max_solutions_to_print', 100),
                block_lengths=block_lengths,
                constraints_enabled=not getattr(args, 'no_constraints', False))


def run(args):
    """Single run; writes the full report to args.output_file."""
    genomeA, genomeB, weight_ratios, fragments, block_lengths = _load_inputs(args)
    _run_core(genomeA, genomeB, weight_ratios, fragments, args.output_file,
              getattr(args, 'seed', None), **_core_kwargs(args, block_lengths))


def _stability_worker(job):
    genomeA, genomeB, weight_ratios, fragments, out, seed, kwargs = job
    t_start = time.time()
    stats = _run_core(genomeA, genomeB, weight_ratios, fragments, out, seed, **kwargs)
    stats['runtime_s'] = time.time() - t_start
    return stats


def _quantiles(vals):
    v = sorted(vals)
    def q(p):
        k = (len(v) - 1) * p
        f = int(k)
        c = min(f + 1, len(v) - 1)
        return v[f] + (v[c] - v[f]) * (k - f)
    return q(0.25), q(0.5), q(0.75)


def run_stability_check(args):
    """
    Runs the full pipeline once per seed (0 .. N-1), optionally in parallel
    (-workers), writing '{output}.seed{k}.txt' per seed and a cross-seed
    summary '{output}.stability_summary.txt'.

    PATCH: the summary now reports DISTINCT solutions (orderings of the same
    operations collapsed), the parsimony distance, the corrected edit
    distance, and median/IQR alongside mean/SD, since the raw path count is
    heavy-tailed.
    """
    from multiprocessing import Pool
    genomeA, genomeB, weight_ratios, fragments, block_lengths = _load_inputs(args)
    n_seeds = args.stability_seeds
    base, ext = os.path.splitext(args.output_file)
    ext = ext or '.txt'
    kwargs = _core_kwargs(args, block_lengths)
    jobs = [(genomeA, genomeB, weight_ratios, fragments, f"{base}.seed{seed}{ext}", seed, kwargs)
            for seed in range(n_seeds)]
    workers = max(1, getattr(args, 'workers', 1) or 1)
    print(f"Running stability check across {n_seeds} seeds with {workers} worker(s)...")
    if workers == 1:
        results = [_stability_worker(j) for j in jobs]
    else:
        with Pool(workers) as pool:
            results = list(pool.imap(_stability_worker, jobs))
    results.sort(key=lambda r: r['seed'])

    summary_path = f"{base}.stability_summary{ext}"
    with open(summary_path, 'w') as f:
        def _p(*a):
            line = ' '.join(str(x) for x in a)
            print(line)
            f.write(line + '\n')

        _p("Stability summary across", n_seeds, "seeds")
        _p("Constraints enabled:", kwargs['constraints_enabled'],
           "| Block lengths:", "REAL (supplied)" if block_lengths else "sampled (lognormal, per block, per seed)")
        if results and not results[0]["exhaustive"]:
            _p(f"NOTE: runs were CAPPED at max_paths={results[0]['max_paths']} -- path counts are NOT exhaustive.")
        _p("Source genome:", genomeA)
        _p("Target genome:", genomeB)
        _p("")
        header = (f"{'seed':>5} {'paths':>10} {'distinct':>9} {'min_ev':>7} {'edit_d':>7} {'edit_dd':>8} "
                  f"{'div':>6} {'conv':>6} {'tan':>6} {'spatialV':>8}")
        _p(header)
        _p("-" * len(header))
        for r in results:
            ird = r['ir_distinct']
            _p(f"{r['seed']:>5} {r['num_solutions']:>10} {r['num_distinct_solutions']:>9} {r['min_events']:>7} "
               f"{r['edit_distance']:>7.3f} {r['edit_distance_distinct']:>8.3f} {ird['divergent']:>6.2f} "
               f"{ird['convergent']:>6.2f} {ird['tandem']:>6.2f} {r['spatial_multiplier_distinct_values']:>8}")
        _p("")
        _p("--- Cross-seed statistics ---")

        def summarize(vals, label):
            q1, med, q3 = _quantiles(vals)
            _p(f"{label}: mean={statistics.mean(vals):.4f}, sd={statistics.pstdev(vals):.4f}, "
               f"median={med:.4f}, IQR=({q1:.4f}, {q3:.4f}), range=({min(vals):.4f}, {max(vals):.4f})")

        summarize([r['num_solutions'] for r in results], "Shortest paths (all orderings)")
        summarize([r['num_distinct_solutions'] for r in results], "Distinct solutions")
        summarize([r['min_events'] for r in results], "Parsimony distance (min events)")
        summarize([r['edit_distance'] for r in results], "Edit distance (per path)")
        summarize([r['edit_distance_distinct'] for r in results], "Edit distance (per distinct solution)")
        for k in ('divergent', 'convergent', 'tandem'):
            summarize([r['ir_distinct'][k] for r in results], f"{k.capitalize()} breakpoints/distinct solution")
        tot = [sum(r['ir_distinct'].values()) for r in results]
        for k in ('divergent', 'convergent', 'tandem'):
            fr = [r['ir_distinct'][k] / t for r, t in zip(results, tot) if t > 0]
            if fr:
                summarize(fr, f"{k.capitalize()} fraction of classified breakpoints")
        for n in sorted({100, 200, 300, n_seeds}):
            if n <= n_seeds:
                sub = [r['num_distinct_solutions'] for r in results[:n]]
                q1, med, q3 = _quantiles(sub)
                _p(f"Convergence check, first {n} seeds: distinct solutions median={med:.1f}, "
                   f"IQR=({q1:.1f}, {q3:.1f}), max={max(sub)}")

    print(f"\nPer-seed reports written to {base}.seed0{ext} .. {base}.seed{n_seeds - 1}{ext}")
    print(f"Stability summary written to {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description='A program that outputs all the likely biological pathways that describes the evolution of one genome into another')
    parser.add_argument("-t", help="target genome (synteny blocks)", dest='target_genome', required=True)
    parser.add_argument("-s", help="source genome (synteny blocks)", dest='source_genome', required=True)
    parser.add_argument("-r", help="event weight ratios in the order inversions, transpositions, balanced "
                                   "translocations, unbalanced translocations, fissions, fusions, insertions, "
                                   "deletions, duplications (nine values; six-value legacy files are accepted)",
                        dest='ratios', required=True)
    parser.add_argument("-f", help="foreign DNA fragments", dest="fDNA", required=True)
    parser.add_argument("-o", help="output file", dest='output_file', required=True)
    parser.add_argument("-seed", help="OPTIONAL: integer seed for a reproducible single run.",
                        dest='seed', type=int, default=None)
    parser.add_argument("-stability_seeds", help="OPTIONAL: run seeds 0..N-1 and write a cross-seed summary.",
                        dest='stability_seeds', type=int, default=None)
    parser.add_argument("-workers", help="OPTIONAL (default 1): parallel processes for -stability_seeds.",
                        dest='workers', type=int, default=1)
    parser.add_argument("-block_lengths", help="OPTIONAL: CSV 'block_id,length_bp' with REAL synteny-block "
                                                "lengths (see mauve_lcb_lengths.py). Without it, block lengths "
                                                "are sampled per block from the backbone-fitted lognormal.",
                        dest='block_lengths', default=None)
    parser.add_argument("-no_constraints", help="OPTIONAL: disable the Hi-C and intergenic constraints "
                                                 "(unconstrained baseline for comparison).",
                        dest='no_constraints', action='store_true')
    parser.add_argument("-max_paths", help="OPTIONAL: stop enumerating shortest paths after this many "
                                            "(count is then reported as capped, not exhaustive).",
                        dest='max_paths', type=int, default=None)
    parser.add_argument("-max_solutions_to_print", help="OPTIONAL (default 100): number of paths written "
                                                          "out in full in the 'Solutions:' section.",
                        dest='max_solutions_to_print', type=int, default=100)
    args = parser.parse_args()
    if args.stability_seeds:
        run_stability_check(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
