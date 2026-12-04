"""
Path_network.py

PATCH NOTES (this revision):

1. ROOT-CAUSE FIX -- weights were computed once per NODE, from an arbitrary
   "first" operation, and then reused for EVERY operation at that node.

   The previous build_hash_table() computed a single operation_weights_dict
   per node:

       operation_weights_dict = intergen.intergenic_weight(intergenic_regions, operations_with_intergenic)
       inner_dict = list(operation_weights_dict.values())[0]   # first entry only
       W1 = inner_dict['W1']
       W2 = inner_dict['W2']

   and then reused this single (W1, W2) pair for every operation type applied
   at that node (fission, fusion, inversion, translocation, insertion,
   deletion, duplication -- see the large if/elif chain below), regardless of
   that operation's own flanking genes, orientation, or intergenic length.
   Whatever orientation-aware weight Biological_Constraints.py computed for a
   specific operation was therefore discarded for all but (by chance) the
   first operation processed at each node.

2. SECOND, COMPOUNDING BUG -- the "first operation" wasn't even drawn from
   the current node. operations_intergenic_regions() was called with
   `Node(adjacencies_genomeA)`, where `genomeA` is the ORIGINAL, fixed source
   genome passed unchanged through every level of the recursion (see the
   recursive call at the bottom of the old loop bodies) -- not `node.state`,
   the actual current position in the search tree. This recomputed the same
   legal-operations list, from the same starting genome, at every node,
   independent of tree depth, so beyond the root node the "first operation"
   scored had no necessary relationship to the operation actually being
   applied.

   FIX: build_hash_table() now calls
   `intergen.weight_single_operation(operation)` individually, inside each
   `for operation in operations:` loop, using the SAME operation object that
   `operations = node.get_legal_operations(adjacencies_genomeB)` (or
   `node.get_decircularization_operations(...)`) produced for the CURRENT
   node. This guarantees the weight used for an operation is always computed
   from that operation's own flanking genes/orientation, at the point in the
   tree where it is actually being applied.

3. Constraints(genomeB) is now built ONCE (optionally passed in by the
   caller via the new `intergen` parameter, or constructed once on first
   entry) and threaded through the recursion, instead of being reconstructed
   on every recursive call. This also means the strand maps and loop-weight
   cache in Biological_Constraints.py are built once, not repeatedly.

4. `intergenic_regions = intergen.inter_generator(adjacencies_genomeB)` and
   the bulk `operations_intergenic_regions(...)` / `intergenic_weight(...)`
   calls have been removed from build_hash_table() entirely -- they are no
   longer needed now that weighting happens per-operation via
   weight_single_operation(), which samples its own fresh, orientation-
   correct intergenic length internally.

IMPORTANT: these changes only fix WHICH weight is used for WHICH operation.
They do not change the overall shape of the cost model (the same op_type ->
weights[i] multipliers as before are preserved). If you re-run pathway
reconstruction with this patch, expect different (and more biologically
defensible) numeric results than previous runs, because every operation now
gets its own real weight instead of inheriting an arbitrary neighbour's.
"""

from Path_node import Node
from networkx import DiGraph
from Genome_extremities_and_adjacencies import Extremities_and_adjacencies
from Biological_Constraints import Constraints


get_adjacencies = Extremities_and_adjacencies()


def _w(weights, index, legacy_index):
    """
    PATCH: insertions/deletions/duplications previously reused the fusion,
    unbalanced-translocation and fission weights (indices 5, 3, 4). When the
    weight-ratio file supplies all nine values (inversions, transpositions,
    balanced translocations, unbalanced translocations, fissions, fusions,
    insertions, deletions, duplications), use the event's own weight; fall
    back to the legacy index for six-value files.
    """
    return weights[index] if len(weights) > index else weights[legacy_index]


def build_hash_table(current_node, hash_table, adjacencies_genomeB, weights, genomeB, genomeA, intergen=None):
    '''
    Builds a hash table representing the state space of "Genolve".
    The algorithm explores possible operations on a given node and recursively builds
    the state space tree while updating the hash table to avoid redundant computations.

    @param current_node The current node in the state space tree.
    @param hash_table The hash table used to store previously visited states.
    @param adjacencies_genomeB The adjacency information for Genome B.
    @param weights The weights used to calculate operation weights.
    @param genomeB The (fixed) target genome.
    @param genomeA The (fixed) source genome.
    @param intergen PATCH (new, optional): a pre-built Biological_Constraints.Constraints
        instance, shared across the whole recursion so strand maps and loop
        weights are computed once rather than rebuilt at every node. If not
        supplied (e.g., by an existing external call site not yet updated),
        one is constructed here on first entry and threaded through the
        recursive calls below.
    '''
    node = current_node

    # PATCH: build (or reuse) ONE Constraints instance per top-level call,
    # instead of a fresh `Constraints(genomeB)` at every node. Passing both
    # genomeA and genomeB lets orientation be resolved correctly for genes
    # whose strand is consistent between the two genomes, and flags (via
    # intergen.orientation_conflicts, printed once at construction) any genes
    # that differ in strand between source and target -- see
    # Biological_Constraints.Constraints.__init__ docstring for the caveat
    # this implies for those specific genes.
    if intergen is None:
        intergen = Constraints(genomeB, genomeA)

    if node.join_adjacency != 0:

        operations = node.get_decircularization_operations(adjacencies_genomeB)

        for operation in operations:

            child_state = node.take_action(operation)[0]
            check_hash_table = check_hash_key(child_state,
                                            hash_table)

            # PATCH: compute this operation's own orientation-aware weight,
            # right here, from the operation actually being scored -- instead
            # of reusing a single W1 value computed once per node from an
            # unrelated "first" operation (see module docstring, patch #1).
            op_weights = intergen.weight_single_operation(operation, node.state)
            W1 = op_weights['W1']

            if node.join_adjacency in operation[0]:
                operation_type = 'trp1'
                operation_weight = 0.5 * W1 * weights[1]



            else:
                operation_type = 'trp2'
                operation_weight = 1.5 * W1 * weights[1]


            if check_hash_table[0]:

                child = check_hash_table[1]
                node.children.append(child)
                node.children_weights.append(operation_weight)
                node.children_operations.append((operation, operation_type))

            else:
                child = Node(child_state)
                child.join_adjacency=0
                hash_key = hash(str(child.state))
                hash_table.update({hash_key: child})
                node.children.append(child)
                node.children_weights.append(operation_weight)
                node.children_operations.append((operation, operation_type))

                build_hash_table(child, hash_table, adjacencies_genomeB, weights, genomeB, genomeA, intergen)


    else:

        operations = node.get_legal_operations(adjacencies_genomeB)

        for operation in operations:

            operation_result = node.take_action(operation)
            child_state = operation_result[0]
            op_type = operation_result[1]

            # PATCH: as above -- compute W1/W2 for THIS operation, from THIS
            # operation's own flanking genes/orientation, right where it is
            # being scored (previously these came from a single node-level
            # value taken from an arbitrary, usually-unrelated operation).
            op_weights = intergen.weight_single_operation(operation, node.state)
            W1 = op_weights['W1']
            W2 = op_weights['W2']

            check_hash_table = check_hash_key(child_state, hash_table)

            if check_hash_table[0]:
                child = check_hash_table[1]
                node.children.append(child)

                child.find_chromosomes(child.state)

                if child.circular_chromosomes:
                    node.children_weights.append(0.5 * W1 * weights[1])
                    node.children_operations.append((operation, 'trp0'))

                    if isinstance(operation[-1][0], tuple) and isinstance(operation[-1][1], tuple):

                        for adjacency in operation[-1]:
                            if adjacency in child.circular_chromosomes[0]:
                                child.join_adjacency = adjacency


                    elif isinstance(operation[-1][0], tuple):
                        if operation[-1][0] in child.circular_chromosomes[0]:
                            child.join_adjacency = operation[-1][0]
                        else:
                            print('error')

                    elif isinstance(operation[-1][1], tuple):
                        if operation[-1][1] in child.circular_chromosomes[0]:
                            child.join_adjacency = operation[-1][1]
                        else:
                            print('error')

                    else:

                        if operation[-1] in child.circular_chromosomes[0]:

                            child.join_adjacency = operation[-1]
                        else:
                            print('error')

                else:
                    child.join_adjacency = 0
                    if op_type == 'fis':
                        operation_type = op_type
                        op_weight = W2 * weights[4]


                    elif op_type == 'fus':
                        operation_type = op_type
                        op_weight = W2 * weights[5]


                    elif op_type == 'u_trl':
                        operation_type = op_type
                        op_weight = W2 * weights[3]



                    elif op_type == 'b_trl':
                        operation_type = op_type
                        op_weight = W2 * weights[2]



                    elif op_type == 'inv':
                        operation_type = op_type
                        op_weight = W2 * weights[0]


                    elif op_type == 'ins':
                        operation_type = op_type
                        op_weight = 0.15 * W2 * _w(weights, 6, 5)


                    elif op_type == 'dup':
                        operation_type = op_type
                        op_weight = 0.3 * W2 * _w(weights, 8, 4)


                    elif op_type == 'dele':
                        operation_type = op_type
                        op_weight = 0.05 * W2 * _w(weights, 7, 3)


                    else:
                        print('You have got a problem, the op type is: ', op_type, '')

                    node.children_weights.append(op_weight)
                    node.children_operations.append((operation, operation_type))


            else:  # if the child is not in the hash table
                child = Node(child_state)
                child.find_chromosomes(child.state)

                if child.circular_chromosomes:  # if a circular chromosome has been created:

                    if isinstance(operation[-1][0], tuple) and isinstance(operation[-1][1], tuple):

                        for adjacency in operation[-1]:
                            if adjacency in child.circular_chromosomes[0]:
                                child.join_adjacency = adjacency


                    elif isinstance(operation[-1][0], tuple):
                        if operation[-1][0] in child.circular_chromosomes[0]:
                            child.join_adjacency = operation[-1][0]
                        else:
                            print('error')

                    elif isinstance(operation[-1][1], tuple):
                        if operation[-1][1] in child.circular_chromosomes[0]:
                            child.join_adjacency = operation[-1][1]
                        else:
                            print('error')

                    else:
                        if operation[-1] in child.circular_chromosomes[0]:
                            #child.join_adjacency = operation[-1][0]
                            child.join_adjacency = operation[-1]
                        else:
                            print('error')

                    hash_key = hash(str(child.state))
                    hash_table.update({hash_key: child})
                    node.children.append(child)
                    node.children_operations.append((operation, 'trp0'))
                    # PATCH: include W1, matching the already-visited-child branch above
                    # (previously the same transition's weight depended on visit order).
                    node.children_weights.append(0.5 * W1 * weights[1])


                    build_hash_table(child, hash_table, adjacencies_genomeB, weights, genomeB, genomeA, intergen)


                else:
                    child.join_adjacency = 0
                    hash_key = hash(str(child.state))
                    hash_table.update({hash_key: child})
                    node.children.append(child)

                    if op_type == 'fis':
                        operation_type = op_type
                        op_weight = W2 * weights[4]



                    elif op_type == 'fus':
                        operation_type = op_type
                        op_weight = W2 * weights[5]


                    elif op_type == 'u_trl':
                        operation_type = op_type
                        op_weight = W2 * weights[3]


                    elif op_type == 'inv':
                        operation_type = op_type
                        op_weight = W2 * weights[0]


                    elif op_type == 'b_trl':
                        operation_type = op_type
                        op_weight = W2 * weights[2]


                    elif op_type == 'ins':
                        operation_type = op_type
                        op_weight = 0.15 * W2 * _w(weights, 6, 5)



                    elif op_type == 'dup':
                        operation_type = op_type
                        op_weight = 0.3 * W2 * _w(weights, 8, 4)


                    elif op_type == 'dele':
                        operation_type = op_type
                        op_weight = 0.05 * W2 * _w(weights, 7, 3)




                    else:
                        print("There's a problem at the .find_op_type node function")
                        print('You have got a problem, the op_type is: ', op_type, '')

                    node.children_weights.append(op_weight)
                    node.children_operations.append((operation, operation_type))

                    build_hash_table(child, hash_table, adjacencies_genomeB, weights, genomeB, genomeA, intergen)

def check_hash_key(child_state, hash_table):
    """
    Checks if a given hash key for a child state exists in the provided hash table.

    Parameters:
    - child_state (any): The child state for which the hash key needs to be checked.
    - hash_table (dict): The hash table to check for the existence of the hash key.

    Returns:
    - tuple: A tuple containing a boolean value indicating whether the key exists in the hash table
            and the corresponding value if the key exists, otherwise None.

    Example:
    >>> state = [1, 2, 3]
    >>> table = {123: 'value'}
    >>> check_hash_key(state, table)
    (True, 'value')
    """
    key = hash(str(child_state))
    if key in hash_table.keys():
        return True, hash_table.get(key)
    return False, None


WEIGHT_SCALE = 10**6


def build_network(hash_table):
    """
    Builds a directed graph network based on a given hash table.

    This function takes a hash table as input and constructs a directed graph (DiGraph) network. It extracts unique nodes and their children from the hash table, creating nodes in the network for each unique value. Weighted edges are added to represent the relationships between nodes and their children.

    Parameters:
        hash_table (dict): A hash table containing nodes and their children with associated weights.

    Returns:
        networkx.DiGraph: A directed graph representing the relationships between nodes and their children.
    """

    # PATCH: (1) a DiGraph keeps only ONE edge per (parent, child); when two
    # different operations lead to the same child, add_weighted_edges_from()
    # silently kept the LAST weight, while path decoding used the FIRST
    # operation. We now keep the CHEAPEST operation and record its index.
    # (2) all_shortest_paths() tests path totals for EXACT equality, so float
    # weights summed in different orders could randomly split genuinely tied
    # pathways. Weights are stored as integers (WEIGHT_SCALE units) so sums are
    # exact; 'weight_float' keeps the original value.
    network = DiGraph()
    seen = set()
    for node in hash_table.values():
        if id(node) in seen:
            continue
        seen.add(id(node))
        network.add_node(node)
        best = {}
        for i, (child, w) in enumerate(zip(node.children, node.children_weights)):
            if id(child) not in best or w < best[id(child)][1]:
                best[id(child)] = (child, w, i)
        for child, w, i in best.values():
            network.add_edge(node, child, weight=int(round(w * WEIGHT_SCALE)),
                             weight_float=w, op_index=i)
    return network
