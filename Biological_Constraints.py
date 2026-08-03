import random
import numpy as np
from Path_node import Node


class Constraints:
    def __init__(self, genomeB):
        self.genome = genomeB
        self.loop_weights = []

    def longest_chromosome_genes(self):
        """
        Calculates the length (number of genes) of the longest chromosome in the genome.

        @return: The number of genes in the longest chromosome.
        @rtype: int
        """
        longest_chromosome_length = 0
        for chromosome in self.genome:
            chromosome_length = len(chromosome)
            if chromosome_length > longest_chromosome_length:
                longest_chromosome_length = chromosome_length
        return longest_chromosome_length

    def calculate_loop_size(self):
        """
        Calculates loop distances (in base pairs) for genes along the longest chromosome.
        
        Uses the median coding gene length in S. cerevisiae (~1,400 bp) to convert 
        gene index distances into physical genomic separations.

        @return: List of physical loop distances in base pairs.
        @rtype: list of int
        """
        distances_bp = []
        num_genes = self.longest_chromosome_genes()
        if num_genes == 0:
            return distances_bp
        
        # S. cerevisiae median gene length ~1.4 kb
        avg_gene_length_bp = 1400  
        for gene_index in range(1, num_genes + 1):
            distances_bp.append(gene_index * avg_gene_length_bp)

        return distances_bp

    def calculate_average_angle(self, sizes):
        """
        Calculates the average angle for each size provided.

        Args:
            sizes (list): A list of sizes or distances.

        Returns:
            list: A list of average angles.
        """
        num_genes = self.longest_chromosome_genes()
        average_angles = []
        for size in sizes:
            average_angle = (num_genes / size) if size != 0 else 0
            average_angles.append(average_angle)
        return average_angles

    def calculate_loop_weight(self, genomic_distances_bp=None, gamma=1.2):
        """
        Calculates loop/rearrangement weights based on an empirical Hi-C contact decay 
        model for Saccharomyces cerevisiae: P(s) = (s / s_min)^(-gamma).

        Args:
            genomic_distances_bp (list, optional): Distance in base pairs between interacting locus pairs. 
                                                  If None, calculates relative physical distances across the genome.
            gamma (float): Empirical contact decay exponent for S. cerevisiae chromatin (typically 1.0 to 1.5).

        Returns:
            list of tuple: Computed (W1, W2) loop weights proportional to Hi-C interaction frequency.
        """
        if genomic_distances_bp is None:
            genomic_distances_bp = self.calculate_loop_size()

        loop_weights = []
        min_bp = 150  # Hard lower boundary (~1 nucleosome / persistence length of yeast DNA)

        for s_bp in genomic_distances_bp:
            s_clamped = max(s_bp, min_bp)
            
            # Power-law contact probability decay
            contact_probability = float((s_clamped / min_bp) ** (-gamma))
            
            # Scale weights proportional to chromatin contact frequency
            w1 = round(contact_probability, 4)
            w2 = round(contact_probability, 4)
            
            loop_weights.append((w1, w2))

        self.loop_weights = loop_weights
        return self.loop_weights

    def sample_yeast_intergenic_length(self, gene1_sign="+", gene2_sign="+"):
        """
        Generates realistic intergenic region lengths (in base pairs) for S. cerevisiae 
        conditioned on adjacent gene orientations.

        Args:
            gene1_sign (str): Strand of upstream gene ('+' or '-')
            gene2_sign (str): Strand of downstream gene ('+' or '-')

        Returns:
            int: Base pair length sampled from orientation-specific yeast distributions.
        """
        if gene1_sign == '-' and gene2_sign == '+':
            # Divergent (<- ->): Promoter to Promoter (~550 bp mean, min 300 bp)
            bp = int(np.random.normal(loc=550, scale=110))
            return max(300, bp)

        elif gene1_sign == '+' and gene2_sign == '-':
            # Convergent (-> <-): Terminator to Terminator (~230 bp mean, min 80 bp)
            bp = int(np.random.normal(loc=230, scale=50))
            return max(80, bp)

        else:
            # Tandem / Unidirectional (-> -> or <- <-): Terminator to Promoter (~420 bp mean, min 150 bp)
            bp = int(np.random.normal(loc=420, scale=80))
            return max(150, bp)

    def inter_generator(self, adjacencies_list):
        """
        Generates a list of yeast-realistic intergenic regions with base pair counts 
        determined by adjacent gene orientation.

        Args:
            adjacencies_list (list): A list of adjacency elements.

        Returns:
            list: Intergenic regions prefixed with '*' and realistic bp counts.
        """
        intergenic_regions = []
        for adj in adjacencies_list:
            sign1, sign2 = '+', '+'
            
            # Parse gene orientation signs if present in adjacencies (e.g., signed integers -1, 2)
            if isinstance(adj, tuple) and len(adj) >= 2:
                if isinstance(adj[0], (int, float)):
                    sign1 = '-' if adj[0] < 0 else '+'
                if isinstance(adj[1], (int, float)):
                    sign2 = '-' if adj[1] < 0 else '+'

            bp = self.sample_yeast_intergenic_length(sign1, sign2)
            intergenic_regions.append('*' + str(bp))

        return intergenic_regions

    def operations_intergenic_regions(self, intergenic_regions, adjacencies_genomeA, adjacencies_genomeB):
        """
        Generates a list of operations involving intergenic regions based on legal operations.
        """
        Start_node = Node(adjacencies_genomeA)
        list_of_legal_operations = Start_node.get_legal_operations(adjacencies_genomeB)

        operations_with_intergenic = []

        for operation in list_of_legal_operations:
            if isinstance(operation, tuple):
                if len(operation) == 3:
                    if isinstance(operation[0], tuple):
                        start_tuple, start, end = operation
                        start_tuple_with_intergenic = (
                            start_tuple[0],
                            random.choice(intergenic_regions),
                            start_tuple[1]
                        )
                        operations_with_intergenic.append((start_tuple_with_intergenic, start, end))
                    elif isinstance(operation[2], tuple):
                        start, end, end_tuple = operation
                        end_tuple_with_intergenic = (
                            end_tuple[0],
                            random.choice(intergenic_regions),
                            end_tuple[1]
                        )
                        operations_with_intergenic.append((start, end, end_tuple_with_intergenic))
                elif len(operation) == 2 and isinstance(operation[0][1], tuple):
                    start, end = operation
                    new_start = (
                        (start[0][0], random.choice(intergenic_regions), start[0][1]),
                        (start[1][0], random.choice(intergenic_regions), start[1][1])
                    )
                    new_end = (
                        (end[0][0], random.choice(intergenic_regions), end[0][1]),
                        (end[1][0], random.choice(intergenic_regions), end[1][1])
                    )
                    operations_with_intergenic.append((new_start, new_end))
            else:
                operations_with_intergenic.append(operation)

        return operations_with_intergenic

    def intergenic_weight(self, intergenic_regions, operations_with_intergenic):
        """
        Calculate weights for operations using Hi-C interaction weights combined with 
        yeast intergenic length boundary penalties.

        Biological Rules:
        - Baseline operation weight derived from Hi-C contact probability decay.
        - Long IRs (>= 800 bp, typical of complex divergent promoters) apply structural penalties.
        """
        sizes = self.calculate_loop_size()
        self.loop_weights = self.calculate_loop_weight(sizes)

        if not hasattr(self, 'loop_weights') or not self.loop_weights:
            default_weight = (0.8, 0.8)
        else:
            default_weight = self.loop_weights[0]

        operation_weights_dict = {}

        for operation in operations_with_intergenic:
            if not isinstance(operation, tuple):
                continue

            IRs = []
            W1, W2 = 0.0, 0.0

            def process_element(element):
                nonlocal W1, W2
                if isinstance(element, tuple) and len(element) == 3:
                    parts = list(element)
                    string_part = None
                    for part in parts:
                        if isinstance(part, str) and part.startswith('*'):
                            string_part = part
                            parts.remove(part)
                            break

                    if string_part is not None:
                        try:
                            IR = int(string_part[1:])
                            IRs.append(IR)

                            # S. cerevisiae thresholding: IR >= 800 bp indicates large regulatory intergenic spaces
                            if len(IRs) == 4 and IRs[0] >= 800 and IRs[1] >= 800:
                                W1 = W2 = self.loop_weights[-1][0] * 0.2
                            elif len(IRs) == 1 and IRs[0] >= 800:
                                W1 = W2 = self.loop_weights[-1][0] * 0.2
                            else:
                                W1 = W2 = default_weight[0] * 0.8
                        except ValueError:
                            print(f"Invalid integer value in string: {string_part}")
                elif isinstance(element, tuple):
                    for sub_element in element:
                        process_element(sub_element)

            for element in operation:
                process_element(element)

            operation_weights_dict[operation] = {"W1": W1, "W2": W2, "IRs": IRs}

        return operation_weights_dict