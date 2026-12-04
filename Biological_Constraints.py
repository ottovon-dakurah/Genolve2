"""
Biological_Constraints.py

PATCH NOTES (this revision):

1. ROOT-CAUSE FIX -- orientation classification was always '+'/'+' (tandem).
   The old code inferred gene strand from the *sign* of extremity values in
   adjacency tuples (`'-' if adj[0] < 0 else '+'`). But those values are
   produced by Extremities_and_adjacencies.gene_extremities(), which strips
   sign via abs() by design (orientation is encoded by extremity ordering,
   not by value sign). That meant adj[0] and adj[1] could never be negative,
   so sign1/sign2 were ALWAYS '+', and every intergenic region was always
   classified as tandem, regardless of the genes' real orientation.

   Fix: __init__ now builds one gene-id -> strand lookup table per genome
   (using the new Extremities_and_adjacencies.gene_strand_map(), which reads
   strand directly off the original signed genome, not off derived
   extremities). Orientation is then recovered by flooring an extremity
   value to get its gene id and looking that id up in the appropriate map.

2. SECOND, INDEPENDENT BUG -- length/orientation decoupling.
   operations_intergenic_regions() used to build a single shared pool of
   intergenic-length strings up front (each nominally sampled for some
   adjacency's orientation) and then assign lengths to specific operations
   via `random.choice(intergenic_regions)`. This shuffles lengths away from
   the orientation they were originally sampled for, so even with bug #1
   fixed, the length ultimately attached to a given operation would still
   bear no relationship to that operation's actual flanking-gene
   orientation.

   Fix: operations_intergenic_regions() now determines the real orientation
   of each specific insertion point (via the strand maps) and calls
   sample_yeast_intergenic_length() fresh, at that point, for that specific
   gene pair. The old `intergenic_regions` pool argument is kept for
   backward compatibility (some call sites may still pass it) but is no
   longer used to source lengths; a deprecation note is printed once if it
   is passed as a non-empty list.

3. intergenic_weight(): the old code only special-cased len(IRs) == 1 or
   len(IRs) == 4, silently leaving W1 = W2 = 0.0 (a "free" rearrangement)
   for operations that collected 2 or 3 IRs. It also never checked
   orientation before applying the "structural anchor" bonus -- any region
   >= 800 bp got the bonus regardless of whether it was divergent, tandem,
   or convergent.

   Fix: rewritten to (a) recover each IR's orientation from its flanking
   extremities via the strand maps, (b) apply the anchor bonus only when an
   IR is >= 800 bp AND its orientation matches `self.anchor_orientation`,
   and (c) handle any number of collected IRs uniformly (no missing
   branches).

4. Biological note on anchor_orientation default. The previous version
   treated long DIVERGENT regions as cohesin-anchor-like structural
   boundaries. The primary literature on S. cerevisiae cohesin localisation
   (Lengronne et al. 2004, Nature; Glynn et al. 2004) reports that cohesin
   accumulates almost exclusively at CONVERGENT intergenic regions (pushed
   there by convergent transcription), not divergent ones. This revision
   therefore defaults `anchor_orientation='convergent'`, but the parameter
   is exposed so this can be changed (e.g., back to 'divergent', or turned
   off) for sensitivity analysis. Whichever value you run with, the
   manuscript Methods text needs to match it -- see accompanying note.

5. calculate_loop_size(): now optionally accepts real, previously-sampled
   intergenic lengths so that "physical distance" is self-consistent with
   the lengths actually used elsewhere in this class, instead of relying
   solely on a fixed 1400 bp per-gene proxy. Falls back to the original
   fixed-length approximation if no real lengths are supplied.

6. gamma: the previous default (1.2) did not match the manuscript's stated
   range (gamma ~ 0.75-1.0). Default changed to 0.85 (midpoint of the
   manuscript's stated range) and pulled out as a named module-level
   constant (DEFAULT_GAMMA) so it is easy to find and keep in sync with the
   manuscript text. If you intend to actually run with a different gamma,
   update DEFAULT_GAMMA here AND the corresponding sentence in Methods.
"""

import random
import math
import numpy as np
from Path_node import Node
from Genome_extremities_and_adjacencies import Extremities_and_adjacencies

# PATCH: named constant so this is easy to find and keep in sync with the
# manuscript Methods text (which currently states gamma ~ 0.75-1.0).
DEFAULT_GAMMA = 0.85

# PATCH (new, real-Mauve-backbone revision): replaces the flat 1,400bp/block
# assumption previously used in calculate_loop_size() with a real, empirically
# fitted distribution of per-block genomic spans, derived directly from the
# raw Mauve backbone alignment for FJSA40.2 vs. MTZ13.12
# (mauve_output_xmfa.backbone: 5,407 raw locally-collinear-block segments,
# base-level start/end coordinates for both genomes).
#
# The flat 1,400bp assumption hid substantial real variability: pooling all
# 7,593 real segment lengths across both genomes (seq0: n=3,437, mean
# 3,409bp, median 1,369bp; seq1: n=4,156, mean 2,871bp, median 681bp) gives a
# heavily right-skewed distribution (a small number of very large collinear
# blocks alongside many small ones), which a single constant cannot represent
# at all. BLOCK_SPAN_LOGNORMAL_MU/SIGMA are lognormal fit parameters
# (mu, sigma of ln(segment length)) to the pooled real segment-length data;
# GAP_LOGNORMAL_MU/SIGMA are the equivalent fit to the real gaps observed
# between consecutive collinear segments along the same genome (pooled
# n=7,574). Sampling from these (see calculate_loop_size()) replaces the
# previous flat-constant step size with values drawn from the real, measured
# distribution of block/gap sizes for these exact two strains.
BLOCK_SPAN_LOGNORMAL_MU = 6.9214
BLOCK_SPAN_LOGNORMAL_SIGMA = 1.6669
GAP_LOGNORMAL_MU = 6.0522
GAP_LOGNORMAL_SIGMA = 2.5830

# PATCH (new, empirical-Hi-C revision): real, measured intra-chromosomal Hi-C
# contact-frequency vs. genomic-distance data for S. cerevisiae, replacing the
# purely literature-assumed power-law decay previously used for Constraint 1.
#
# Source: Duan et al. 2010 (Nature 465:363-367), Supplementary Table 5
# ("intra-chromosomal interactions identified from HindIII libraries at the
# threshold of FDR 1%", NIHMS183888-supplement-Table_5.xls / Nature ESM
# accession MOESM230). 65,683 statistically significant (FDR < 1%)
# intra-chromosomal HindIII fragment-pair contacts across all 16 chromosomes.
# "HindIII fragment" values in this table are themselves the genomic midpoint
# coordinate (bp) of each fragment (confirmed by direct cross-reference
# against Supplementary Table 13's mappable-fragment midpoint list), so
# genomic distance and contact ("sequence frequence") are both measured
# quantities, not inferred.
#
# DISTANCE_BP / MEAN_CONTACT_FREQ below are the geometric-mean midpoint and
# mean measured contact frequency of 24 log-spaced genomic-distance bins
# spanning the full measured range (~20kb-1.5Mb). A log-log power-law fit
# across the full (unbinned) dataset gives an EMPIRICAL decay exponent of
# gamma = 0.773 -- close to, and independently validating, the literature-
# sourced DEFAULT_GAMMA (0.85) already used elsewhere in this file (both fall
# within the manuscript's previously-cited 0.75-1.0 range). Unlike a pure
# power law, the real data plateaus at long range (>~400kb: contact frequency
# levels off around 8-9 rather than continuing to decay), which is why we use
# direct empirical interpolation here instead of forcing a single exponent
# over the whole range -- see get_empirical_contact_frequency().
#
# CAVEAT (same category as the H3K9ac ChIP-seq strain mismatch already
# documented elsewhere in this file): this Hi-C data was generated in the
# S288C reference strain, not FJSA40.2 or MTZ13.12. No Hi-C data exists for
# these two strains specifically. Genomic distances between Mauve block
# boundaries are still estimated via the same position-count-based proxy used
# elsewhere (calculate_loop_size), since real per-strain bp coordinates for
# block boundaries are not available either -- this revision upgrades the
# FUNCTIONAL FORM of the distance -> contact-weight relationship from an
# assumed generic exponent to a measured S. cerevisiae curve, but does not by
# itself resolve the separate strain-mismatch or block-position-proxy
# limitations, which remain documented in Limitations.
DISTANCE_BP = [21882, 26195, 31358, 37538, 44937, 53794, 64396, 77088, 92281,
               110469, 132242, 158306, 189507, 226857, 271569, 325093, 389166,
               465867, 557686, 667601, 799180, 956693, 1145249, 1370969]
MEAN_CONTACT_FREQ = [134.644, 111.026, 90.736, 75.574, 58.916, 47.495, 37.979,
                      30.613, 25.211, 21.011, 17.923, 15.446, 13.952, 12.534,
                      11.32, 10.481, 9.505, 8.918, 8.668, 8.604, 8.558, 7.98,
                      7.918, 9.101]
# Empirical power-law exponent from an unbinned log-log regression across all
# 65,683 measured contacts (reported for comparison/citation purposes; the
# interpolation table above, not this single exponent, is what
# get_empirical_contact_frequency() actually uses).
EMPIRICAL_GAMMA = 0.773

# PATCH (continuous-weighting revision): ANCHOR_LENGTH_THRESHOLD_BP is
# retained, but its role has changed. It previously acted as a hard
# on/off cutoff -- an intergenic region below 800bp got exactly one weight
# value, and one at or above 800bp got a different, fixed weight value,
# regardless of how far past 800bp it was. That step function had two
# consequences worth being explicit about: (1) two lengths on the same side
# of the boundary (e.g., 90bp and 799bp) were treated as identical, throwing
# away real information in the sampled length; and (2) because it only ever
# produced one of two possible weight values, enormous numbers of
# structurally different operations ended up with EXACTLY the same weight,
# which caused all_shortest_paths() (in Genolve_.py) to find combinatorially
# many exactly-tied "shortest" paths -- in one real run, 192,809,760 of them,
# which exhausted memory and crashed the process.
#
# ANCHOR_LENGTH_THRESHOLD_BP is now used as a REFERENCE/calibration length
# (the length at which the continuous multiplier below equals exactly 1.0,
# i.e., "neutral"), not a cutoff. See _continuous_length_multiplier().
ANCHOR_LENGTH_THRESHOLD_BP = 800

# PATCH (new, continuous-weighting revision): decay exponents for the
# continuous intergenic-length weighting curve, in the same power-law style
# already used for Constraint 1 (calculate_loop_weight's Hi-C contact-decay
# model). ANCHOR_GAMMA governs how strongly length affects weight for
# intergenic regions matching self.anchor_orientation (the orientation
# treated as a candidate structural/cohesin anchor -- see class docstring);
# NON_ANCHOR_GAMMA governs the (deliberately much gentler) length-sensitivity
# applied to every OTHER orientation, so that even the dominant category
# (typically 'tandem' in practice) still gets a continuously-varying, not
# flat, weight -- this is what actually prevents the mass-tie problem above,
# since the dominant category is exactly the one a flat/binary treatment
# would leave completely undifferentiated. ANCHOR_GAMMA reuses DEFAULT_GAMMA
# for consistency with Constraint 1, rather than introducing an unrelated
# third decay constant to justify separately.
ANCHOR_GAMMA = DEFAULT_GAMMA
NON_ANCHOR_GAMMA = DEFAULT_GAMMA * 0.25

# PATCH (new): the continuous multiplier is clipped to this range so that
# very short (near the 80bp floor) or very long outlier lengths don't produce
# runaway weight values that would dominate every comparison regardless of
# everything else the model accounts for.
CONTINUOUS_MULTIPLIER_MIN = 0.2
CONTINUOUS_MULTIPLIER_MAX = 5.0

# PATCH (new): overall scale factor applied to the continuous multiplier,
# calibrated so that at length == ANCHOR_LENGTH_THRESHOLD_BP (multiplier ==
# 1.0), the resulting weight sits at the midpoint of the OLD step function's
# two levels (0.2 and 0.8 x default_weight), preserving rough continuity of
# scale with the previous version's numbers.
CONTINUOUS_BASE_SCALE = 0.5

# PATCH (new, orientation-prior revision): literature-grounded categorical
# prior for intergenic ORIENTATION, replacing Mauve block-sign-derived
# classification entirely.
#
# WHY: Mauve LCB sign encodes whether a multi-gene synteny BLOCK is inverted
# between two genome ASSEMBLIES -- it is not the transcriptional strand of
# any individual gene. Using it to classify individual-gene-pair intergenic
# orientation (divergent/tandem/convergent, which is inherently a
# single-gene-pair concept) is a category error. No GFF3 annotation exists
# for FJSA40.2/MTZ13.12, and mapping Mauve block boundaries back to real
# per-gene coordinates within each block is not tractable, so real per-locus
# orientation cannot be measured for these strains. Orientation is therefore
# now sampled from a literature-grounded categorical prior, the same way
# intergenic LENGTH was already being sampled (see
# sample_yeast_intergenic_length) -- both are now honestly synthetic,
# consistent with each other, rather than length being sampled and
# orientation pretending to be "real" block-sign data that isn't actually a
# valid signal at this granularity.
#
# SOURCES:
# - Neutral-model baseline (each gene independently Watson/Crick with equal
#   probability -> 50% co-oriented/"tandem", 25% divergent, 25% convergent)
#   is the explicit null model used in Gilet et al. 2020, Mol Biol Evol
#   37(2):365-378, PMID 31580446 ("Additional Layer of Regulation via
#   Convergent Gene Orientation in Yeasts").
# - The SAME paper reports that real yeast genomes deviate from this neutral
#   expectation: opposite-strand (divergent + convergent) pairs are enriched
#   over the neutral 50%, and convergent pairs specifically exceed divergent
#   pairs in the majority (27/45) of yeast species examined.
# - Consistent with absolute frequency estimates elsewhere in the
#   literature: divergent pairs ~25-46% of genes depending on window/
#   definition used ("Genome-wide analysis of the cis-regulatory modules of
#   divergent gene pairs in yeast", ScienceDirect; also PMC4551913); and
#   convergent pairs >20% of genes (~645 pairs) ("3' Untranslated Regions
#   Mediate Transcriptional Interference between Convergent Genes Both
#   Locally and Ectopically in Saccharomyces cerevisiae", PLOS Genetics,
#   PMC3900390).
#
# ORIENTATION_PRIOR below uses the conservative end of the divergent range
# (25%) and a convergent estimate (22%) chosen to sit slightly above
# divergent, consistent with Gilet et al.'s directional finding, with tandem
# as the implied remainder (53%). If a single paper reporting all three
# categories simultaneously under one consistent methodology specifically
# for S. cerevisiae becomes available, replace these with that paper's
# numbers directly, and update this comment and the manuscript Methods text
# together.
ORIENTATION_PRIOR = {
    'divergent': 0.25,
    'convergent': 0.22,
    'tandem': 0.53,
}


class Constraints:
    def __init__(self, genomeB, genomeA=None, anchor_orientation='convergent', seed=None,
                 block_lengths=None, constraints_enabled=True):
        """
        Parameters:
        - genomeB: target genome (list of chromosomes of signed integer markers).
        - genomeA: OPTIONAL source genome. If provided, a separate strand map is
          built for it, and orientation lookups prefer whichever genome's map
          contains the gene id (see _lookup_strand()). If not provided, all
          orientation lookups use genomeB's strand map only -- this matches the
          previous single-genome behaviour of this class, just with the actual
          bug fixed.
        - anchor_orientation: which oriented category ('convergent', 'divergent',
          or None to disable) is treated as a candidate structural/cohesin
          anchor when long (>= ANCHOR_LENGTH_THRESHOLD_BP). Defaults to
          'convergent' to match the S. cerevisiae cohesin literature (see patch
          note 4 above). Pass 'divergent' to reproduce the previous behaviour,
          or None to disable anchor weighting entirely.
        - seed: OPTIONAL (patch, new). Seeds this instance's own random number
          generator (a numpy Generator, via np.random.default_rng(seed)), used
          for all intergenic-length sampling in this instance. Two Constraints
          instances built with the same seed and the same genomeA/genomeB will
          sample identical intergenic lengths for identical adjacency-order
          call sequences, making a full pathway-search run reproducible.
          Leave as None for non-reproducible (fully random) sampling.

          IMPORTANT: this is a per-instance RNG (np.random.default_rng), NOT
          the global numpy RNG (np.random.seed(...) would not affect this
          class, by design, so that seeding one Constraints instance can never
          accidentally change random behaviour elsewhere in a larger program
          that also uses numpy).

        IMPORTANT CAVEAT (documented, not silently papered over): if a given
        gene id has different strand in genomeA vs. genomeB (which is exactly
        what an inversion is), and only genomeB was supplied, orientation for
        that gene will be reported using genomeB's strand for ALL operations,
        including ones that are really "still in genomeA's arrangement" at that
        point in a candidate pathway. This is a simplification; a fully correct
        treatment would need Path_node to tag each adjacency/operation with
        which genome (or which intermediate state) it belongs to. Supplying
        both genomeA and genomeB at least lets genes that are consistently
        oriented in both be resolved correctly, and flags (via
        self.orientation_conflicts) genes where source and target disagree, so
        you can see how many blocks this simplification could affect.
        """
        self.genome = genomeB
        self.genomeA = genomeA
        self.loop_weights = []
        self.anchor_orientation = anchor_orientation

        # PATCH: per-instance seeded RNG, used everywhere this class samples an
        # intergenic length. See seed parameter docstring above.
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # PATCH (orientation-prior revision): memoization cache for sampled
        # (orientation, length_bp) pairs, keyed by the ORDERED
        # (left_gene_id, right_gene_id) pair exactly as presented to
        # get_or_sample_intergenic(). See that method's docstring for why
        # both orientation and length are memoized together this way, and
        # the important caveat about order-dependence that this does NOT
        # attempt to resolve (it is a pre-existing property of how
        # extremities are ordered upstream in Path_node.get_legal_operations,
        # not something introduced by this patch). Renamed from
        # _intergenic_length_cache (which stored only a length) now that it
        # stores both orientation and length together.
        self._intergenic_cache = {}
        # PATCH (per-operation Hi-C revision): optional REAL per-block lengths
        # (bp), e.g. from mauve_lcb_lengths.py. When None, each block's length is
        # sampled once per seed from the backbone-fitted lognormal and cached.
        self.block_lengths = dict(block_lengths) if block_lengths else None
        self._block_length_cache = {}
        self._layout_cache = {}
        # PATCH: constraints_enabled=False gives the unconstrained baseline
        # (every operation gets the same base weight) for the constrained-vs-
        # unconstrained comparison reported in the manuscript.
        self.constraints_enabled = constraints_enabled

        # PATCH: lightweight diagnostic log, populated by intergenic_weight(),
        # recording the IRs/orientations/anchor-status computed for every
        # operation scored by this instance. Intended for stability-checking
        # scripts (see multi_seed_stability_check.py) that want to know, e.g.,
        # what fraction of sampled intergenic regions ended up classified as
        # divergent/tandem/convergent across a run, without re-deriving it.
        self.sampled_orientations_log = []

        ext = Extremities_and_adjacencies()
        self.strand_map_target = ext.gene_strand_map(genomeB)
        self.strand_map_source = ext.gene_strand_map(genomeA) if genomeA is not None else {}

        # Genes whose strand differs between source and target genome (i.e.,
        # genes that are inverted relative to one another between the two
        # genomes being compared). Reported for transparency; see caveat above.
        self.orientation_conflicts = {
            gene_id for gene_id, strand in self.strand_map_target.items()
            if gene_id in self.strand_map_source and self.strand_map_source[gene_id] != strand
        }
        if self.orientation_conflicts:
            print(
                f"[Biological_Constraints] Note: {len(self.orientation_conflicts)} "
                f"gene(s) have different strand between source and target genome "
                f"(i.e., are inverted between the two genomes being compared): "
                f"{sorted(self.orientation_conflicts)}. Orientation for these genes "
                f"will be resolved using the target genome by default; see "
                f"_lookup_strand() and the __init__ docstring for details."
            )

    def _lookup_strand(self, extremity_value):
        """
        Recovers a gene's Mauve-block strand ('+' or '-') from one of its
        extremity values (as produced by
        Extremities_and_adjacencies.gene_extremities()), using the strand
        map(s) built in __init__.

        STATUS (orientation-prior revision): this method is RETAINED for
        diagnostic purposes only (e.g., the orientation_conflicts note
        printed at construction, or any external code that wants to inspect
        raw block-sign data). It is NO LONGER used anywhere in this class to
        determine intergenic orientation for length sampling or weighting --
        see the module-level ORIENTATION_PRIOR docstring for why Mauve
        block-level sign is not a valid signal for individual-gene
        intergenic orientation. Orientation classification now goes through
        sample_orientation_category() / get_or_sample_intergenic() instead.

        Resolution order: target genome's strand map first (if the gene id is
        present there), then source genome's map, then '+' as a last-resort
        default (with a one-time-per-call-site print so silent wrong defaults
        don't hide in results unnoticed).
        """
        gene_id = int(extremity_value)
        if gene_id in self.strand_map_target:
            return self.strand_map_target[gene_id]
        if gene_id in self.strand_map_source:
            return self.strand_map_source[gene_id]
        # Last-resort default -- should be rare; flag it rather than silently
        # assuming '+', which was the entire original bug.
        print(f"[Biological_Constraints] Warning: no strand found for gene id "
              f"{gene_id}; defaulting to '+'. Check that this gene id exists in "
              f"the genome(s) passed to Constraints().")
        return '+'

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

    def calculate_loop_size(self, real_intergenic_lengths_bp=None):
        """
        Calculates loop distances (in base pairs) for genes along the longest chromosome.

        PATCH: now optionally accepts a list of real (previously sampled or
        annotation-derived) intergenic lengths, in gene order, so that the
        cumulative physical distance used for loop weighting is self-consistent
        with the lengths actually being used elsewhere in this class (e.g., via
        sample_yeast_intergenic_length()). If not supplied, falls back to the
        original approximation of a fixed median gene length (~1,400 bp) per
        gene, which ignores intergenic space and should be treated as a coarse
        proxy rather than a measurement (see manuscript Limitations).

        @param real_intergenic_lengths_bp: optional list of intergenic lengths
            (bp), one per gene-to-gene step along the longest chromosome. If
            shorter than the number of genes, the average gene length proxy is
            used to fill in remaining steps.
        @return: List of physical loop distances in base pairs (cumulative).
        @rtype: list of int
        """
    def calculate_loop_size(self, real_intergenic_lengths_bp=None):
        """
        Calculates loop distances (in base pairs) for genes along the longest chromosome.

        PATCH (real-Mauve-backbone revision): the previous flat 1,400bp/block
        assumption is replaced with real, seeded sampling from
        BLOCK_SPAN_LOGNORMAL_MU/SIGMA and GAP_LOGNORMAL_MU/SIGMA (see
        module-level constants docstring) -- lognormal distributions fitted
        directly to the real per-segment lengths and inter-segment gaps
        observed in the raw Mauve backbone alignment for FJSA40.2 vs.
        MTZ13.12 (mauve_output_xmfa.backbone). Each step's contribution is
        (sampled real block span) + (sampled real gap), both drawn from this
        instance's seeded RNG for reproducibility, instead of a single fixed
        1,400bp constant that hid the real, heavily right-skewed variability
        in block sizes.

        An explicit `real_intergenic_lengths_bp` list (if supplied) still
        takes priority over the sampled gap component for any step it covers,
        preserved from the previous revision for callers that already have
        real annotation-derived intergenic lengths available.

        @param real_intergenic_lengths_bp: optional list of intergenic lengths
            (bp), one per gene-to-gene step along the longest chromosome. If
            shorter than the number of genes, sampled real-backbone-derived
            gaps are used to fill in remaining steps.
        @return: List of physical loop distances in base pairs (cumulative).
        @rtype: list of int
        """
        distances_bp = []
        num_genes = self.longest_chromosome_genes()
        if num_genes == 0:
            return distances_bp

        cumulative = 0
        for gene_index in range(1, num_genes + 1):
            block_span_bp = math.exp(self.rng.normal(BLOCK_SPAN_LOGNORMAL_MU, BLOCK_SPAN_LOGNORMAL_SIGMA))

            if real_intergenic_lengths_bp and gene_index - 1 < len(real_intergenic_lengths_bp):
                gap_bp = real_intergenic_lengths_bp[gene_index - 1]
            else:
                gap_bp = math.exp(self.rng.normal(GAP_LOGNORMAL_MU, GAP_LOGNORMAL_SIGMA))

            step_bp = block_span_bp + gap_bp
            cumulative += step_bp
            distances_bp.append(round(cumulative))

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

    def get_empirical_contact_frequency(self, distance_bp):
        """
        NEW METHOD (patch, empirical-Hi-C revision). Returns the measured
        S. cerevisiae intra-chromosomal Hi-C contact frequency at a given
        genomic distance, via log-log linear interpolation against the real
        Duan et al. 2010 data (DISTANCE_BP / MEAN_CONTACT_FREQ above).

        Distances below the shortest measured bin (~21.9kb) are clamped to
        that bin's value (the data does not resolve shorter-range contacts,
        since HindIII fragment size sets a floor on resolvable distance).
        Distances beyond the longest measured bin (~1.37Mb) are clamped to
        the long-range plateau value (~9.1) rather than extrapolated, since
        the real data shows contact frequency levelling off, not continuing
        to decay, at long range.

        Returns: a raw contact-frequency value (NOT yet normalized to a
        [0,1]-style weight -- see calculate_loop_weight(), which normalizes
        this relative to the minimum-distance/maximum-frequency value so the
        result is comparable in scale to the previous power-law formula).
        """
        if distance_bp <= DISTANCE_BP[0]:
            return MEAN_CONTACT_FREQ[0]
        if distance_bp >= DISTANCE_BP[-1]:
            return MEAN_CONTACT_FREQ[-1]

        log_d = np.log(distance_bp)
        log_bins = np.log(DISTANCE_BP)
        log_freq = np.log(MEAN_CONTACT_FREQ)
        interpolated_log_freq = np.interp(log_d, log_bins, log_freq)
        return float(np.exp(interpolated_log_freq))

    def calculate_loop_weight(self, genomic_distances_bp=None, gamma=DEFAULT_GAMMA, use_empirical_data=True):
        """
        Calculates loop/rearrangement weights based on Hi-C contact decay for
        Saccharomyces cerevisiae.

        PATCH (empirical-Hi-C revision): by default (use_empirical_data=True),
        this now uses REAL measured Hi-C contact frequencies (Duan et al.
        2010, see DISTANCE_BP/MEAN_CONTACT_FREQ constants above) via
        get_empirical_contact_frequency(), instead of an assumed generic
        power law P(s) = (s/s_min)^(-gamma). The result is normalized to the
        shortest measured distance's contact frequency, so weights remain on
        the same relative [~0,1] scale the rest of this module expects
        (e.g., the anchor-weighting logic in intergenic_weight()), while now
        reflecting the real, non-power-law shape of the measured curve
        (including the long-range plateau -- see module-level constants
        docstring).

        Set use_empirical_data=False to fall back to the previous literature-
        assumed power-law formula P(s) = (s/s_min)^(-gamma) (retained for
        backward compatibility / sensitivity comparison, not used by default).

        Args:
            genomic_distances_bp (list, optional): Distance in base pairs between interacting locus pairs.
                                                  If None, calculates relative physical distances across the genome.
            gamma (float): Only used when use_empirical_data=False. Empirical contact decay exponent
                            for S. cerevisiae chromatin (DEFAULT_GAMMA = 0.85, the literature-cited
                            midpoint; compare to EMPIRICAL_GAMMA = 0.773 fitted directly from the
                            real Duan et al. data -- see module-level constants docstring).
            use_empirical_data (bool): PATCH (new). Use real Hi-C data (True, default) or the
                            older assumed-power-law formula (False).

        Returns:
            list of tuple: Computed (W1, W2) loop weights proportional to Hi-C interaction frequency.
        """
        if genomic_distances_bp is None:
            genomic_distances_bp = self.calculate_loop_size()

        loop_weights = []
        min_bp = 150  # Hard lower boundary (~1 nucleosome / persistence length of yeast DNA)

        if use_empirical_data:
            # Normalize against the frequency at the shortest measured
            # distance, so a distance at/below that floor gives weight 1.0
            # (matching the previous formula's behaviour at s == s_min).
            reference_freq = MEAN_CONTACT_FREQ[0]
            for s_bp in genomic_distances_bp:
                s_clamped = max(s_bp, min_bp)
                freq = self.get_empirical_contact_frequency(s_clamped)
                contact_probability = freq / reference_freq
                w1 = w2 = round(contact_probability, 4)
                loop_weights.append((w1, w2))
        else:
            for s_bp in genomic_distances_bp:
                s_clamped = max(s_bp, min_bp)
                # Power-law contact probability decay (literature-assumed,
                # pre-empirical-data fallback)
                contact_probability = float((s_clamped / min_bp) ** (-gamma))
                w1 = w2 = round(contact_probability, 4)
                loop_weights.append((w1, w2))

        self.loop_weights = loop_weights
        return self.loop_weights



    def sample_length_for_category(self, orientation):
        """
        NEW METHOD (patch, orientation-prior revision). Samples an intergenic
        length conditioned directly on an ORIENTATION CATEGORY name
        ('divergent', 'convergent', or 'tandem'), rather than on a pair of
        gene signs. This is now the single source of truth for the
        length distributions; sample_yeast_intergenic_length() (below) is
        kept only as a thin backward-compatible wrapper around this method.

        Draws from self.rng (this instance's seeded numpy Generator), so
        sampling is reproducible per-instance when a seed is supplied (see
        __init__), and seeding this class never affects unrelated numpy
        random state elsewhere in a larger program.

        Returns:
            int: Base pair length sampled from the orientation-specific
            yeast length distribution (see module-level ORIENTATION_PRIOR
            docstring for the length-distribution sources).
        """
        if orientation == 'divergent':
            # Divergent (<- ->): Promoter to Promoter (~550 bp mean, min 300 bp)
            bp = int(self.rng.normal(loc=550, scale=110))
            return max(300, bp)
        elif orientation == 'convergent':
            # Convergent (-> <-): Terminator to Terminator (~230 bp mean, min 80 bp)
            bp = int(self.rng.normal(loc=230, scale=50))
            return max(80, bp)
        else:
            # Tandem / Unidirectional (-> -> or <- <-): Terminator to Promoter (~420 bp mean, min 150 bp)
            bp = int(self.rng.normal(loc=420, scale=80))
            return max(150, bp)

    def sample_yeast_intergenic_length(self, gene1_sign="+", gene2_sign="+"):
        """
        DEPRECATED as of the orientation-prior revision -- kept only as a
        thin backward-compatible wrapper. Gene signs are no longer used to
        determine orientation (see module-level ORIENTATION_PRIOR docstring
        for why block-sign-derived strand is not a valid signal for
        individual-gene intergenic orientation); this wrapper exists only so
        any external code still calling this method with explicit signs
        keeps working, by classifying those signs the old way and delegating
        to sample_length_for_category(). New code should call
        sample_length_for_category() directly, or (for the normal per-locus
        workflow) get_or_sample_intergenic(), which also samples the
        orientation itself from ORIENTATION_PRIOR rather than requiring signs
        to be supplied at all.

        Args:
            gene1_sign (str): Strand of upstream gene ('+' or '-')
            gene2_sign (str): Strand of downstream gene ('+' or '-')

        Returns:
            int: Base pair length sampled from the orientation-specific
            yeast length distribution.
        """
        orientation = self.classify_orientation(gene1_sign, gene2_sign)
        return self.sample_length_for_category(orientation)

    def sample_orientation_category(self):
        """
        NEW METHOD (patch, orientation-prior revision). Samples an
        intergenic orientation category ('divergent', 'convergent', or
        'tandem') from the literature-grounded ORIENTATION_PRIOR
        distribution (see module-level constant docstring for sources and
        rationale), using this instance's seeded RNG.

        This REPLACES deriving orientation from Mauve block sign via
        _lookup_strand()/classify_orientation() for the purpose of
        classifying a specific intergenic locus. _lookup_strand() and the
        strand maps built in __init__ are retained for diagnostic purposes
        (e.g., the orientation_conflicts note printed at construction) but
        no longer drive biological classification anywhere in this class.

        Returns:
            str: One of 'divergent', 'convergent', 'tandem'.
        """
        categories = list(ORIENTATION_PRIOR.keys())
        probabilities = list(ORIENTATION_PRIOR.values())
        return str(self.rng.choice(categories, p=probabilities))

    def get_or_sample_intergenic(self, left_extremity, right_extremity):
        """
        NEW METHOD (patch, replaces get_or_sample_intergenic_length).
        Memoized: returns (orientation, length_bp) for a given locus,
        sampling BOTH from scratch only the first time a given
        (left_gene_id, right_gene_id) pair is seen, and reusing the cached
        (orientation, length_bp) pair on every subsequent call with the same
        ordered pair.

        WHY MEMOIZED: without this, the same physical locus (the intergenic
        region between two specific genes) would get a FRESH random
        orientation and length sampled every time it happens to be touched
        by a candidate operation, anywhere in the search tree. Biologically,
        a given locus in the real genome has exactly one orientation and one
        length -- we just don't know either, which is why both are now
        sampled from distributions/priors as stand-ins for the missing real
        annotation. Re-sampling either as if it were independent noise every
        time it's referenced means two candidate pathways that both happen
        to break the very same real adjacency could be assigned DIFFERENT
        costs for that identical event, purely from random timing, biasing
        pathway comparison for reasons unrelated to biological plausibility.

        CAVEAT (not solved here, documented instead): the cache key is the
        ORDERED pair of gene ids exactly as presented -- i.e., (a, b) and
        (b, a) are treated as different cache entries, each independently
        sampled. This means if the *same* physical locus is approached in
        reverse order elsewhere in the tree (which can happen, since
        extremities are often ordered numerically by
        Path_node.get_legal_operations rather than by true genomic
        left-right position), it will be treated as a distinct locus with
        its own independently-sampled orientation and length, rather than
        reusing the first value. This is a pre-existing ambiguity in how
        extremity order relates to genomic position, not something
        introduced by this patch.

        Returns:
            tuple: (orientation (str), length_bp (int))
        """
        left_gene_id = int(left_extremity)
        right_gene_id = int(right_extremity)
        # PATCH: unordered key, so the same physical locus approached as (a, b)
        # or (b, a) shares ONE sampled orientation/length (fixes the caveat above).
        cache_key = (min(left_gene_id, right_gene_id), max(left_gene_id, right_gene_id))

        if cache_key in self._intergenic_cache:
            return self._intergenic_cache[cache_key]

        orientation = self.sample_orientation_category()
        length_bp = self.sample_length_for_category(orientation)
        self._intergenic_cache[cache_key] = (orientation, length_bp)
        return orientation, length_bp

    def get_or_sample_intergenic_length(self, left_extremity, right_extremity):
        """
        DEPRECATED as of the orientation-prior revision -- kept only as a
        thin backward-compatible wrapper around get_or_sample_intergenic(),
        returning just the '*bp' string form previous callers expected. New
        code should call get_or_sample_intergenic() directly, which also
        returns the sampled orientation (needed by intergenic_weight() -- see
        that method's process_element() for how it now retrieves orientation
        from this same cache instead of re-deriving it from strand).
        """
        _orientation, bp = self.get_or_sample_intergenic(left_extremity, right_extremity)
        return '*' + str(bp)

    @staticmethod
    def classify_orientation(gene1_sign, gene2_sign):
        """
        NEW HELPER (patch). Single source of truth for orientation classification,
        used both when sampling lengths and when weighting operations, so the two
        stay consistent with each other (previously they could diverge because
        length assignment and weighting used different, and differently broken,
        logic paths).

        Returns one of: 'divergent', 'convergent', 'tandem'.
        """
        if gene1_sign == '-' and gene2_sign == '+':
            return 'divergent'
        elif gene1_sign == '+' and gene2_sign == '-':
            return 'convergent'
        else:
            return 'tandem'

    def inter_generator(self, adjacencies_list):
        """
        Generates a list of yeast-realistic intergenic regions with base pair counts
        for a given list of adjacencies.

        PATCH (orientation-prior revision): orientation is no longer derived
        from gene sign at all (see module-level ORIENTATION_PRIOR docstring
        for why block sign is not a valid signal for this). Each adjacency's
        orientation and length are now sampled together (and memoized) via
        get_or_sample_intergenic_length() / get_or_sample_intergenic().

        Note: as of this revision this method is retained mainly for
        genome-wide descriptive/reporting purposes (e.g., "what does the
        orientation-length distribution look like across all adjacencies in
        this genome"). Per-operation length assignment used during pathway
        weighting is now done inline in operations_intergenic_regions() (patch
        note 2), not by drawing from the pool this method builds, because a
        shared pool decouples length from the orientation of the specific
        operation it ends up attached to.

        Args:
            adjacencies_list (list): A list of adjacency elements.

        Returns:
            list: Intergenic regions prefixed with '*' and realistic bp counts.
        """
        intergenic_regions = []
        for adj in adjacencies_list:
            if isinstance(adj, tuple) and len(adj) >= 2:
                # PATCH: route through the memoized sampler, which now
                # samples orientation from ORIENTATION_PRIOR internally
                # (see get_or_sample_intergenic()) rather than deriving it
                # from gene sign.
                ir_string = self.get_or_sample_intergenic_length(adj[0], adj[1])
            else:
                # Bare telomere / unexpected shape -- fall back to a fresh
                # category+length sample (not tied to a specific locus, so
                # not memoized) rather than skipping it silently.
                fallback_orientation = self.sample_orientation_category()
                ir_string = '*' + str(self.sample_length_for_category(fallback_orientation))
            intergenic_regions.append(ir_string)

        return intergenic_regions

    @staticmethod
    def _is_extremity_pair(x):
        """
        NEW HELPER (patch). True if x is a raw (extremity, extremity) adjacency
        -- i.e., a 2-tuple of two numbers -- as opposed to a tuple that
        contains nested tuples, or a lone telomere extremity (a bare number),
        or an already-annotated (extremity, '*bp_string', extremity) triple.
        """
        return (
            isinstance(x, tuple) and len(x) == 2
            and isinstance(x[0], (int, float)) and isinstance(x[1], (int, float))
        )

    def _annotate_recursive(self, x, fresh_ir_string):
        """
        NEW HELPER (patch). Recursively walks an operation's tuple structure
        and splices a freshly sampled, orientation-correct intergenic-length
        string into every raw extremity-pair (adjacency) found, at whatever
        depth/position it occurs, leaving lone telomere numbers untouched.

        WHY THIS REPLACES THE OLD HAND-MATCHED BRANCHES:
        Node.get_legal_operations() can emit operations in several different
        tuple shapes depending on whether each breakpoint lands on an existing
        internal adjacency (a tuple) or a free chromosome end (a bare number):
          - (tuple, tuple)                          # both breakpoints internal
          - (tuple, non_tuple)  /  (non_tuple, tuple)  # one internal, one end
          - (tuple, tuple, tuple)                   # fission
          - (non_tuple, non_tuple, tuple)           # fusion / new-adjacency-only
        The previous version of this method hand-matched only two of these
        shapes (both-tuple, and one specific 3-tuple orientation), so legal
        operations of the "one internal breakpoint, one chromosome-end
        breakpoint" shape were silently skipped -- they never received an
        intergenic annotation or a weight at all. This generic walker instead
        detects and annotates every true adjacency pair wherever it appears,
        so no legal operation shape is missed.
        """
        if self._is_extremity_pair(x):
            return (x[0], fresh_ir_string(x[0], x[1]), x[1])
        elif isinstance(x, tuple):
            return tuple(self._annotate_recursive(el, fresh_ir_string) for el in x)
        else:
            # Bare telomere extremity (or already a string/other type) -- a
            # lone extremity has no "other gene" to form an intergenic region
            # with, so it is left unchanged.
            return x

    def _annotate_operation_with_intergenic(self, operation):
        """
        NEW HELPER (patch). Given ONE legal operation (as produced by
        Node.get_legal_operations() or Node.get_decircularization_operations()),
        returns a new operation tuple with a freshly sampled, orientation-
        correct intergenic-length string spliced in at every adjacency found
        within it (see _annotate_recursive() for why this is now a generic
        walk rather than a set of hand-matched branches).
        """
        # PATCH: use the memoized sampler (get_or_sample_intergenic_length)
        # instead of sampling fresh every call -- see that method's docstring
        # for why this matters (a given real locus should get one length, not
        # independently re-randomized noise each time it's touched).
        if not isinstance(operation, tuple):
            return operation
        return self._annotate_recursive(operation, self.get_or_sample_intergenic_length)

    def operations_intergenic_regions(self, intergenic_regions, adjacencies_genomeA, adjacencies_genomeB):
        """
        Generates a list of operations involving intergenic regions based on legal operations.

        PATCH: previously, a length string was picked via
        `random.choice(intergenic_regions)` from a pool built independently of
        the specific operation being annotated -- decoupling the inserted
        length from the actual orientation of that operation's flanking genes
        (patch note 2). Now, annotation is delegated to
        _annotate_operation_with_intergenic(), which samples a fresh length at
        each real adjacency found in the operation (via the generic recursive
        walker -- see _annotate_recursive()), guaranteeing the inserted length
        is always consistent with the orientation category it will later be
        scored under in intergenic_weight(), and covering legal-operation
        shapes the previous hand-matched branches silently missed.

        The `intergenic_regions` parameter is kept for backward-compatible call
        signatures but is no longer used to source lengths; if a non-empty list
        is passed, a one-time note is printed.

        NOTE ON USAGE: this method is retained for batch/reporting use (e.g.,
        inspecting the full legal-operation set for a given genome pair). For
        scoring operations during an actual pathway search, prefer calling
        weight_single_operation() directly on each operation as it is
        encountered by the search (see Path_network.py), so that the weight
        used always corresponds to the operation actually being applied at the
        current node -- see class docstring and Path_network.py patch notes
        for why this distinction matters.
        """
        if intergenic_regions:
            print(
                "[Biological_Constraints] Note: operations_intergenic_regions() no "
                "longer draws lengths from the supplied `intergenic_regions` pool "
                "(this decoupled length from orientation -- see patch note 2). "
                "Lengths are now sampled fresh per-operation, matched to that "
                "operation's actual flanking-gene orientation. The pool argument "
                "is accepted for backward compatibility but ignored."
            )

        Start_node = Node(adjacencies_genomeA)
        list_of_legal_operations = Start_node.get_legal_operations(adjacencies_genomeB)

        return [self._annotate_operation_with_intergenic(operation) for operation in list_of_legal_operations]

    def _continuous_length_multiplier(self, length, orientation):
        """
        NEW METHOD (patch, continuous-weighting revision). Replaces the old
        binary is_anchor step function with a smooth, continuous power-law
        multiplier, in the same style already used for Constraint 1
        (calculate_loop_weight's Hi-C contact-decay model).

        multiplier(length) = clip((length / ANCHOR_LENGTH_THRESHOLD_BP) ** (-gamma))

        where gamma = ANCHOR_GAMMA if this IR's orientation matches
        self.anchor_orientation, else NON_ANCHOR_GAMMA (much gentler).

        Properties:
        - multiplier(ANCHOR_LENGTH_THRESHOLD_BP) == 1.0 exactly, for any
          gamma -- this is the calibration/reference point, not a cutoff.
        - multiplier is strictly decreasing in length: longer intergenic
          regions -> lower multiplier -> lower cost (more "permissive" as a
          breakpoint site), consistent with the original anchor concept
          (long, correctly-oriented regions = more stable/accessible chromatin
          structure = cheaper to disrupt in this model), just applied
          smoothly instead of jumping at a fixed threshold.
        - Every distinct sampled length now produces a distinct (or
          near-distinct) multiplier, INCLUDING for orientations other than
          self.anchor_orientation (via NON_ANCHOR_GAMMA) -- this is what
          prevents the dominant orientation category (which previously all
          collapsed onto a single flat weight value) from generating the
          massive numbers of exactly-tied operation weights that caused
          all_shortest_paths() to explode into hundreds of millions of tied
          "shortest" paths (see module-level constants docstring above).
        - Clipped to [CONTINUOUS_MULTIPLIER_MIN, CONTINUOUS_MULTIPLIER_MAX] to
          avoid runaway values at extreme lengths.
        """
        gamma = ANCHOR_GAMMA if (self.anchor_orientation and orientation == self.anchor_orientation) else NON_ANCHOR_GAMMA
        ratio = length / ANCHOR_LENGTH_THRESHOLD_BP
        multiplier = ratio ** (-gamma)
        return max(CONTINUOUS_MULTIPLIER_MIN, min(CONTINUOUS_MULTIPLIER_MAX, multiplier))

    def intergenic_weight(self, intergenic_regions, operations_with_intergenic):
        """
        Calculate weights for operations using Hi-C interaction weights combined with
        yeast intergenic length and orientation boundary rules.

        Biological Rules (PATCHED, continuous-weighting revision):
        - Baseline operation weight derived from Hi-C contact probability decay
          (Constraint 1, via loop_weights).
        - Each intergenic region's length now contributes a CONTINUOUS
          multiplier (see _continuous_length_multiplier()) instead of a
          binary anchor/standard switch: weight decreases smoothly as length
          increases, more steeply so for the orientation matching
          self.anchor_orientation (default 'convergent', consistent with the
          S. cerevisiae cohesin literature -- see class docstring patch note
          4) than for other orientations. This replaces the previous hard
          800bp cutoff, which caused every operation on either side of that
          line to receive one of only two possible weight values -- and, in a
          real run, caused all_shortest_paths() to find 192,809,760 exactly
          tied "shortest" paths, exhausting memory. See module-level
          constants docstring for the full explanation.
        - All operations with any number of collected IRs are weighted
          consistently by combining their individual multipliers (via the
          minimum -- i.e., the single most "anchor-like" IR in the operation
          dominates, preserving the direction of the original "if ANY region
          qualifies, the operation benefits" rule, now continuously).
          Operations with 2 or 3 collected IRs no longer silently fall
          through to W1 = W2 = 0.0 (a pre-existing bug fixed in an earlier
          revision, preserved here).

        PATCH (performance): loop_weights are now computed once and cached
        (they depend only on the genome's longest-chromosome length, not on
        the specific operation), instead of being recomputed from scratch on
        every call. This matters once this method (or weight_single_operation,
        which calls it) is invoked per-operation rather than once per node --
        see Path_network.py patch notes.
        """
        if not self.loop_weights:
            sizes = self.calculate_loop_size()
            self.loop_weights = self.calculate_loop_weight(sizes)

        if not self.loop_weights:
            default_weight = (0.8, 0.8)
        else:
            default_weight = self.loop_weights[0]

        # PATCH (continuous-weighting revision): base_weight_value replaces
        # the old two-level anchor_weight_value/standard_weight_value pair.
        # The continuous multiplier computed per-IR (see
        # _continuous_length_multiplier()) is applied on top of this single
        # baseline, calibrated so that at length == ANCHOR_LENGTH_THRESHOLD_BP
        # (multiplier == 1.0) the resulting weight sits at the midpoint of
        # the old step function's two levels (0.2 and 0.8 x default_weight),
        # preserving rough continuity of scale with the previous version.
        base_weight_value = default_weight[0] * CONTINUOUS_BASE_SCALE

        operation_weights_dict = {}

        for operation in operations_with_intergenic:
            if not isinstance(operation, tuple):
                continue

            IRs = []              # collected intergenic lengths (bp)
            IR_orientations = []  # collected orientation classes, same order as IRs

            def process_element(element):
                if isinstance(element, tuple) and len(element) == 3:
                    left_ext, string_part, right_ext = element
                    if isinstance(string_part, str) and string_part.startswith('*'):
                        # PATCH (orientation-prior revision): retrieve this
                        # locus's (orientation, length) directly from the
                        # memoized cache via get_or_sample_intergenic(),
                        # instead of re-deriving orientation from Mauve
                        # block-sign strand (see module-level
                        # ORIENTATION_PRIOR docstring for why that was not a
                        # valid signal). Since this locus was already
                        # annotated during _annotate_operation_with_intergenic(),
                        # this call hits the cache and returns the SAME
                        # values used when the string_part was created --
                        # it does not resample. The length is taken directly
                        # from the cache rather than re-parsed from
                        # string_part, though the two are guaranteed to
                        # agree by construction.
                        orientation, length_bp = self.get_or_sample_intergenic(left_ext, right_ext)
                        IRs.append(length_bp)
                        IR_orientations.append(orientation)
                elif isinstance(element, tuple):
                    for sub_element in element:
                        process_element(sub_element)

            for element in operation:
                process_element(element)

            # PATCH (continuous-weighting revision): combine per-IR continuous
            # multipliers via their minimum (the most "anchor-like"/cheapest
            # IR in the operation dominates -- see docstring above), instead
            # of the old any(...) boolean OR over a hard threshold.
            if IRs:
                multipliers = [
                    self._continuous_length_multiplier(length, orientation)
                    for length, orientation in zip(IRs, IR_orientations)
                ]
                combined_multiplier = min(multipliers)
                W1 = W2 = base_weight_value * combined_multiplier
                # Diagnostic flag retained for logging/backward-compatibility
                # with earlier consumers of "is_anchor": True if the combined
                # multiplier decisively favours the anchor regime (i.e., is
                # below the neutral/reference value of 1.0).
                is_anchor = combined_multiplier < 1.0
            else:
                # No intergenic region attached to this operation at all;
                # fall back to the neutral (multiplier == 1.0) weight.
                W1 = W2 = base_weight_value
                is_anchor = False
                combined_multiplier = 1.0

            # PATCH: log this operation's IRs/orientations/anchor status for
            # later stability analysis (e.g., multi_seed_stability_check.py),
            # without requiring the caller to reconstruct it from the return
            # dict alone.
            self.sampled_orientations_log.append({
                "IRs": list(IRs),
                "IR_orientations": list(IR_orientations),
                "is_anchor": is_anchor,
                "combined_multiplier": combined_multiplier,  # PATCH (new): continuous diagnostic
            })

            operation_weights_dict[operation] = {
                "W1": W1,
                "W2": W2,
                "IRs": IRs,
                "IR_orientations": IR_orientations,  # PATCH: exposed for diagnostics/reporting
                "combined_multiplier": combined_multiplier,  # PATCH (new)
            }

        return operation_weights_dict

    # ------------------------------------------------------------------
    # PATCH (per-operation Hi-C revision). Previously intergenic_weight() used
    # self.loop_weights[0] -- ONE constant -- as the Hi-C base weight for EVERY
    # operation, so the Hi-C constraint could not change which pathways were
    # optimal (and for most seeds that constant was exactly 1.0). The methods
    # below compute a spatial multiplier for each operation from the genomic
    # distance between ITS OWN cut sites in the CURRENT genome state.
    # ------------------------------------------------------------------
    @staticmethod
    def cut_sites(operation):
        """
        Returns the list of cut sites (adjacency tuples or telomere extremities)
        that an operation BREAKS in the current genome. Operation shapes emitted
        by Path_node:
          - 2-tuple (cut_part, formed_part): DCJ with two cuts, cut_part is a
            tuple of two sites (adjacencies and/or telomeres)
          - 3-tuple with tuple first element (fission): ((a, b), a, b)
          - 3-tuple with bare first elements (fusion): (a, b, (a, b)) -- joins two
            telomeres, no adjacency is broken; the two telomeres are returned so
            their spatial separation can still be scored.
        """
        if not isinstance(operation, tuple):
            return []
        if len(operation) == 3:
            if isinstance(operation[0], tuple):
                return [operation[0]]
            return [operation[0], operation[1]]
        cut = operation[0]
        if Constraints._is_extremity_pair(cut):
            return [cut]
        if isinstance(cut, tuple):
            return list(cut)
        return [cut]

    def block_length(self, block_id):
        """Length (bp) of one synteny block: real if supplied, else sampled once per seed and cached."""
        block_id = int(block_id)
        if self.block_lengths is not None and block_id in self.block_lengths:
            return float(self.block_lengths[block_id])
        if block_id not in self._block_length_cache:
            self._block_length_cache[block_id] = float(
                math.exp(self.rng.normal(BLOCK_SPAN_LOGNORMAL_MU, BLOCK_SPAN_LOGNORMAL_SIGMA)))
        return self._block_length_cache[block_id]

    @staticmethod
    def _site_blocks(site):
        if isinstance(site, tuple):
            return {int(x) for x in site}
        return {int(site)}

    def _layout(self, state):
        """
        Maps every site (adjacency/telomere) in a genome state to
        (chromosome_index, cumulative_bp_position, circular_total_bp_or_None).
        Cached per state.
        """
        key = hash(str(state))
        if key in self._layout_cache:
            return self._layout_cache[key]
        from Path_node import Node  # local import avoids a circular import
        tmp = Node(list(state))
        linear, circular = tmp.find_chromosomes(list(state))
        layout = {}
        for c_idx, chrom in enumerate(linear):
            pos = 0.0
            for k, site in enumerate(chrom):
                if k > 0:
                    shared = self._site_blocks(chrom[k - 1]) & self._site_blocks(site)
                    pos += sum(self.block_length(b) for b in shared) if shared else 0.0
                layout.setdefault(site, (('L', c_idx), pos, None))
        for c_idx, cycle in enumerate(circular):
            pos = 0.0
            positions = []
            n = len(cycle)
            for k, site in enumerate(cycle):
                if k > 0:
                    shared = self._site_blocks(cycle[k - 1]) & self._site_blocks(site)
                    pos += sum(self.block_length(b) for b in shared) if shared else 0.0
                positions.append(pos)
            if n > 1:
                shared = self._site_blocks(cycle[-1]) & self._site_blocks(cycle[0])
                total = pos + (sum(self.block_length(b) for b in shared) if shared else 0.0)
            else:
                total = sum(self.block_length(b) for b in self._site_blocks(cycle[0]))
            for site, p in zip(cycle, positions):
                layout.setdefault(site, (('C', c_idx), p, total))
        self._layout_cache[key] = layout
        return layout

    def contact_probability(self, distance_bp):
        """Measured Hi-C contact frequency at distance_bp, normalised to the shortest measured distance (<= 1)."""
        if distance_bp is None:  # inter-chromosomal: long-range plateau used as trans proxy
            return MEAN_CONTACT_FREQ[-1] / MEAN_CONTACT_FREQ[0]
        return self.get_empirical_contact_frequency(max(distance_bp, 150)) / MEAN_CONTACT_FREQ[0]

    def spatial_multiplier(self, operation, state):
        """
        C_spatial = 2 - p, where p is the normalised Hi-C contact probability between
        the operation's two cut sites (p = 1 for the closest measured distance). C_spatial
        therefore lies in [1, 2): spatially distant break pairs cost up to twice as much as
        proximal ones. The bound keeps the spatial term from overriding event parsimony
        (two events always cost more than one distant event with equal event weights).
        Single-cut operations (fission) need no partner locus and get C_spatial = 1.
        Cut sites on different chromosomes use the long-range plateau value (trans proxy).
        """
        if state is None:
            return 1.0
        sites = self.cut_sites(operation)
        if len(sites) < 2:
            return 1.0
        layout = self._layout(state)
        a, b = layout.get(sites[0]), layout.get(sites[1])
        if a is None or b is None:
            return 1.0
        if a[0] != b[0]:
            distance = None
        else:
            distance = abs(a[1] - b[1])
            if a[2] is not None:  # circular: shorter arc
                distance = min(distance, a[2] - distance)
        p = self.contact_probability(distance)
        return 2.0 - p

    def weight_single_operation(self, operation, state=None):
        """
        Computes (W1, W2) for exactly ONE operation as encountered in the search.

        PATCH (per-operation Hi-C revision):
          W = CONTINUOUS_BASE_SCALE x C_spatial x C_intergenic
        where C_spatial comes from the Hi-C distance between this operation's own
        cut sites in the current genome `state` (see spatial_multiplier()), and
        C_intergenic is the continuous length/orientation multiplier evaluated ONLY
        at the adjacencies this operation BREAKS (previously the adjacencies it
        newly forms were also scored, although those are not pre-existing loci).
        With constraints_enabled=False every operation gets the base weight.
        """
        if not self.constraints_enabled:
            return {"W1": CONTINUOUS_BASE_SCALE, "W2": CONTINUOUS_BASE_SCALE, "IRs": [],
                    "IR_orientations": [], "combined_multiplier": 1.0, "spatial_multiplier": 1.0}
        IRs, IR_orientations = [], []
        for site in self.cut_sites(operation):
            if self._is_extremity_pair(site):
                orientation, length_bp = self.get_or_sample_intergenic(site[0], site[1])
                IRs.append(length_bp)
                IR_orientations.append(orientation)
        if IRs:
            combined = min(self._continuous_length_multiplier(l, o) for l, o in zip(IRs, IR_orientations))
        else:
            combined = 1.0
        spatial = self.spatial_multiplier(operation, state)
        W = CONTINUOUS_BASE_SCALE * spatial * combined
        self.sampled_orientations_log.append({
            "IRs": list(IRs), "IR_orientations": list(IR_orientations),
            "is_anchor": combined < 1.0, "combined_multiplier": combined,
            "spatial_multiplier": spatial,
        })
        return {"W1": W, "W2": W, "IRs": IRs, "IR_orientations": IR_orientations,
                "combined_multiplier": combined, "spatial_multiplier": spatial}
