# Genolve+: constraint-weighted reconstruction of genome rearrangement pathways

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24829972.svg)](https://doi.org/10.5281/zenodo.24829972)

Genolve+ (Genolve2) reconstructs the rearrangement events (inversions, transpositions, balanced and unbalanced translocations, fusions, fissions, insertions, deletions and duplications) that transform a source genome into a target genome, given as signed synteny blocks. It extends the restricted double-cut-and-join (rDCJ) model [1,2] and enumerates all minimum-cost scenarios.

Most parsimonious scenarios are rarely unique. Genolve+ therefore weights each candidate operation by biological constraints evaluated **at that operation's own cut sites in the current genome**:

- **Hi-C contact decay**: a contact-frequency curve fitted to *S. cerevisiae* Hi-C data (Duan et al. 2010), evaluated at the genomic distance between the operation's cut sites. Spatially distant break pairs cost up to twice as much as proximal ones.
- **Intergenic context**: the orientation (divergent, tandem or convergent) and length of each intergenic region the operation breaks, sampled from literature-derived priors and cached per locus.

Ties are resolved exactly (integer edge weights). Solutions that apply the same operations in a different order are collapsed into one **distinct solution**. Because the priors are sampled, runs are seeded and summarised across many realizations.

## What's new in version 2

`Genolve_.py` supersedes `Genolve+.py` (kept for reference). It adds:

- Seeded, reproducible runs and multi-seed stability analysis (`-seed`, `-stability_seeds`, `-workers`).
- Distinct-solution counts, parsimony distance and edit distance per distinct solution.
- An unconstrained baseline (`-no_constraints`).
- Measured block lengths for locus-specific Hi-C distances (`-block_lengths`).
- A simulation benchmark, breakpoint-placement and overlap-statistics scripts (see below).

It also fixes several bugs that changed reported numbers:

- The Hi-C weight was previously one constant applied to every operation; it is now computed per operation.
- The edit-distance formula counted type-1 transpositions three times and type-2 never.
- Transposition excision weights depended on search order.
- Insertions, deletions and duplications reused other event weights.
- Tied pathways were split by floating-point rounding.
- `Supplementary_Code/Hypergeometric.py` returned P(X = k) instead of the upper-tail P(X ≥ k).

## Requirements

- Python 3 (tested with Python 3.14)
- networkx, NumPy, tqdm (core); matplotlib (figures only)
- [Mauve](http://darlinglab.org/mauve/mauve.html) to generate synteny blocks
- minimap2 and SAMtools only for placing breakpoints on a reference genome

## Installation

```bash
git clone https://github.com/ottovon-dakurah/Genolve2.git
cd Genolve2
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Input files

1. **Source genome** (e.g. `FJSA.txt`) and **target genome** (e.g. `MTZ.txt`): one chromosome per line, signed synteny blocks separated by commas (negative = reverse orientation).
   ```
   1, 4, 2
   3, 5
   9, -13, 11
   ```
2. **Weight ratios** (`weight_ratios.txt`): nine relative costs for inversions, transpositions, balanced translocations, unbalanced translocations, fissions, fusions, insertions, deletions and duplications (all `1` in the manuscript). Insertion, deletion and duplication costs are further scaled by 0.15, 0.05 and 0.3. A transposition is an excision (cost factor 0.5, no event) followed by a re-insertion (0.5, one event; or 1.5, two events).
3. **Foreign DNA fragments** (`frag.txt`): generate with
   ```bash
   python3 ForeignDNA.py FJSA.txt MTZ.txt frag.txt [--num_fragments N]
   ```

Optional: **block lengths** (`block_id,length_bp`, one per line) for locus-specific Hi-C distances. Without them, block lengths are sampled from a lognormal fitted to Mauve backbone segments.

## Usage

```bash
# single reproducible run
python3 Genolve_.py -s FJSA.txt -t MTZ.txt -r weight_ratios.txt -f frag.txt -o out.txt -seed 0

# 300 seeded realizations on 12 cores (per-seed reports + cross-seed summary)
python3 Genolve_.py -s FJSA.txt -t MTZ.txt -r weight_ratios.txt -f frag.txt \
    -o results_v2/batch.txt -stability_seeds 300 -workers 12

# unconstrained baseline
python3 Genolve_.py -s FJSA.txt -t MTZ.txt -r weight_ratios.txt -f frag.txt -o unconstrained.txt -seed 0 -no_constraints

# measured block lengths from a Mauve alignment (check that block numbering matches the genome files)
python3 mauve_lcb_lengths.py alignment.xmfa --genome 1 > block_lengths.csv
python3 Genolve_.py ... -block_lengths block_lengths.csv
```

| Argument | Description |
|---|---|
| `-s`, `-t` | Source and target genome files (required) |
| `-r` | Weight ratios file (required) |
| `-f` | Foreign DNA fragments file (required) |
| `-o` | Output file (required) |
| `-seed` | Seed for reproducible sampling |
| `-stability_seeds N` | Run seeds 0..N-1 and write `<output>.stability_summary.txt` |
| `-workers N` | Parallel processes for `-stability_seeds` |
| `-no_constraints` | Unconstrained baseline (all constraint multipliers = 1) |
| `-block_lengths` | CSV of measured block lengths |
| `-max_paths N` | Cap shortest-path enumeration (output is then marked non-exhaustive) |
| `-max_solutions_to_print N` | Number of paths written in full (default 100) |

### Output

Each report gives:

- the source and target genomes;
- the number of minimum-cost event sequences and of **distinct** solutions;
- the parsimony distance (minimum number of events) and the edit distance;
- the average count of each event type;
- the intergenic orientation of broken adjacencies;
- a genome-by-genome breakdown of the first paths.

## Reproducing the manuscript analyses

| Analysis | Command / script | Output |
|---|---|---|
| Constrained (300 seeds) and unconstrained runs | `Genolve_.py` as above | `results_v2/batch.stability_summary.txt`, `results_v2/unconstrained.txt` |
| Distinct solutions for Figures S1/S2 | `Supplementary_Code/collect_distinct_solutions.py -s FJSA.txt -t MTZ.txt -r weight_ratios.txt -f frag.txt -n 300 -workers 12 -out results_v2/distinct_solutions.json` | `results_v2/distinct_solutions.json` |
| Figures S1/S2 | `Supplementary_Code/plot_pathway_figures.py results_v2/distinct_solutions.json Supplementary_figures` | `Supplementary_figures/Figure_S1.*`, `Figure_S2.*` |
| Simulation benchmark | `Supplementary_Code/benchmark_simulation.py --out results_v2/benchmark/<name> ...` (settings in the script docstring and manuscript Methods) | `results_v2/benchmark/*.summary.txt`, `*.replicates.tsv` |
| Benchmark figure | `Supplementary_Code/plot_benchmark.py Supplementary_figures/Figure_benchmark "<label>|<replicates.tsv>|<k>" ...` | `Supplementary_figures/Figure_benchmark.*` |
| Breakpoints placed on S288C | `Supplementary_Code/mauve_breakpoints_to_bed.py mauve_output.xmfa FJSA40.2.fna MTZ13.12.fna sacCer3.fa --genome 1 --out data/bp_genome1.sacCer3.bed` | `data/bp_genome*.sacCer3.bed` |
| H3K9ac and genomic-feature tests | `Supplementary_Code/breakpoint_overlap_analysis.py data/bp_genome1.sacCer3.bed GSM4449447_13885_H3K9ac_rep1_peaks.bed data/sacCer3.chrom.sizes --gff saccharomyces_cerevisiae.gff` | `results_v2/overlap_*.txt` |

The breakpoint analyses use public data, which is not included in the repository:

```bash
mkdir -p data/downloads && cd data/downloads
curl -O https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4449nnn/GSM4449447/suppl/GSM4449447_13885_H3K9ac_rep1_peaks.bed.gz
curl -O https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/003/275/835/GCA_003275835.1_ASM327583v1/GCA_003275835.1_ASM327583v1_genomic.fna.gz
curl -O https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/003/271/185/GCA_003271185.1_ASM327118v1/GCA_003271185.1_ASM327118v1_genomic.fna.gz
curl -O https://hgdownload.soe.ucsc.edu/goldenPath/sacCer3/bigZips/sacCer3.fa.gz
curl -O http://sgd-archive.yeastgenome.org/curation/chromosomal_feature/saccharomyces_cerevisiae.gff.gz
gunzip -k *.gz
```

The Mauve alignment (`mauve_output.xmfa`) and the per-seed reports (`results_v2/batch.seed*.txt`) are too large for the repository. They are available from the corresponding author and will be archived on Zenodo.

## Repository structure

- `Genolve_.py`: main program (version 2). `Genolve+.py` is the original version.
- `Path_network.py`, `Path_node.py`, `Genome_extremities_and_adjacencies.py`: state space and operations.
- `Biological_Constraints.py`: Hi-C and intergenic constraint model.
- `ForeignDNA.py`: foreign DNA fragment generator.
- `mauve_lcb_lengths.py`: block lengths from a Mauve `.xmfa`.
- `multi_seed_stability_check.py`: seed-sensitivity diagnostics.
- `Supplementary_Code/`: benchmark, figures, breakpoint placement and statistics. It also holds earlier analysis scripts (`Hypergeometric.py`, `permutation_overlap_test.py`, `corrected_p-values.py`, `Circos.py`, ...).
- `results_v2/`: summary results reported in the manuscript.
- `Supplementary_figures/`: Figures S1, S2 and the benchmark figure.
- `data/`: breakpoint BED files and chromosome sizes.

## Citation

If you use Genolve+, please cite the software archive and the accompanying manuscript. Version 2.0.0: https://doi.org/10.5281/zenodo.24829972 (all versions: https://doi.org/10.5281/zenodo.24829971).

```
Dakurah OB, Fouche H, Koh TPS, Patterton H-G. Genolve+: constraint-weighted reconstruction of genome
rearrangement pathways, with an application to wild and domesticated Saccharomyces cerevisiae. (submitted)
Software: Genolve+ v2.0.0. Zenodo. https://doi.org/10.5281/zenodo.24829972
```

## References

[1] Yancopoulos S, Attie O, Friedberg R. Efficient sorting of genomic permutations by translocation, inversion and block interchange. *Bioinformatics*. 2005;21(16):3340–3346. https://doi.org/10.1093/bioinformatics/bti535

[2] Kováč J, Warren R, Braga MDV, Stoye J. Restricted DCJ model: rearrangement problems with chromosome reincorporation. *J Comput Biol*. 2011;18(9):1231–1241. https://doi.org/10.1089/cmb.2011.0116

## Contributing

Issues and pull requests are welcome.

## License

MIT; see [LICENSE](LICENSE).

## Acknowledgments

- Mauve Development Team, for the synteny block alignment tool
- Stellenbosch University HPC, where the simulations and analysis were done
- Caitlin Short, for reviewing the code of Genolve2

## Contact

- [GitHub Issues](https://github.com/ottovon-dakurah/Genolve2/issues)
- obdakurah@sun.ac.za

## Version history

- v2.0.0 (2026-12-04): constraint model evaluated per operation; distinct-solution counting; seeded multi-realization runs; simulation benchmark; breakpoint placement and statistics; bug fixes listed above
- v1.0.0 (2025-05-12): initial release

Keywords: genome rearrangement, double-cut-and-join, rearrangement scenarios, Hi-C, intergenic regions, comparative genomics, *Saccharomyces cerevisiae*
