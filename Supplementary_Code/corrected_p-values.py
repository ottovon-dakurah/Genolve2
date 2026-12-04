"""
Bonferroni filtering of hypergeometric output (from Hypergeometric.py).

PATCH:
- The threshold is computed as alpha / number_of_tests instead of a hard-coded
  0.003, so it stays correct if the number of chromosomes tested changes
  (15 tests -> 0.05 / 15 = 0.00333).
- Rows with p = -1 (invalid input) were previously dropped silently; they are
  now reported so no chromosome disappears from the results unnoticed.
- Each row gets a Bonferroni-adjusted p-value column (min(1, p x m)).

Usage:
    python corrected_p-values.py hypergeometric_output.txt filtered_output.txt [alpha]
"""
import sys

in_path = sys.argv[1] if len(sys.argv) > 1 else 'path/to/hypergeometric_output'
out_path = sys.argv[2] if len(sys.argv) > 2 else 'Name_of_outputfile'
alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05

with open(in_path) as input_file:
    header = input_file.readline().rstrip('\n')
    rows = [line.strip().split() for line in input_file if line.strip()]

valid = [r for r in rows if float(r[-1]) >= 0]
invalid = [r for r in rows if float(r[-1]) < 0]
m = len(valid)
threshold = alpha / m if m else alpha

with open(out_path, 'w') as output_file:
    output_file.write(header + '\tp_bonferroni\n')
    for columns in valid:
        p_adj = min(1.0, float(columns[-1]) * m)
        if float(columns[-1]) <= threshold:
            output_file.write('\t'.join(columns) + f'\t{p_adj:.3g}\n')

print(f"{m} valid tests; Bonferroni threshold = {alpha}/{m} = {threshold:.5f}")
if invalid:
    print(f"WARNING: {len(invalid)} row(s) had invalid p-values (-1) and were excluded:")
    for r in invalid:
        print('   ', '\t'.join(r))
print(f"Significant rows written to '{out_path}'")
