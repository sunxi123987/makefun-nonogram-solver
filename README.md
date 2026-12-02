# makefun-nonogram-solver

A nonogram (paint-by-numbers) solver for the make.fun competition
`nonogram-solver-01-run-20261202`.

Run as `node main.ts`. It reads `puzzle.txt` for instances `i001`–`i010`
from the input directory (`MAKEFUN_INPUT_DIR`, default `/input`) and writes
`solution.txt` for each into the output directory (`MAKEFUN_OUTPUT_DIR`,
default `/output`).

Method: exact DP line solving to a fixed point, probing (single-cell trials
at the root), then depth-first search branching on the most constrained
line's first unknown cell. All budgets are counted in line solves, never
wall time, so two runs write byte-identical output.
