# Graph learning

Learns a graph from data: points (or a matrix of squared distances) in, `gsp::Graph` out.

```cpp
#include "libgsp/learning/LearnGraph.h"

gsp::LearnGraphOptions opt;
opt.k   = 5;        // aimed number of neighbours per node
opt.knn = 10;       // 0: all pairs (O(n^2) memory); > 0: restrict to the kNN graph (2k is a good value)
auto graph = gsp::learnGraph(points /* n x d */, opt);
```

## Structure

| Piece | File | Role |
|---|---|---|
| `learnGraph` | `LearnGraph.h` | the pipeline: kNN, symmetrize, theta, learn, symmetrize, threshold, `Graph` |
| `GraphLearningLogDegrees` | `GraphLearningLogDegrees.h` | facade of the log-degrees model; matrices in, matrices out |
| `EdgeSet` | `detail/EdgeSet.h` | matrix <-> edge-vector adapter and the incidence operator `S` |
| `LogDegreesProblem` | `detail/LogDegreesProblem.h` | the *model*: gradient and proximal operators |
| `solvePrimalDual` | `detail/PrimalDualSolver.h` | the *algorithm*: forward-backward-forward splitting |
| `selectTheta`, `thetaBounds` | `ThetaSelection.h` | scale `theta` for a target number of neighbours |
| `symmetrize`, `threshold`, ... | `GraphLearningUtils.h` | small glue functions |
| `KnnDistance`, kernels | `Distance.h`, `Kernels.h` | distances and weights |

The solver works on the vector of edge weights `w` (one entry per edge, `i < j`), never on `n x n`
matrices. `EdgeSet` is the only place where matrices are converted, so dense and sparse inputs share
one code path. Nothing in `detail/` depends on the logger; the facade reports progress through the
solver's observer.

## Conventions

* `theta` is derived for `alpha = beta = 1`: the number of neighbours depends only on
  `theta / sqrt(alpha * beta)`. `autoCompute` therefore solves with 1/1.
* The step of the solver is `step_size / mu` with `mu = 2 (beta + c) + ||K||`. `||K||` is bounded
  by `EdgeSet::operatorNormBound()`; any `step_size` in `(0, 1]` converges.
* A cost matrix must be symmetric. A sparse matrix may store one or both triangles.

## Adding a model

Write a class with the interface documented at the top of `detail/LogDegreesProblem.h` (gradient of
the smooth part, proximal operators, `K`/`K'`, `normK`, `lipschitzH`, `evaluate`) and call
`solvePrimalDual(problem, w0, options)`. Add a facade only if matrices are the natural interface.

## Tests and references

`tests/cpp/test_learning_*.cpp`. Expected values come from GSPBox/UNLocBoX run under Octave:
`tests/data/learning/gen_reference.m` (solver, theta, prox) and `gen_reference_demo.m` (the
`gsp_demo_learn_graph_large` pipeline, exact kNN). Never edit the CSV files by hand.

`benchmarks/bench_learn_graph.cpp` measures time and, under an external tool, memory.
