# Graph learning

Learns a graph from data: points (or a matrix of squared distances) in, `gsp::EdgeGraph` out.

```cpp
#include "libgsp/learning/GraphLearner.h"

gsp::GraphLearner learner;
learner.setK(5)         // aimed number of neighbours per node
       .setKnn(10);     // 0: all pairs (O(n^2) memory); > 0: restrict to the kNN graph (2k is a good value)
gsp::LearnGraphInfo info;   // optional: theta, iterations, solver time, average degree
gsp::EdgeGraph graph = learner.learn(points /* n x d */, &info);

auto sparse = graph.toSparse();   // when a matrix is needed: Laplacian, spectra
```

## Structure

| Piece | File | Role |
|---|---|---|
| `GraphLearner` | `GraphLearner.h` | the pipeline: kNN, symmetrize, theta, learn, threshold, `EdgeGraph` |
| `GraphLearningLogDegrees` | `GraphLearningLogDegrees.h` | facade of the log-degrees model; matrices in, matrices out |
| `EdgeTopology` | `libgsp/EdgeTopology.h` | the edges (`i < j`) and the incidence operator `S` (shared with `EdgeGraph`) |
| `edgesFromCost`, ... | `detail/CostEdges.h` | cost matrix <-> edge vector (dense and sparse) |
| `LogDegreesProblem` | `detail/LogDegreesProblem.h` | the *model*: gradient and proximal operators |
| `solvePrimalDual` | `detail/PrimalDualSolver.h` | the *algorithm*: forward-backward-forward splitting |
| `selectTheta`, `thetaBounds` | `ThetaSelection.h` | scale `theta` for a target number of neighbours |
| `symmetrize`, `threshold`, ... | `GraphLearningUtils.h` | small glue functions |
| `KnnDistance`, kernels | `Distance.h`, `Kernels.h` | distances and weights |

The solver works on the vector of edge weights `w` (one entry per edge, `i < j`), never on `n x n`
matrices. `detail/CostEdges.h` is the only place where matrices are converted, so dense and sparse
inputs share one code path. Nothing in `detail/` depends on the logger; the facade reports progress through the
solver's observer.

## Conventions

* `theta` is derived for `alpha = beta = 1`: the number of neighbours depends only on
  `theta / sqrt(alpha * beta)`. `autoCompute` therefore solves with 1/1.
* The step of the solver is `step_size / mu` with `mu = 2 (beta + c) + ||K||`. `||K||` is bounded
  by `EdgeTopology::operatorNormBound()`; any `step_size` in `(0, 1]` converges.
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
