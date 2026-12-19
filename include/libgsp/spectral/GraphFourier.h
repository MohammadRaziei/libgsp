// GraphFourier - the graph Fourier transforms of libgsp together.
//
//   DenseGraphFourier       exact, by the dense eigendecomposition (graphs that fit in n^2 numbers)       init / forward / backward
//   SparseGraphFourier      exact or controlled-error, memory O(n log n) (large sparse graphs)            init / forward / backward
//   GraphFourierTransform   what both are: forward / backward of vectors, matrices, Signals, GraphSignals; theta(); info()
//
// Both are used the same way: made from a matrix or a graph, tuned by the set...() calls (the builder: each returns the object; they
// come before init()), init() (when the time is spent; forward()/backward() run it if you did not), then forward()/backward():
//
//     auto f = gsp::DenseGraphFourier::fromGraph(graph);   f.init();   auto xhat = f.forward(x);
//     auto s = gsp::SparseGraphFourier::fromGraph(graph);  s.setTolerance(1e-4).setSeed(7).init();   auto yhat = s.forward(y);
#ifndef LIBGSP_GRAPHFOURIER_H
#define LIBGSP_GRAPHFOURIER_H
#pragma once

#include "libgsp/Graph.h"
#include "libgsp/GraphSignal.h"
#include "libgsp/spectral/DenseGraphFourier.h"
#include "libgsp/spectral/GraphFourierTransform.h"
#include "libgsp/spectral/SparseGraphFourier.h"
#include "libgsp/spectral/SpectralTypes.h"
#include "libgsp/utils/Logging.h"

#endif  // LIBGSP_GRAPHFOURIER_H
