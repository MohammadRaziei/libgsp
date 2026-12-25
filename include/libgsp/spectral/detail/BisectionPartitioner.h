#ifndef LIBGSP_SPECTRAL_BISECTIONPARTITIONER_H
#define LIBGSP_SPECTRAL_BISECTIONPARTITIONER_H
#pragma once

#include "libgsp/utils/Export.h"
#include <cstdint>
#include <vector>

#include "libgsp/spectral/detail/GraphPartitioner.h"

namespace gsp::detail {

/// Recursive bisection into halves of (nearly) equal size until a piece has at most maxSize vertices, so the final
/// sizes are in (maxSize / 2, maxSize].  One bisection takes the better of two candidate orderings of the piece:
///
///   - spectral: an approximate Fiedler vector (Lanczos on sigma I - L with the constant vector removed, 4 sqrt(n)
///     steps, at most 200, run twice so that only a few vectors are ever stored),
///   - level sets: BFS from a pseudo-peripheral vertex (exact for paths and meshes, where Lanczos converges too slowly),
///
/// cuts it at the median and improves the cut by Fiduccia-Mattheyses passes that keep the halves within 5% of equal.
/// Time O(nnz log n) times the Lanczos steps, memory O(nnz) (a piece is released as soon as it is split).  The result
/// depends only on M, maxSize and the seed.
class GSP_API BisectionPartitioner : public GraphPartitioner {
public:
    explicit BisectionPartitioner(std::uint64_t seed = 0) : seed_(seed) {}

    Partition partition(const SpRow& M, Index maxSize) const override;

private:
    /// A vertex subset with the edges among its vertices, in compressed rows over local ids.
    struct Subgraph {
        std::vector<int> ids;  ///< local -> vertex of M
        std::vector<int> ptr;
        std::vector<int> adj;
        std::vector<double> weight;
        int size() const { return static_cast<int>(ids.size()); }
    };

    static Subgraph wholeGraph(const SpRow& M);
    /// The two induced subgraphs of `g` for side 0 and side 1.
    static void splitGraph(const Subgraph& g, const std::vector<char>& side, Subgraph& g0, Subgraph& g1);

    void split(Subgraph g, Index maxSize, int depth, Partition& out) const;
    std::vector<char> bisect(const Subgraph& g, int depth) const;
    std::vector<int> spectralOrder(const Subgraph& g, int depth) const;
    static std::vector<int> levelOrder(const Subgraph& g);
    /// first half of `order` -> side 0, the rest -> side 1
    static std::vector<char> halves(const std::vector<int>& order);
    static void refine(const Subgraph& g, std::vector<char>& side);
    static double cutWeight(const Subgraph& g, const std::vector<char>& side);

    std::uint64_t seed_;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_BISECTIONPARTITIONER_H
