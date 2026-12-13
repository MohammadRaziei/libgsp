#include "libgsp/spectral/detail/TwinReduction.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace gsp::detail {


std::uint64_t TwinReduction::mix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
std::uint64_t TwinReduction::bitsOf(double v) {
    if (v == 0.0) v = 0.0;  // -0.0 == +0.0
    std::uint64_t b;
    std::memcpy(&b, &v, sizeof b);
    return b;
}
std::uint64_t TwinReduction::entryHash(Index col, double v) { return mix64(static_cast<std::uint64_t>(col) * 0x9e3779b97f4a7c15ULL ^ mix64(bitsOf(v))); }

double TwinReduction::diagOf(const SpRow& M, Index u) {
    for (SpRow::InnerIterator it(M, u); it; ++it)
        if (it.col() == u) return it.value();
    return 0.0;
}

double TwinReduction::coeff(const SpRow& M, Index u, Index v) {
    for (SpRow::InnerIterator it(M, u); it; ++it)
        if (it.col() == v) return it.value();
    return 0.0;
}

bool TwinReduction::sameOffDiag(const SpRow& M, Index u, Index v, Index skipA, Index skipB) {
    SpRow::InnerIterator a(M, u), b(M, v);
    auto skip = [&](SpRow::InnerIterator& it, Index own) {
        while (it && (it.col() == own || it.value() == 0.0 || it.col() == skipA || it.col() == skipB)) ++it;
    };
    skip(a, u);
    skip(b, v);
    while (a && b) {
        if (a.col() != b.col() || a.value() != b.value()) return false;
        ++a;
        skip(a, u);
        ++b;
        skip(b, v);
    }
    return !a && !b;
}

TwinReduction::Classes TwinReduction::analyze(const SpRow& M) {
    const Index n = M.rows();
    std::vector<double> d(static_cast<size_t>(n));
    std::vector<std::uint64_t> H(static_cast<size_t>(n), 0);  // additive hash of the off-diagonal entries
    for (Index u = 0; u < n; ++u) {
        d[u] = diagOf(M, u);
        std::uint64_t h = 0;
        for (SpRow::InnerIterator it(M, u); it; ++it)
            if (it.col() != u && it.value() != 0.0) h += entryHash(it.col(), it.value());
        H[u] = h;
    }

    // ---- false twins: identical diagonal and identical off-diagonal rows
    UnionFind falseUf(n);
    {
        std::vector<std::pair<std::uint64_t, int>> key(static_cast<size_t>(n));
        for (Index u = 0; u < n; ++u) key[u] = {H[u] + mix64(bitsOf(d[u])), static_cast<int>(u)};
        std::sort(key.begin(), key.end());
        for (size_t a = 0; a < key.size();) {
            size_t b = a + 1;
            while (b < key.size() && key[b].first == key[a].first) ++b;
            if (b - a >= 2) {
                std::vector<int> reps;
                for (size_t q = a; q < b; ++q) {
                    const int u = key[q].second;
                    bool placed = false;
                    for (int r : reps)
                        if (d[r] == d[u] && sameOffDiag(M, r, u, -1, -1)) {
                            falseUf.unite(r, u);
                            placed = true;
                            break;
                        }
                    if (!placed) reps.push_back(u);
                }
            }
            a = b;
        }
    }
    std::vector<int> falseSize(static_cast<size_t>(n), 0);
    for (Index u = 0; u < n; ++u) ++falseSize[falseUf.find(static_cast<int>(u))];

    // ---- true twins: adjacent u, v with the same outside rows (an additive hash proposes, an exact walk decides)
    UnionFind trueUf(n);
    for (Index u = 0; u < n; ++u) {
        if (falseSize[falseUf.find(static_cast<int>(u))] >= 2) continue;
        for (SpRow::InnerIterator it(M, u); it; ++it) {
            const Index v = it.col();
            const double a = it.value();
            if (v <= u || a == 0.0) continue;
            if (falseSize[falseUf.find(static_cast<int>(v))] >= 2) continue;
            if (d[u] != d[v]) continue;
            if (H[u] - entryHash(v, a) != H[v] - entryHash(u, a)) continue;
            if (!sameOffDiag(M, u, v, u, v)) continue;
            trueUf.unite(static_cast<int>(u), static_cast<int>(v));
        }
    }

    // ---- classes, numbered by their smallest vertex
    Classes tw;
    tw.cls.assign(static_cast<size_t>(n), -1);
    std::vector<int> classOfRoot(static_cast<size_t>(n), -1);
    std::vector<int> root(static_cast<size_t>(n));
    for (Index u = 0; u < n; ++u) {
        const int fr = falseUf.find(static_cast<int>(u));
        root[u] = falseSize[fr] >= 2 ? fr : trueUf.find(static_cast<int>(u));
    }
    Index m = 0;
    std::vector<Index> count;
    for (Index u = 0; u < n; ++u) {
        int& c = classOfRoot[root[u]];
        if (c < 0) {
            c = static_cast<int>(m++);
            count.push_back(0);
        }
        tw.cls[u] = c;
        ++count[c];
    }
    tw.m = m;
    tw.start.assign(static_cast<size_t>(m) + 1, 0);
    for (Index c = 0; c < m; ++c) tw.start[c + 1] = tw.start[c] + count[c];
    tw.members.assign(static_cast<size_t>(n), 0);
    std::vector<Index> fillAt(tw.start.begin(), tw.start.end() - 1);
    for (Index u = 0; u < n; ++u) tw.members[fillAt[tw.cls[u]]++] = static_cast<int>(u);
    tw.lambda.assign(static_cast<size_t>(m), 0.0);
    tw.invsq.assign(static_cast<size_t>(m), 1.0);
    for (Index c = 0; c < m; ++c) {
        const Index k = tw.size(c);
        tw.invsq[c] = 1.0 / std::sqrt(static_cast<double>(k));
        if (k >= 2) {
            const int u = tw.members[tw.start[c]], v = tw.members[tw.start[c] + 1];
            tw.lambda[c] = d[u] - coeff(M, u, v);  // 0 for false twins
            tw.vectors += k - 1;
            ++tw.classesWithTwins;
        }
    }
    return tw;
}

TwinReduction::SpRow TwinReduction::quotient(const SpRow& M) const {
    const Classes& tw = tw_;
    // Q^T M Q accumulated row by row of the quotient: only the upper triangle is computed (and then mirrored), so the
    // result is exactly symmetric and no list of triplets (24 bytes per entry of M) is ever built
    const Index m = tw.m;
    std::vector<int> outer(static_cast<size_t>(m) + 1, 0), inner;
    std::vector<double> val;
    std::vector<int> mark(static_cast<size_t>(m), -1), cols;
    std::vector<double> acc(static_cast<size_t>(m), 0.0);
    for (Index c = 0; c < m; ++c) {
        cols.clear();
        for (Index q = tw.start[c]; q < tw.start[c + 1]; ++q)
            for (SpRow::InnerIterator it(M, tw.members[q]); it; ++it) {
                const int b = tw.cls[it.col()];
                if (b < c) continue;
                if (mark[b] != c) {
                    mark[b] = static_cast<int>(c);
                    acc[b] = 0.0;
                    cols.push_back(b);
                }
                acc[b] += it.value();
            }
        std::sort(cols.begin(), cols.end());
        for (int b : cols) {
            inner.push_back(b);
            val.push_back(acc[b] * tw.invsq[c] * tw.invsq[b]);
        }
        outer[c + 1] = static_cast<int>(inner.size());
    }
    Eigen::Map<const SpRow> upper(m, m, static_cast<Index>(inner.size()), outer.data(), inner.data(), val.data());
    SpRow S = upper.template selfadjointView<Eigen::Upper>();
    S.makeCompressed();
    return S;
}


TwinReduction::TwinReduction(const SpRow& M) : n_(M.rows()), tw_(analyze(M)), m_(tw_.m), vectors_(tw_.vectors) {}


TwinReduction::Mat TwinReduction::forward(const Mat& X) {
    const Index k = X.cols();
    // coordinates on the class-constant vectors
    Mat Xq = Mat::Zero(m_, k);
    for (Index u = 0; u < n_; ++u) Xq.row(tw_.cls[u]) += X.row(u) * tw_.invsq[tw_.cls[u]];

    // twin vectors: v_j = (e_0 + ... + e_{j-1} - j e_j) / sqrt(j (j + 1)), j = 1 .. size-1
    Mat out(vectors_, k);
    Index off = 0;
    for (Index c = 0; c < tw_.m; ++c) {
        const Index sz = tw_.size(c);
        if (sz < 2) continue;
        const int* L = &tw_.members[tw_.start[c]];
        Eigen::RowVectorXd S = X.row(L[0]);
        for (Index j = 1; j < sz; ++j) {
            out.row(off++) = (S - static_cast<double>(j) * X.row(L[j])) / std::sqrt(static_cast<double>(j) * static_cast<double>(j + 1));
            S += X.row(L[j]);
        }
    }
    const Mat rest = inner_->forward(Xq);
    out.conservativeResize(vectors_ + rest.rows(), k);
    out.bottomRows(rest.rows()) = rest;
    return out;
}

TwinReduction::Mat TwinReduction::backward(const Mat& Xh) {
    const Index k = Xh.cols();
    const Mat Yq = inner_->backward(Xh.bottomRows(Xh.rows() - vectors_));
    Mat y(n_, k);
    for (Index u = 0; u < n_; ++u) y.row(u) = Yq.row(tw_.cls[u]) * tw_.invsq[tw_.cls[u]];
    Index toff = 0;
    for (Index c = 0; c < tw_.m; ++c) {
        const Index sz = tw_.size(c);
        if (sz < 2) continue;
        const int* L = &tw_.members[tw_.start[c]];
        Eigen::RowVectorXd R = Eigen::RowVectorXd::Zero(k);  // sum_{j > i} c_j
        for (Index i = sz - 1; i >= 0; --i) {
            if (i >= 1) {
                const Eigen::RowVectorXd ci = Xh.row(toff + i - 1) / std::sqrt(static_cast<double>(i) * static_cast<double>(i + 1));
                y.row(L[i]) += R - static_cast<double>(i) * ci;
                R += ci;
            } else {
                y.row(L[0]) += R;
            }
        }
        toff += sz - 1;
    }
    return y;
}

const TwinReduction::Vec& TwinReduction::theta() {
    if (inner_->basisReport().frame) {  // a band frame has no eigenvalues
        theta_ = Vec(0);
        return theta_;
    }
    const Vec& rest = inner_->theta();  // may generate the basis
    if (thetaReady_) return theta_;
    Vec t(vectors_ + rest.size());
    Index off = 0;
    for (Index c = 0; c < tw_.m; ++c)
        if (tw_.size(c) >= 2) {
            t.segment(off, tw_.size(c) - 1).setConstant(tw_.lambda[c]);
            off += tw_.size(c) - 1;
        }
    t.segment(off, rest.size()) = rest;
    theta_ = std::move(t);
    thetaReady_ = true;
    return theta_;
}

BasisReport TwinReduction::basisReport() const {
    BasisReport r = inner_->basisReport();
    r.kept += vectors_;
    return r;
}

}  // namespace gsp::detail
