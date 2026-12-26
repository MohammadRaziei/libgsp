#ifndef LIBGSP_VERTEXITERATOR_H
#define LIBGSP_VERTEXITERATOR_H
#pragma once

#include <iterator>
#include <cstddef>

#include "libgsp/VertexGraph.h"


namespace gsp {
namespace detail {

template <bool is_const>
class TemplateVertexIteratorIsConst {
public:
    using iterator_category = std::random_access_iterator_tag;
    using value_type        = Node;
    using difference_type   = std::ptrdiff_t;
    using graph_type   = std::conditional_t<is_const, const VertexGraph, VertexGraph>;

    // A graph holds no Node objects, so `*it` makes one and gives it by value: nothing can dangle. Writing
    // node.coord still reaches a non-const graph. By the letter of C++17 such an iterator is only an input iterator;
    // it says random access (like std::vector<bool>) so that jumps stay O(1) and std::reverse_iterator works.
    using reference = Node;
    struct pointer {  // what `it->` needs: a node that lives to the end of the expression
        Node node;
        Node* operator->() { return &node; }
    };

    TemplateVertexIteratorIsConst() = default;

    explicit TemplateVertexIteratorIsConst(graph_type* graph, int64_t index = 0)
        : graph_(graph), index_(index) {
    }


    // Dereference operator (non-const) - only for non-const GraphT
    reference operator*() const { return node(); }
    pointer operator->() const { return pointer{node()}; }

    // Pre-increment
    TemplateVertexIteratorIsConst& operator++() {
        ++index_;
        return *this;
    }

    // Post-increment
    TemplateVertexIteratorIsConst operator++(int) {
        TemplateVertexIteratorIsConst tmp = *this;
        ++(*this);
        return tmp;
    }

    // Pre-decrement
    TemplateVertexIteratorIsConst& operator--() {
        --index_;
        return *this;
    }

    // Post-decrement
    TemplateVertexIteratorIsConst operator--(int) {
        TemplateVertexIteratorIsConst tmp = *this;
        --(*this);
        return tmp;
    }

    // Arithmetic operators
    TemplateVertexIteratorIsConst& operator+=(difference_type n) {
        index_ += static_cast<int64_t>(n);
        return *this;
    }

    TemplateVertexIteratorIsConst& operator-=(difference_type n) {
        index_ -= static_cast<int64_t>(n);
        return *this;
    }

    TemplateVertexIteratorIsConst operator+(difference_type n) const {
        TemplateVertexIteratorIsConst tmp = *this;
        tmp += n;
        return tmp;
    }

    TemplateVertexIteratorIsConst operator-(difference_type n) const {
        TemplateVertexIteratorIsConst tmp = *this;
        tmp -= n;
        return tmp;
    }

    // Iterator difference
    difference_type operator-(const TemplateVertexIteratorIsConst& other) const {
        ensureSameGraph(other);
        return static_cast<difference_type>(index_ - other.index_);
    }

    // Subscript operator (returns a value, like your original)
    value_type operator[](difference_type n) const {
        ensureGraph();
        const int64_t new_index = index_ + static_cast<int64_t>(n);
        const int64_t nn = numNodesSigned();

        if (new_index < 0 || new_index >= nn) {
            throw std::out_of_range("TemplateVertexIterator subscript out of range");
        }

        const uint32_t ui = static_cast<uint32_t>(new_index);
        return value_type(ui, graph_->coord(ui), graph_->name(ui));
    }

    // Comparisons
    bool operator==(const TemplateVertexIteratorIsConst& other) const {
        return graph_ == other.graph_ && index_ == other.index_;
    }
    bool operator!=(const TemplateVertexIteratorIsConst& other) const { return !(*this == other); }

    bool operator<(const TemplateVertexIteratorIsConst& other) const {
        ensureSameGraph(other);
        return index_ < other.index_;
    }
    bool operator<=(const TemplateVertexIteratorIsConst& other) const {
        ensureSameGraph(other);
        return index_ <= other.index_;
    }
    bool operator>(const TemplateVertexIteratorIsConst& other) const {
        ensureSameGraph(other);
        return index_ > other.index_;
    }
    bool operator>=(const TemplateVertexIteratorIsConst& other) const {
        ensureSameGraph(other);
        return index_ >= other.index_;
    }

    // Conversion: non-const iterator -> const iterator
    template <class T = graph_type, std::enable_if_t<!std::is_const_v<T>, int> = 0>
    operator TemplateVertexIteratorIsConst<true>() const {
        return TemplateVertexIteratorIsConst<true>(graph_, index_);
    }

    const graph_type* graph() const { return graph_; }
    int64_t index() const { return index_; }

protected:
    graph_type* graph_ = nullptr;
    int64_t index_ = 0;

    void ensureGraph() const {
        if (!graph_) {
            throw std::logic_error("TemplateVertexIterator has null graph pointer");
        }
    }

    int64_t numNodesSigned() const {
        // Convert once to signed to do safe range checks with index_
        return static_cast<int64_t>(graph_->numNodes());
    }

    void ensureSameGraph(const TemplateVertexIteratorIsConst& other) const {
        if (graph_ != other.graph_) {
            throw std::invalid_argument("Cannot operate on iterators from different graphs");
        }
    }

    Node node() const {
        ensureGraph();
        if (index_ < 0 || index_ >= numNodesSigned()) throw std::out_of_range("TemplateVertexIterator out of range");
        const auto i = static_cast<uint32_t>(index_);
        return Node(i, graph_->coord(i), graph_->name(i));
    }
};

// Not std::reverse_iterator: in C++17 libc++ takes its operator-> from the address of *it, which a value has not.
template <class It>
class ReverseVertexIterator {
public:
    using iterator_category = typename It::iterator_category;
    using value_type        = typename It::value_type;
    using difference_type   = typename It::difference_type;
    using pointer           = typename It::pointer;
    using reference         = typename It::reference;

    ReverseVertexIterator() = default;
    /// As std::reverse_iterator: gives the node before `base`.
    explicit ReverseVertexIterator(const It& base) : current_(base) { --current_; }

    // non-const iterator -> const iterator
    template <class Other, std::enable_if_t<!std::is_same_v<Other, It> && std::is_convertible_v<Other, It>, int> = 0>
    ReverseVertexIterator(const ReverseVertexIterator<Other>& other) : ReverseVertexIterator(It(other.base())) {}

    It base() const {
        It it = current_;
        ++it;
        return it;
    }

    reference operator*() const { return *current_; }
    pointer operator->() const { return current_.operator->(); }
    value_type operator[](difference_type n) const { return *(*this + n); }

    ReverseVertexIterator& operator++() { --current_; return *this; }
    ReverseVertexIterator& operator--() { ++current_; return *this; }
    ReverseVertexIterator operator++(int) { auto old = *this; ++(*this); return old; }
    ReverseVertexIterator operator--(int) { auto old = *this; --(*this); return old; }
    ReverseVertexIterator& operator+=(difference_type n) { current_ -= n; return *this; }
    ReverseVertexIterator& operator-=(difference_type n) { current_ += n; return *this; }
    ReverseVertexIterator operator+(difference_type n) const { auto it = *this; it += n; return it; }
    ReverseVertexIterator operator-(difference_type n) const { auto it = *this; it -= n; return it; }
    difference_type operator-(const ReverseVertexIterator& o) const { return o.current_ - current_; }

    bool operator==(const ReverseVertexIterator& o) const { return current_ == o.current_; }
    bool operator!=(const ReverseVertexIterator& o) const { return !(*this == o); }
    bool operator<(const ReverseVertexIterator& o) const { return o.current_ < current_; }
    bool operator>(const ReverseVertexIterator& o) const { return o < *this; }
    bool operator<=(const ReverseVertexIterator& o) const { return !(o < *this); }
    bool operator>=(const ReverseVertexIterator& o) const { return !(*this < o); }

private:
    It current_;
};

} // namespace detail

//
//class VertexIterator : public detail::TemplateVertexIteratorIsConst<false> {
//    using Base = detail::TemplateVertexIterator<false>;
//public:
//    using Base::Base; // Inherit constructors
//};
//
//class ConstVertexIterator : public detail::TemplateVertexIterator<true> {
//    using Base = detail::TemplateVertexIterator<true>;
//public:
//    using Base::Base;
//
//    // Conversion ctor: VertexIterator -> ConstVertexIterator
//    ConstVertexIterator(const gsp::VertexIterator& other)
//            : Base(other.graph(), other.index()) {
//    }
//
//    // Assignment: VertexIterator -> ConstVertexIterator
//    ConstVertexIterator& operator=(const gsp::VertexIterator& other) {
//        this->graph_ = other.graph();
//        this->index_ = other.index();
//        this->updateCurrent();
//        return *this;
//    }
//};

} // namespace gsp

#endif // LIBGSP_VERTEXITERATOR_H