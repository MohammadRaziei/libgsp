#ifndef LIBGSP_SIGNAL_SET_H
#define LIBGSP_SIGNAL_SET_H
#pragma once

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "libgsp/Signal.h"

namespace gsp {

// An ordered set of named signals, reached by position or by name. A signal added without a name gets the
// first free one of s0, s1, ... counting from its position.
template <class T = double>
class SignalSet {
public:
    using Item = std::pair<std::string, gsp::Signal<T>>;

    SignalSet() = default;
    SignalSet(std::initializer_list<gsp::Signal<T>> signals) {
        for (const auto& s : signals) add(s);
    }
    SignalSet(std::initializer_list<Item> items) {
        for (const auto& item : items) add(item.first, item.second);
    }

    void add(gsp::Signal<T> signal) {
        std::size_t i = items_.size();
        while (contains("s" + std::to_string(i))) ++i;
        add("s" + std::to_string(i), std::move(signal));
    }
    void add(std::string name, gsp::Signal<T> signal) {
        if (contains(name)) throw std::invalid_argument("SignalSet: duplicate name " + name);
        items_.emplace_back(std::move(name), std::move(signal));
    }

    const gsp::Signal<T>& operator[](std::size_t index) const { return items_.at(index).second; }
    const gsp::Signal<T>& operator[](const std::string& name) const {
        for (const auto& item : items_)
            if (item.first == name) return item.second;
        throw std::out_of_range("SignalSet: no signal " + name);
    }
    // without it, set[0] is ambiguous between a position and a null C string
    const gsp::Signal<T>& operator[](int index) const { return (*this)[static_cast<std::size_t>(index)]; }
    const gsp::Signal<T>& operator[](const char* name) const { return (*this)[std::string(name)]; }

    const std::string& name(std::size_t index) const { return items_.at(index).first; }
    bool contains(const std::string& name) const {
        for (const auto& item : items_)
            if (item.first == name) return true;
        return false;
    }
    std::size_t size() const { return items_.size(); }
    bool empty() const { return items_.empty(); }
    auto begin() const { return items_.begin(); }
    auto end() const { return items_.end(); }

private:
    std::vector<Item> items_;
};

}  // namespace gsp
#endif  // LIBGSP_SIGNAL_SET_H
