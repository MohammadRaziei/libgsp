#ifndef LIBGSP_SIGNAL_IO_H
#define LIBGSP_SIGNAL_IO_H
#pragma once

// Saving and loading named signals, with or without a graph. A file of signals alone is a .gsp file;
// loadSignals() also reads the signals saved along with a graph (.gsp or .graphml). See GraphIO.h for graphs.

#include <filesystem>
#include <string>
#include <type_traits>
#include <vector>

#include "libgsp/SignalSet.h"
#include "libgsp/utils/Export.h"

namespace gsp::io {

// A signal as a file holds it. float values are exact in the double signal; `single` says to write them as float.
struct StoredSignal {
    std::string name;
    gsp::Signal<double> signal;
    bool single = false;
};

// All signals of a file have the same length and names of their own.
GSP_API void writeSignals(const std::filesystem::path& path, const std::vector<StoredSignal>& signals);
GSP_API std::vector<StoredSignal> readStoredSignals(const std::filesystem::path& path);

namespace detail {
template <class T>
std::vector<StoredSignal> stored(const gsp::SignalSet<T>& set) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>, "signals are saved as float or double");
    std::vector<StoredSignal> out;
    for (const auto& [name, signal] : set)
        out.push_back({name, signal.template astype<double>(), std::is_same_v<T, float>});
    return out;
}
}  // namespace detail

inline void saveSignals(const std::filesystem::path& path, const gsp::SignalSet<double>& signals) {
    writeSignals(path, detail::stored(signals));
}
inline void saveSignals(const std::filesystem::path& path, const gsp::SignalSet<float>& signals) {
    writeSignals(path, detail::stored(signals));
}

// The signals of a file, converted to T when stored with another type.
template <class T = double>
gsp::SignalSet<T> loadSignals(const std::filesystem::path& path) {
    gsp::SignalSet<T> set;
    for (const auto& s : readStoredSignals(path)) set.add(s.name, s.signal.template astype<T>());
    return set;
}

}  // namespace gsp::io
#endif  // LIBGSP_SIGNAL_IO_H
