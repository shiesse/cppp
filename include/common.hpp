#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <omp.h>

namespace cppp {

struct Options {
    std::map<std::string, std::string> values;

    Options(int argc, char** argv, int first) {
        for (int i = first; i < argc; ++i) {
            std::string key = argv[i];
            if (key.rfind("--", 0) != 0) {
                throw std::invalid_argument("Ожидался параметр вида --name, получено: " + key);
            }
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                values[key.substr(2)] = argv[++i];
            } else {
                values[key.substr(2)] = "true";
            }
        }
    }

    bool has(const std::string& key) const { return values.count(key) != 0; }

    std::string get(const std::string& key, const std::string& fallback) const {
        const auto it = values.find(key);
        return it == values.end() ? fallback : it->second;
    }

    int get_int(const std::string& key, int fallback) const {
        const auto it = values.find(key);
        if (it == values.end()) return fallback;
        std::size_t used = 0;
        const int result = std::stoi(it->second, &used);
        if (used != it->second.size()) throw std::invalid_argument("Некорректное целое значение --" + key);
        return result;
    }
};

inline std::vector<int> parse_int_list(const std::string& text) {
    std::vector<int> result;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) {
        if (token.empty()) continue;
        std::size_t used = 0;
        const int value = std::stoi(token, &used);
        if (used != token.size() || value <= 0) {
            throw std::invalid_argument("Некорректный список целых значений: " + text);
        }
        result.push_back(value);
    }
    if (result.empty()) throw std::invalid_argument("Список значений пуст: " + text);
    return result;
}

inline void ensure_parent_directory(const std::filesystem::path& path) {
    const auto parent = path.parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
}

struct Stats {
    double median_ms = 0.0;
    double mean_ms = 0.0;
    double stddev_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
};

inline volatile double benchmark_sink = 0.0;

namespace detail {
template <typename T>
inline void consume_result(const T& value) {
    if constexpr (std::is_arithmetic_v<T>) {
        benchmark_sink = benchmark_sink + static_cast<double>(value);
    }
}
} // namespace detail

template <typename Function>
Stats measure_ms(int repeats, Function&& function) {
    if (repeats < 1) throw std::invalid_argument("Число повторов должно быть не меньше 1");
    using Return = decltype(function());
    if constexpr (std::is_void_v<Return>) {
        function(); // прогрев
    } else {
        const auto warmup = function();
        detail::consume_result(warmup);
    }

    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(repeats));
    for (int i = 0; i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        if constexpr (std::is_void_v<Return>) {
            function();
            const auto stop = std::chrono::steady_clock::now();
            times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
        } else {
            const auto value = function();
            const auto stop = std::chrono::steady_clock::now();
            detail::consume_result(value);
            times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
        }
    }

    std::vector<double> ordered = times;
    std::sort(ordered.begin(), ordered.end());
    const double median = ordered.size() % 2 == 0
        ? (ordered[ordered.size() / 2 - 1] + ordered[ordered.size() / 2]) / 2.0
        : ordered[ordered.size() / 2];
    const double mean = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    double squared = 0.0;
    for (const double value : times) squared += (value - mean) * (value - mean);
    const double deviation = times.size() > 1 ? std::sqrt(squared / (times.size() - 1)) : 0.0;
    return {median, mean, deviation, ordered.front(), ordered.back()};
}

inline void write_csv_header(std::ofstream& out) {
    out << "function,threads,size,median_ms,mean_ms,stddev_ms,min_ms,max_ms,speedup,efficiency,cost_ms,repeats\n";
}

inline void write_csv_row(std::ofstream& out, const std::string& function, int threads,
                          long long size, const Stats& stats, double speedup,
                          double efficiency, int repeats) {
    out << function << ',' << threads << ',' << size << ','
        << std::fixed << std::setprecision(6)
        << stats.median_ms << ',' << stats.mean_ms << ',' << stats.stddev_ms << ','
        << stats.min_ms << ',' << stats.max_ms << ',' << speedup << ','
        << efficiency << ',' << stats.median_ms * threads << ',' << repeats << '\n';
}

inline double speedup(double baseline_ms, double measured_ms) {
    return measured_ms > 0.0 ? baseline_ms / measured_ms : 0.0;
}

inline std::string csv_safe(const std::string& value) {
    if (value.find_first_of(",\"\n") == std::string::npos) return value;
    std::string quoted = "\"";
    for (char c : value) quoted += c == '"' ? "\"\"" : std::string(1, c);
    return quoted + "\"";
}

} // namespace cppp
