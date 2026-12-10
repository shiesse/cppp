#include "common.hpp"
#include "image.hpp"
#include "labs.hpp"

#include <array>
#include <cstdlib>
#include <numeric>
#include <random>
#include <type_traits>

namespace cppp {
namespace {

template <typename T>
void bubble_sort(std::vector<T>& values) {
    for (std::size_t end = values.size(); end > 1; --end) {
        bool changed = false;
        for (std::size_t i = 1; i < end; ++i) {
            if (values[i - 1] > values[i]) {
                std::swap(values[i - 1], values[i]);
                changed = true;
            }
        }
        if (!changed) break;
    }
}

template <typename T>
void odd_even_sort_sequential(std::vector<T>& values) {
    int quiet_phases = 0;
    const int n = static_cast<int>(values.size());
    for (int phase = 0; phase < n && quiet_phases < 2; ++phase) {
        int swaps = 0;
        const int start = phase & 1;
        for (int i = start; i + 1 < n; i += 2) {
            if (values[static_cast<std::size_t>(i)] > values[static_cast<std::size_t>(i + 1)]) {
                std::swap(values[static_cast<std::size_t>(i)], values[static_cast<std::size_t>(i + 1)]);
                ++swaps;
            }
        }
        quiet_phases = swaps == 0 ? quiet_phases + 1 : 0;
    }
}

template <typename T>
void odd_even_sort_parallel(std::vector<T>& values, int threads) {
    int quiet_phases = 0;
    const long long n = static_cast<long long>(values.size());
    for (long long phase = 0; phase < n && quiet_phases < 2; ++phase) {
        int swaps = 0;
        const long long start = phase & 1LL;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+:swaps)
        for (long long i = start; i < n - 1; i += 2) {
            if (values[static_cast<std::size_t>(i)] > values[static_cast<std::size_t>(i + 1)]) {
                std::swap(values[static_cast<std::size_t>(i)], values[static_cast<std::size_t>(i + 1)]);
                ++swaps;
            }
        }
        quiet_phases = swaps == 0 ? quiet_phases + 1 : 0;
    }
}

template <typename T>
void shell_sort(std::vector<T>& values) {
    const int n = static_cast<int>(values.size());
    for (int gap = n / 2; gap > 0; gap /= 2) {
        for (int i = gap; i < n; ++i) {
            const T value = values[static_cast<std::size_t>(i)];
            int j = i;
            while (j >= gap && values[static_cast<std::size_t>(j - gap)] > value) {
                values[static_cast<std::size_t>(j)] = values[static_cast<std::size_t>(j - gap)];
                j -= gap;
            }
            values[static_cast<std::size_t>(j)] = value;
        }
    }
}

template <typename T>
void shell_sort_parallel(std::vector<T>& values, int threads) {
    const int n = static_cast<int>(values.size());
    for (int gap = n / 2; gap > 0; gap /= 2) {
        // Для фиксированного gap подпоследовательности с разными остатками
        // индекса по модулю gap не пересекаются и безопасны для параллельной обработки.
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int residue = 0; residue < gap; ++residue) {
            for (int i = residue + gap; i < n; i += gap) {
                const T value = values[static_cast<std::size_t>(i)];
                int j = i;
                while (j - gap >= residue && values[static_cast<std::size_t>(j - gap)] > value) {
                    values[static_cast<std::size_t>(j)] = values[static_cast<std::size_t>(j - gap)];
                    j -= gap;
                }
                values[static_cast<std::size_t>(j)] = value;
            }
        }
    }
}

template <typename T>
int qsort_compare(const void* left, const void* right) {
    const T a = *static_cast<const T*>(left);
    const T b = *static_cast<const T*>(right);
    return a < b ? -1 : (a > b ? 1 : 0);
}

template <typename T>
void qsort_sequential(std::vector<T>& values) {
    std::qsort(values.data(), values.size(), sizeof(T), qsort_compare<T>);
}

template <typename T>
int partition(std::vector<T>& values, int left, int right) {
    const T pivot = values[static_cast<std::size_t>(left + (right - left) / 2)];
    int i = left;
    int j = right;
    while (i <= j) {
        while (values[static_cast<std::size_t>(i)] < pivot) ++i;
        while (values[static_cast<std::size_t>(j)] > pivot) --j;
        if (i <= j) {
            std::swap(values[static_cast<std::size_t>(i)], values[static_cast<std::size_t>(j)]);
            ++i;
            --j;
        }
    }
    return i;
}

template <typename T>
void quick_sort_sequential_range(std::vector<T>& values, int left, int right) {
    if (left >= right) return;
    if (right - left < 2048) {
        std::sort(values.begin() + left, values.begin() + right + 1);
        return;
    }
    const int middle = partition(values, left, right);
    if (left < middle - 1) quick_sort_sequential_range(values, left, middle - 1);
    if (middle < right) quick_sort_sequential_range(values, middle, right);
}

template <typename T>
void quick_sort_sequential(std::vector<T>& values) {
    if (!values.empty()) quick_sort_sequential_range(values, 0, static_cast<int>(values.size()) - 1);
}

template <typename T>
void quick_sort_task(std::vector<T>& values, int left, int right) {
    if (left >= right) return;
    if (right - left < 2048) {
        std::sort(values.begin() + left, values.begin() + right + 1);
        return;
    }
    const int middle = partition(values, left, right);
    if (left < middle - 1) {
#pragma omp task shared(values) firstprivate(left, middle) if(middle - left > 4096)
        quick_sort_task(values, left, middle - 1);
    }
    if (middle < right) {
#pragma omp task shared(values) firstprivate(middle, right) if(right - middle > 4096)
        quick_sort_task(values, middle, right);
    }
#pragma omp taskwait
}

template <typename T>
void quick_sort_parallel(std::vector<T>& values, int threads) {
    if (values.empty()) return;
#pragma omp parallel num_threads(threads)
    {
#pragma omp single
        quick_sort_task(values, 0, static_cast<int>(values.size()) - 1);
    }
}

template <typename T, typename Function>
Stats measure_sort_ms(const std::vector<T>& original, int repeats, Function&& sort_function,
                      std::vector<T>& sorted_result) {
    std::vector<T> work(original.size());
    std::copy(original.begin(), original.end(), work.begin());
    sort_function(work); // прогрев
    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(repeats));
    for (int r = 0; r < repeats; ++r) {
        std::copy(original.begin(), original.end(), work.begin()); // одинаковые исходные данные; копирование не входит во время сортировки
        const auto start = std::chrono::steady_clock::now();
        sort_function(work);
        const auto stop = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    sorted_result = work;
    std::vector<double> ordered = times;
    std::sort(ordered.begin(), ordered.end());
    const double median = ordered.size() % 2 == 0
        ? (ordered[ordered.size() / 2 - 1] + ordered[ordered.size() / 2]) / 2.0
        : ordered[ordered.size() / 2];
    const double mean = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    double squared = 0.0;
    for (double value : times) squared += (value - mean) * (value - mean);
    const double deviation = times.size() > 1 ? std::sqrt(squared / (times.size() - 1)) : 0.0;
    return {median, mean, deviation, ordered.front(), ordered.back()};
}

void write_sort_row(std::ofstream& out, const std::string& algorithm, const std::string& type,
                    int n, int threads, const Stats& stats, double baseline, int repeats) {
    const double sp = speedup(baseline, stats.median_ms);
    out << algorithm << ',' << type << ',' << n << ',' << threads << ','
        << std::fixed << std::setprecision(6) << stats.median_ms << ',' << stats.mean_ms << ','
        << stats.stddev_ms << ',' << stats.min_ms << ',' << stats.max_ms << ',' << sp << ','
        << sp / threads << ',' << stats.median_ms * threads << ',' << repeats << '\n';
}

template <typename T>
std::vector<T> make_sort_data(int n, unsigned seed) {
    std::mt19937 generator(seed);
    std::vector<T> values(static_cast<std::size_t>(n));
    if constexpr (std::is_same_v<T, int>) {
        std::uniform_int_distribution<int> distribution(-100000, 100000);
        for (T& value : values) value = distribution(generator);
    } else {
        std::uniform_real_distribution<double> distribution(-1000.0, 1000.0);
        for (T& value : values) value = distribution(generator);
    }
    return values;
}

enum class MedianAlgorithm { StdSort, Shell };
enum class ParallelMode { Sequential, StaticRows, DynamicRows };

void sort_channel(std::vector<std::uint8_t>& values, MedianAlgorithm algorithm) {
    if (algorithm == MedianAlgorithm::StdSort) std::sort(values.begin(), values.end());
    else shell_sort(values);
}

void median_at(const Image& input, Image& output, int x, int y, int ksize,
               MedianAlgorithm algorithm, std::array<std::vector<std::uint8_t>, 3>& channel_values) {
    const int radius = ksize / 2;
    std::size_t position = 0;
    for (int dy = -radius; dy <= radius; ++dy) {
        const int sy = std::max(0, std::min(input.height - 1, y + dy));
        for (int dx = -radius; dx <= radius; ++dx) {
            const int sx = std::max(0, std::min(input.width - 1, x + dx));
            const Pixel& pixel = input.at(sx, sy);
            channel_values[0][position] = pixel.r;
            channel_values[1][position] = pixel.g;
            channel_values[2][position] = pixel.b;
            ++position;
        }
    }
    const std::size_t middle = position / 2;
    for (int channel = 0; channel < 3; ++channel) sort_channel(channel_values[static_cast<std::size_t>(channel)], algorithm);
    output.at(x, y) = Pixel{
        channel_values[0][middle], channel_values[1][middle], channel_values[2][middle]
    };
}

Image median_filter(const Image& input, int ksize, MedianAlgorithm algorithm,
                    ParallelMode mode, int threads) {
    if (ksize < 1 || ksize % 2 == 0) throw std::invalid_argument("Размер окна медианного фильтра должен быть нечётным");
    Image output(input.width, input.height);
    const std::size_t window_size = static_cast<std::size_t>(ksize) * ksize;
    if (mode == ParallelMode::Sequential) {
        std::array<std::vector<std::uint8_t>, 3> values{
            std::vector<std::uint8_t>(window_size), std::vector<std::uint8_t>(window_size), std::vector<std::uint8_t>(window_size)
        };
        for (int y = 0; y < input.height; ++y)
            for (int x = 0; x < input.width; ++x) median_at(input, output, x, y, ksize, algorithm, values);
    } else if (mode == ParallelMode::StaticRows) {
#pragma omp parallel num_threads(threads)
        {
            std::array<std::vector<std::uint8_t>, 3> values{
                std::vector<std::uint8_t>(window_size), std::vector<std::uint8_t>(window_size), std::vector<std::uint8_t>(window_size)
            };
#pragma omp for schedule(static)
            for (int y = 0; y < input.height; ++y)
                for (int x = 0; x < input.width; ++x) median_at(input, output, x, y, ksize, algorithm, values);
        }
    } else {
#pragma omp parallel num_threads(threads)
        {
            std::array<std::vector<std::uint8_t>, 3> values{
                std::vector<std::uint8_t>(window_size), std::vector<std::uint8_t>(window_size), std::vector<std::uint8_t>(window_size)
            };
#pragma omp for schedule(dynamic, 1)
            for (int y = 0; y < input.height; ++y)
                for (int x = 0; x < input.width; ++x) median_at(input, output, x, y, ksize, algorithm, values);
        }
    }
    return output;
}

std::string median_algorithm_name(MedianAlgorithm algorithm) {
    return algorithm == MedianAlgorithm::StdSort ? "median-std-sort" : "median-shell-sort";
}

std::string parallel_mode_name(ParallelMode mode) {
    switch (mode) {
        case ParallelMode::Sequential: return "sequential";
        case ParallelMode::StaticRows: return "parallel-static-rows";
        case ParallelMode::DynamicRows: return "parallel-dynamic-rows";
    }
    return "unknown";
}

bool same_pixels(const Image& a, const Image& b) {
    if (a.width != b.width || a.height != b.height || a.pixels.size() != b.pixels.size()) return false;
    for (std::size_t i = 0; i < a.pixels.size(); ++i) {
        if (a.pixels[i].r != b.pixels[i].r || a.pixels[i].g != b.pixels[i].g || a.pixels[i].b != b.pixels[i].b) return false;
    }
    return true;
}

void write_image_row(std::ofstream& out, const std::string& algorithm, const std::string& mode,
                     int width, int height, int ksize, int threads, const Stats& stats,
                     double baseline, int repeats) {
    const double sp = speedup(baseline, stats.median_ms);
    out << algorithm << ',' << mode << ',' << width << ',' << height << ',' << ksize << ',' << threads << ','
        << std::fixed << std::setprecision(6) << stats.median_ms << ',' << stats.mean_ms << ','
        << stats.stddev_ms << ',' << stats.min_ms << ',' << stats.max_ms << ',' << sp << ','
        << sp / threads << ',' << stats.median_ms * threads << ',' << repeats << '\n';
}

} // namespace

void run_lab3_sort(const Options& options) {
    const std::vector<int> sizes = parse_int_list(options.get("sizes", "512,1024,2048"));
    const std::vector<int> threads = parse_int_list(options.get("threads", "2,3,4"));
    const int repeats = options.get_int("repeats", 5);
    const int bubble_max = options.get_int("bubble-max", 10000);
    if (repeats < 1) throw std::invalid_argument("--repeats должен быть не меньше 1");
    const std::string path = options.get("out", "results/lab3_sort.csv");
    ensure_parent_directory(path);
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Не удалось создать CSV: " + path);
    out << "algorithm,type,N,threads,median_ms,mean_ms,stddev_ms,min_ms,max_ms,speedup,efficiency,cost_ms,repeats\n";
    omp_set_dynamic(0);

    for (const int n : sizes) {
        for (int type = 0; type < 2; ++type) {
            const std::string type_name = type == 0 ? "int" : "double";
            std::cerr << "[ЛР3/Сортировка] type=" << type_name << ", N=" << n << '\n';
            if (type == 0) {
                const auto original = make_sort_data<int>(n, 2026U + static_cast<unsigned>(n));
                std::vector<int> sorted;
                if (n <= bubble_max) {
                    const Stats stats = measure_sort_ms(original, repeats, [](auto& values) { bubble_sort(values); }, sorted);
                    if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка bubble sort int");
                    write_sort_row(out, "bubble-classic-sequential", type_name, n, 1, stats, stats.median_ms, repeats);
                } else {
                    std::cerr << "  bubble-classic пропущен: N > --bubble-max=" << bubble_max << " (O(N^2))\n";
                }
                const Stats odd_seq = measure_sort_ms(original, repeats, [](auto& values) { odd_even_sort_sequential(values); }, sorted);
                if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка odd-even sequential int");
                write_sort_row(out, "odd-even-sequential", type_name, n, 1, odd_seq, odd_seq.median_ms, repeats);
                for (const int t : threads) {
                    const Stats stats = measure_sort_ms(original, repeats, [t](auto& values) { odd_even_sort_parallel(values, t); }, sorted);
                    if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка odd-even parallel int");
                    write_sort_row(out, "odd-even-parallel", type_name, n, t, stats, odd_seq.median_ms, repeats);
                }
                const Stats shell_seq = measure_sort_ms(original, repeats, [](auto& values) { shell_sort(values); }, sorted);
                if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка Shell int");
                write_sort_row(out, "shell-sequential", type_name, n, 1, shell_seq, shell_seq.median_ms, repeats);
                for (const int t : threads) {
                    const Stats stats = measure_sort_ms(original, repeats, [t](auto& values) { shell_sort_parallel(values, t); }, sorted);
                    if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка Shell parallel int");
                    write_sort_row(out, "shell-parallel-residues", type_name, n, t, stats, shell_seq.median_ms, repeats);
                }
                const Stats qsort_stats = measure_sort_ms(original, repeats, [](auto& values) { qsort_sequential(values); }, sorted);
                if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка qsort int");
                write_sort_row(out, "qsort-sequential", type_name, n, 1, qsort_stats, qsort_stats.median_ms, repeats);
                const Stats quick_seq = measure_sort_ms(original, repeats, [](auto& values) { quick_sort_sequential(values); }, sorted);
                if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка quicksort sequential int");
                write_sort_row(out, "quicksort-sequential", type_name, n, 1, quick_seq, quick_seq.median_ms, repeats);
                for (const int t : threads) {
                    const Stats stats = measure_sort_ms(original, repeats, [t](auto& values) { quick_sort_parallel(values, t); }, sorted);
                    if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка quicksort-task int");
                    write_sort_row(out, "quicksort-openmp-tasks", type_name, n, t, stats, quick_seq.median_ms, repeats);
                }
            } else {
                const auto original = make_sort_data<double>(n, 3026U + static_cast<unsigned>(n));
                std::vector<double> sorted;
                if (n <= bubble_max) {
                    const Stats stats = measure_sort_ms(original, repeats, [](auto& values) { bubble_sort(values); }, sorted);
                    if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка bubble sort double");
                    write_sort_row(out, "bubble-classic-sequential", type_name, n, 1, stats, stats.median_ms, repeats);
                } else {
                    std::cerr << "  bubble-classic пропущен: N > --bubble-max=" << bubble_max << " (O(N^2))\n";
                }
                const Stats odd_seq = measure_sort_ms(original, repeats, [](auto& values) { odd_even_sort_sequential(values); }, sorted);
                if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка odd-even sequential double");
                write_sort_row(out, "odd-even-sequential", type_name, n, 1, odd_seq, odd_seq.median_ms, repeats);
                for (const int t : threads) {
                    const Stats stats = measure_sort_ms(original, repeats, [t](auto& values) { odd_even_sort_parallel(values, t); }, sorted);
                    if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка odd-even parallel double");
                    write_sort_row(out, "odd-even-parallel", type_name, n, t, stats, odd_seq.median_ms, repeats);
                }
                const Stats shell_seq = measure_sort_ms(original, repeats, [](auto& values) { shell_sort(values); }, sorted);
                if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка Shell double");
                write_sort_row(out, "shell-sequential", type_name, n, 1, shell_seq, shell_seq.median_ms, repeats);
                for (const int t : threads) {
                    const Stats stats = measure_sort_ms(original, repeats, [t](auto& values) { shell_sort_parallel(values, t); }, sorted);
                    if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка Shell parallel double");
                    write_sort_row(out, "shell-parallel-residues", type_name, n, t, stats, shell_seq.median_ms, repeats);
                }
                const Stats qsort_stats = measure_sort_ms(original, repeats, [](auto& values) { qsort_sequential(values); }, sorted);
                if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка qsort double");
                write_sort_row(out, "qsort-sequential", type_name, n, 1, qsort_stats, qsort_stats.median_ms, repeats);
                const Stats quick_seq = measure_sort_ms(original, repeats, [](auto& values) { quick_sort_sequential(values); }, sorted);
                if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка quicksort sequential double");
                write_sort_row(out, "quicksort-sequential", type_name, n, 1, quick_seq, quick_seq.median_ms, repeats);
                for (const int t : threads) {
                    const Stats stats = measure_sort_ms(original, repeats, [t](auto& values) { quick_sort_parallel(values, t); }, sorted);
                    if (!std::is_sorted(sorted.begin(), sorted.end())) throw std::runtime_error("Ошибка quicksort-task double");
                    write_sort_row(out, "quicksort-openmp-tasks", type_name, n, t, stats, quick_seq.median_ms, repeats);
                }
            }
            out.flush();
        }
    }
    std::cout << "Результаты сортировок записаны в " << path << '\n';
}

void run_lab3_image(const Options& options) {
    const std::string input_path = options.get("input", "assets/input.bmp");
    const std::string output_dir = options.get("output-dir", "output/lab3");
    const std::vector<int> ksizes = parse_int_list(options.get("ksizes", "3,5,7"));
    const std::vector<int> threads = parse_int_list(options.get("threads", "2,3,4"));
    const int repeats = options.get_int("repeats", 3);
    const std::string csv_path = options.get("out", "results/lab3_image.csv");
    Image input = load_bmp(input_path);
    ensure_parent_directory(csv_path);
    std::filesystem::create_directories(output_dir);
    std::ofstream out(csv_path);
    if (!out) throw std::runtime_error("Не удалось создать CSV: " + csv_path);
    out << "algorithm,mode,width,height,ksize,threads,median_ms,mean_ms,stddev_ms,min_ms,max_ms,speedup,efficiency,cost_ms,repeats\n";
    omp_set_dynamic(0);

    const std::array<MedianAlgorithm, 2> algorithms{MedianAlgorithm::StdSort, MedianAlgorithm::Shell};
    for (const int ksize : ksizes) {
        if (ksize % 2 == 0) throw std::invalid_argument("Все значения --ksizes должны быть нечётными");
        for (const MedianAlgorithm algorithm : algorithms) {
            const std::string name = median_algorithm_name(algorithm);
            std::cerr << "[ЛР3/Медианный фильтр] " << name << ", K=" << ksize << '\n';
            Image output;
            const Stats baseline = measure_ms(repeats, [&] { output = median_filter(input, ksize, algorithm, ParallelMode::Sequential, 1); });
            write_image_row(out, name, parallel_mode_name(ParallelMode::Sequential), input.width, input.height,
                            ksize, 1, baseline, baseline.median_ms, repeats);
            const std::string stem = output_dir + "/" + name + "_k" + std::to_string(ksize);
            save_bmp(output, stem + "_seq.bmp");

            for (const int t : threads) {
                const Stats static_stats = measure_ms(repeats, [&] { output = median_filter(input, ksize, algorithm, ParallelMode::StaticRows, t); });
                if (!same_pixels(output, load_bmp(stem + "_seq.bmp"))) throw std::runtime_error("Медианная фильтрация parallel(static) не совпала с sequential");
                write_image_row(out, name, parallel_mode_name(ParallelMode::StaticRows), input.width, input.height,
                                ksize, t, static_stats, baseline.median_ms, repeats);
                if (t == threads.front()) save_bmp(output, stem + "_static.bmp");

                const Stats dynamic_stats = measure_ms(repeats, [&] { output = median_filter(input, ksize, algorithm, ParallelMode::DynamicRows, t); });
                if (!same_pixels(output, load_bmp(stem + "_seq.bmp"))) throw std::runtime_error("Медианная фильтрация parallel(dynamic) не совпала с sequential");
                write_image_row(out, name, parallel_mode_name(ParallelMode::DynamicRows), input.width, input.height,
                                ksize, t, dynamic_stats, baseline.median_ms, repeats);
                if (t == threads.front()) save_bmp(output, stem + "_dynamic.bmp");
            }
            out.flush();
        }
    }
    std::cout << "Результаты фильтрации записаны в " << csv_path << "; изображения — " << output_dir << '\n';
}

} // namespace cppp
