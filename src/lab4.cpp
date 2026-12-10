#include "common.hpp"
#include "image.hpp"
#include "labs.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <fstream>
#include <numeric>

namespace cppp {
namespace {

enum class FilterMode { Sequential, Parallel };

std::uint8_t to_byte(double value) {
    const long rounded = std::lround(value);
    return static_cast<std::uint8_t>(std::max(0L, std::min(255L, rounded)));
}

std::vector<double> gaussian_1d(int ksize) {
    const double sigma = std::max(0.8, 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8);
    const int radius = ksize / 2;
    std::vector<double> kernel(static_cast<std::size_t>(ksize));
    double total = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double weight = std::exp(-(i * i) / (2.0 * sigma * sigma));
        kernel[static_cast<std::size_t>(i + radius)] = weight;
        total += weight;
    }
    for (double& weight : kernel) weight /= total;
    return kernel;
}

Image box_filter(const Image& input, int ksize, FilterMode mode, int threads) {
    Image output(input.width, input.height);
    const int radius = ksize / 2;
    const double divisor = static_cast<double>(ksize) * ksize;
    auto process_row = [&](int y) {
        for (int x = 0; x < input.width; ++x) {
            double r = 0.0, g = 0.0, b = 0.0;
            for (int dy = -radius; dy <= radius; ++dy) {
                const int sy = std::max(0, std::min(input.height - 1, y + dy));
                for (int dx = -radius; dx <= radius; ++dx) {
                    const int sx = std::max(0, std::min(input.width - 1, x + dx));
                    const Pixel& p = input.at(sx, sy);
                    r += p.r; g += p.g; b += p.b;
                }
            }
            output.at(x, y) = Pixel{to_byte(r / divisor), to_byte(g / divisor), to_byte(b / divisor)};
        }
    };
    if (mode == FilterMode::Parallel) {
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int y = 0; y < input.height; ++y) process_row(y);
    } else {
        for (int y = 0; y < input.height; ++y) process_row(y);
    }
    return output;
}

Image gaussian_2d_filter(const Image& input, int ksize, FilterMode mode, int threads) {
    Image output(input.width, input.height);
    const std::vector<double> one_d = gaussian_1d(ksize);
    std::vector<double> kernel(static_cast<std::size_t>(ksize) * ksize);
    for (int dy = 0; dy < ksize; ++dy)
        for (int dx = 0; dx < ksize; ++dx)
            kernel[static_cast<std::size_t>(dy) * ksize + dx] = one_d[static_cast<std::size_t>(dy)] * one_d[static_cast<std::size_t>(dx)];
    const int radius = ksize / 2;
    auto process_row = [&](int y) {
        for (int x = 0; x < input.width; ++x) {
            double r = 0.0, g = 0.0, b = 0.0;
            for (int dy = -radius; dy <= radius; ++dy) {
                const int sy = std::max(0, std::min(input.height - 1, y + dy));
                for (int dx = -radius; dx <= radius; ++dx) {
                    const int sx = std::max(0, std::min(input.width - 1, x + dx));
                    const double weight = kernel[static_cast<std::size_t>(dy + radius) * ksize + dx + radius];
                    const Pixel& p = input.at(sx, sy);
                    r += p.r * weight; g += p.g * weight; b += p.b * weight;
                }
            }
            output.at(x, y) = Pixel{to_byte(r), to_byte(g), to_byte(b)};
        }
    };
    if (mode == FilterMode::Parallel) {
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int y = 0; y < input.height; ++y) process_row(y);
    } else {
        for (int y = 0; y < input.height; ++y) process_row(y);
    }
    return output;
}

Image gaussian_separable_filter(const Image& input, int ksize, FilterMode mode, int threads) {
    const std::vector<double> kernel = gaussian_1d(ksize);
    const int radius = ksize / 2;
    const std::size_t count = static_cast<std::size_t>(input.width) * input.height;
    std::vector<std::array<double, 3>> temporary(count);
    Image output(input.width, input.height);

    auto horizontal_row = [&](int y) {
        for (int x = 0; x < input.width; ++x) {
            std::array<double, 3> sum{0.0, 0.0, 0.0};
            for (int dx = -radius; dx <= radius; ++dx) {
                const int sx = std::max(0, std::min(input.width - 1, x + dx));
                const Pixel& p = input.at(sx, y);
                const double weight = kernel[static_cast<std::size_t>(dx + radius)];
                sum[0] += p.r * weight; sum[1] += p.g * weight; sum[2] += p.b * weight;
            }
            temporary[static_cast<std::size_t>(y) * input.width + x] = sum;
        }
    };
    auto vertical_row = [&](int y) {
        for (int x = 0; x < input.width; ++x) {
            std::array<double, 3> sum{0.0, 0.0, 0.0};
            for (int dy = -radius; dy <= radius; ++dy) {
                const int sy = std::max(0, std::min(input.height - 1, y + dy));
                const auto& p = temporary[static_cast<std::size_t>(sy) * input.width + x];
                const double weight = kernel[static_cast<std::size_t>(dy + radius)];
                sum[0] += p[0] * weight; sum[1] += p[1] * weight; sum[2] += p[2] * weight;
            }
            output.at(x, y) = Pixel{to_byte(sum[0]), to_byte(sum[1]), to_byte(sum[2])};
        }
    };

    if (mode == FilterMode::Parallel) {
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int y = 0; y < input.height; ++y) horizontal_row(y);
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int y = 0; y < input.height; ++y) vertical_row(y);
    } else {
        for (int y = 0; y < input.height; ++y) horizontal_row(y);
        for (int y = 0; y < input.height; ++y) vertical_row(y);
    }
    return output;
}

bool same_pixels(const Image& a, const Image& b) {
    if (a.width != b.width || a.height != b.height || a.pixels.size() != b.pixels.size()) return false;
    for (std::size_t i = 0; i < a.pixels.size(); ++i)
        if (a.pixels[i].r != b.pixels[i].r || a.pixels[i].g != b.pixels[i].g || a.pixels[i].b != b.pixels[i].b) return false;
    return true;
}

void write_filter_row(std::ofstream& out, const std::string& algorithm, const std::string& mode,
                      const Image& image, int ksize, int threads, const Stats& stats,
                      double baseline, int repeats) {
    const double sp = speedup(baseline, stats.median_ms);
    out << algorithm << ',' << mode << ',' << image.width << ',' << image.height << ',' << ksize << ',' << threads << ','
        << std::fixed << std::setprecision(6) << stats.median_ms << ',' << stats.mean_ms << ','
        << stats.stddev_ms << ',' << stats.min_ms << ',' << stats.max_ms << ',' << sp << ','
        << sp / threads << ',' << stats.median_ms * threads << ',' << repeats << '\n';
}

} // namespace

void run_make_image(const Options& options) {
    const std::string path = options.get("path", "assets/input.bmp");
    const int width = options.get_int("width", 640);
    const int height = options.get_int("height", 480);
    const int seed = options.get_int("seed", 3);
    const Image image = make_test_image(width, height, static_cast<unsigned>(seed));
    save_bmp(image, path);
    std::cout << "Создано синтетическое изображение " << path << " (" << width << 'x' << height << ")\n";
}

void run_lab4(const Options& options) {
    const std::string input_path = options.get("input", "assets/input.bmp");
    const std::string output_dir = options.get("output-dir", "output/lab4");
    const std::vector<int> ksizes = parse_int_list(options.get("ksizes", "3,5,7"));
    const std::vector<int> threads = parse_int_list(options.get("threads", "2,3,4"));
    const int repeats = options.get_int("repeats", 3);
    const std::string csv_path = options.get("out", "results/lab4.csv");
    Image input = load_bmp(input_path);
    for (int k : ksizes) if (k % 2 == 0) throw std::invalid_argument("Все значения --ksizes должны быть нечётными");
    ensure_parent_directory(csv_path);
    std::filesystem::create_directories(output_dir);
    std::ofstream out(csv_path);
    if (!out) throw std::runtime_error("Не удалось создать CSV: " + csv_path);
    out << "algorithm,mode,width,height,ksize,threads,median_ms,mean_ms,stddev_ms,min_ms,max_ms,speedup,efficiency,cost_ms,repeats\n";
    omp_set_dynamic(0);

    struct Algorithm {
        const char* name;
        Image (*function)(const Image&, int, FilterMode, int);
    };
    const std::array<Algorithm, 3> algorithms{{
        {"average-box", box_filter},
        {"gaussian-2d", gaussian_2d_filter},
        {"gaussian-separable", gaussian_separable_filter}
    }};

    for (const int ksize : ksizes) {
        for (const Algorithm& algorithm : algorithms) {
            std::cerr << "[ЛР4] " << algorithm.name << ", K=" << ksize << '\n';
            Image output;
            const Stats baseline = measure_ms(repeats, [&] { output = algorithm.function(input, ksize, FilterMode::Sequential, 1); });
            write_filter_row(out, algorithm.name, "sequential", input, ksize, 1, baseline, baseline.median_ms, repeats);
            const std::string stem = output_dir + "/" + std::string(algorithm.name) + "_k" + std::to_string(ksize);
            save_bmp(output, stem + "_seq.bmp");

            for (const int t : threads) {
                const Stats parallel = measure_ms(repeats, [&] { output = algorithm.function(input, ksize, FilterMode::Parallel, t); });
                const Image expected = load_bmp(stem + "_seq.bmp");
                if (!same_pixels(output, expected)) throw std::runtime_error(std::string("Последовательный и параллельный варианты не совпали: ") + algorithm.name);
                write_filter_row(out, algorithm.name, "parallel-static-rows", input, ksize, t,
                                 parallel, baseline.median_ms, repeats);
                if (t == threads.front()) save_bmp(output, stem + "_parallel.bmp");
            }
            out.flush();
        }
    }
    std::cout << "Результаты ЛР4 записаны в " << csv_path << "; изображения — " << output_dir << '\n';
}

} // namespace cppp
