#include "common.hpp"
#include "labs.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <tuple>

namespace cppp {
namespace {

// Интегрирование 4/(1+x^2) методом средних прямоугольников.
double pi_range(long long begin, long long end, double step) {
    double local = 0.0;
    for (long long i = begin; i < end; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * step;
        local += 4.0 / (1.0 + x * x);
    }
    return local;
}

double pi_sequential(long long steps) {
    const double step = 1.0 / static_cast<double>(steps);
    return pi_range(0, steps, step) * step;
}

enum class Schedule { Static, Dynamic, Guided };

double pi_openmp(long long steps, int threads, Schedule schedule) {
    const double step = 1.0 / static_cast<double>(steps);
    double sum = 0.0;
    if (schedule == Schedule::Static) {
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+:sum)
        for (long long i = 0; i < steps; ++i) {
            const double x = (static_cast<double>(i) + 0.5) * step;
            sum += 4.0 / (1.0 + x * x);
        }
    } else if (schedule == Schedule::Dynamic) {
#pragma omp parallel for num_threads(threads) schedule(dynamic, 64) reduction(+:sum)
        for (long long i = 0; i < steps; ++i) {
            const double x = (static_cast<double>(i) + 0.5) * step;
            sum += 4.0 / (1.0 + x * x);
        }
    } else {
#pragma omp parallel for num_threads(threads) schedule(guided) reduction(+:sum)
        for (long long i = 0; i < steps; ++i) {
            const double x = (static_cast<double>(i) + 0.5) * step;
            sum += 4.0 / (1.0 + x * x);
        }
    }
    return sum * step;
}

double pi_sections(long long steps, int threads) {
    const double step = 1.0 / static_cast<double>(steps);
    std::array<double, 4> partial{};
    const long long q = steps / 4;
#pragma omp parallel sections num_threads(threads)
    {
#pragma omp section
        partial[0] = pi_range(0, q, step);
#pragma omp section
        partial[1] = pi_range(q, 2 * q, step);
#pragma omp section
        partial[2] = pi_range(2 * q, 3 * q, step);
#pragma omp section
        partial[3] = pi_range(3 * q, steps, step);
    }
    return (partial[0] + partial[1] + partial[2] + partial[3]) * step;
}

// Предложенный параллельно-последовательный вариант: потоки получают
// непересекающиеся непрерывные диапазоны, каждый диапазон суммируется
// обычным последовательным циклом, затем частичные суммы объединяются.
double pi_parallel_sequential(long long steps, int threads) {
    const double step = 1.0 / static_cast<double>(steps);
    std::vector<double> partial(static_cast<std::size_t>(threads), 0.0);
#pragma omp parallel num_threads(threads)
    {
        const int tid = omp_get_thread_num();
        const int actual_threads = omp_get_num_threads();
        const long long begin = steps * tid / actual_threads;
        const long long end = steps * (tid + 1) / actual_threads;
        partial[static_cast<std::size_t>(tid)] = pi_range(begin, end, step);
    }
    double sum = 0.0;
    for (double value : partial) sum += value;
    return sum * step;
}

struct Shape { int m; int n; int k; std::string label; };

std::vector<Shape> parse_shapes(const std::string& text) {
    std::vector<Shape> shapes;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) {
        if (token.empty()) continue;
        std::replace(token.begin(), token.end(), 'X', 'x');
        std::stringstream item(token);
        std::string m, n, k, extra;
        if (!std::getline(item, m, 'x') || !std::getline(item, n, 'x') ||
            !std::getline(item, k, 'x') || std::getline(item, extra, 'x')) {
            throw std::invalid_argument("Формат --shapes: MxNxK,MxNxK; получено: " + token);
        }
        Shape shape{std::stoi(m), std::stoi(n), std::stoi(k), token};
        if (shape.m <= 0 || shape.n <= 0 || shape.k <= 0) throw std::invalid_argument("Размеры матриц должны быть положительными");
        shapes.push_back(shape);
    }
    if (shapes.empty()) throw std::invalid_argument("Список --shapes пуст");
    return shapes;
}

struct Matrix {
    int rows = 0;
    int cols = 0;
    std::vector<double> values;

    Matrix() = default;
    Matrix(int r, int c) : rows(r), cols(c), values(static_cast<std::size_t>(r) * c, 0.0) {}
    double& operator()(int r, int c) { return values[static_cast<std::size_t>(r) * cols + c]; }
    double operator()(int r, int c) const { return values[static_cast<std::size_t>(r) * cols + c]; }
};

void fill_matrices(Matrix& a, Matrix& b) {
    for (int i = 0; i < a.rows; ++i) {
        for (int j = 0; j < a.cols; ++j) {
            a(i, j) = std::sin((i + 1) * 0.013) * std::cos((j + 2) * 0.017) + ((i % 11) - (j % 7)) * 0.001;
        }
    }
    for (int i = 0; i < b.rows; ++i) {
        for (int j = 0; j < b.cols; ++j) {
            b(i, j) = std::cos((i + 3) * 0.019) * std::sin((j + 1) * 0.023) + ((i + j) % 9) * 0.002;
        }
    }
}

void fill_matrices_parallel(Matrix& a, Matrix& b, int threads) {
#pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
    for (int i = 0; i < a.rows; ++i) {
        for (int j = 0; j < a.cols; ++j) {
            a(i, j) = std::sin((i + 1) * 0.013) * std::cos((j + 2) * 0.017) + ((i % 11) - (j % 7)) * 0.001;
        }
    }
#pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
    for (int i = 0; i < b.rows; ++i) {
        for (int j = 0; j < b.cols; ++j) {
            b(i, j) = std::cos((i + 3) * 0.019) * std::sin((j + 1) * 0.023) + ((i + j) % 9) * 0.002;
        }
    }
}

void multiply_ijk(const Matrix& a, const Matrix& b, Matrix& c) {
    for (int i = 0; i < a.rows; ++i) {
        for (int j = 0; j < b.cols; ++j) {
            double sum = 0.0;
            for (int k = 0; k < a.cols; ++k) sum += a(i, k) * b(k, j);
            c(i, j) = sum;
        }
    }
}

void multiply_ijk_rows(const Matrix& a, const Matrix& b, Matrix& c, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < a.rows; ++i) {
        for (int j = 0; j < b.cols; ++j) {
            double sum = 0.0;
            for (int k = 0; k < a.cols; ++k) sum += a(i, k) * b(k, j);
            c(i, j) = sum;
        }
    }
}

void multiply_ijk_collapse_dynamic(const Matrix& a, const Matrix& b, Matrix& c, int threads) {
#pragma omp parallel for collapse(2) num_threads(threads) schedule(dynamic, 1)
    for (int i = 0; i < a.rows; ++i) {
        for (int j = 0; j < b.cols; ++j) {
            double sum = 0.0;
            for (int k = 0; k < a.cols; ++k) sum += a(i, k) * b(k, j);
            c(i, j) = sum;
        }
    }
}

void multiply_blocked(const Matrix& a, const Matrix& b, Matrix& c, int block_size) {
    for (int ii = 0; ii < a.rows; ii += block_size) {
        for (int jj = 0; jj < b.cols; jj += block_size) {
            const int i_end = std::min(ii + block_size, a.rows);
            const int j_end = std::min(jj + block_size, b.cols);
            for (int i = ii; i < i_end; ++i)
                for (int j = jj; j < j_end; ++j) c(i, j) = 0.0;
            for (int kk = 0; kk < a.cols; kk += block_size) {
                const int k_end = std::min(kk + block_size, a.cols);
                for (int i = ii; i < i_end; ++i)
                    for (int k = kk; k < k_end; ++k) {
                        const double left = a(i, k);
                        for (int j = jj; j < j_end; ++j) c(i, j) += left * b(k, j);
                    }
            }
        }
    }
}

void multiply_blocked_parallel(const Matrix& a, const Matrix& b, Matrix& c, int threads, int block_size) {
    const int blocks_m = (a.rows + block_size - 1) / block_size;
    const int blocks_k = (b.cols + block_size - 1) / block_size;
#pragma omp parallel for collapse(2) num_threads(threads) schedule(dynamic, 1)
    for (int bi = 0; bi < blocks_m; ++bi) {
        for (int bj = 0; bj < blocks_k; ++bj) {
            const int ii = bi * block_size;
            const int jj = bj * block_size;
            const int i_end = std::min(ii + block_size, a.rows);
            const int j_end = std::min(jj + block_size, b.cols);
            for (int i = ii; i < i_end; ++i)
                for (int j = jj; j < j_end; ++j) c(i, j) = 0.0;
            for (int kk = 0; kk < a.cols; kk += block_size) {
                const int k_end = std::min(kk + block_size, a.cols);
                for (int i = ii; i < i_end; ++i)
                    for (int k = kk; k < k_end; ++k) {
                        const double left = a(i, k);
                        for (int j = jj; j < j_end; ++j) c(i, j) += left * b(k, j);
                    }
            }
        }
    }
}

void clear_view(double* c, int sc, int n) {
    for (int i = 0; i < n; ++i) std::fill(c + static_cast<std::size_t>(i) * sc, c + static_cast<std::size_t>(i) * sc + n, 0.0);
}

void set_sum(const double* a, int sa, int ar, int ac, const double* b, int sb, int br, int bc,
             double* dst, int n, double sign_b) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            dst[static_cast<std::size_t>(i) * n + j] =
                a[static_cast<std::size_t>(ar + i) * sa + ac + j] +
                sign_b * b[static_cast<std::size_t>(br + i) * sb + bc + j];
        }
    }
}

void set_copy(const double* a, int sa, int ar, int ac, double* dst, int n) {
    for (int i = 0; i < n; ++i)
        std::copy(a + static_cast<std::size_t>(ar + i) * sa + ac,
                  a + static_cast<std::size_t>(ar + i) * sa + ac + n,
                  dst + static_cast<std::size_t>(i) * n);
}

void accumulate_quadrant(double* c, int sc, int cr, int cc, const double* m, int n, double sign) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            c[static_cast<std::size_t>(cr + i) * sc + cc + j] += sign * m[static_cast<std::size_t>(i) * n + j];
}

void strassen_view(const double* a, int sa, const double* b, int sb, double* c, int sc, int n) {
    clear_view(c, sc, n);
    constexpr int threshold = 64;
    if (n <= threshold) {
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < n; ++k) {
                const double left = a[static_cast<std::size_t>(i) * sa + k];
                for (int j = 0; j < n; ++j) c[static_cast<std::size_t>(i) * sc + j] += left * b[static_cast<std::size_t>(k) * sb + j];
            }
        return;
    }

    const int h = n / 2;
    std::vector<double> s1(static_cast<std::size_t>(h) * h);
    std::vector<double> s2(static_cast<std::size_t>(h) * h);
    std::vector<double> product(static_cast<std::size_t>(h) * h);

    // M1=(A11+A22)(B11+B22); C11+=M1, C22+=M1.
    set_sum(a, sa, 0, 0, a, sa, h, h, s1.data(), h, 1.0);
    set_sum(b, sb, 0, 0, b, sb, h, h, s2.data(), h, 1.0);
    strassen_view(s1.data(), h, s2.data(), h, product.data(), h, h);
    accumulate_quadrant(c, sc, 0, 0, product.data(), h, 1.0);
    accumulate_quadrant(c, sc, h, h, product.data(), h, 1.0);

    // M2=(A21+A22)B11; C21+=M2, C22-=M2.
    set_sum(a, sa, h, 0, a, sa, h, h, s1.data(), h, 1.0);
    strassen_view(s1.data(), h, b, sb, product.data(), h, h);
    accumulate_quadrant(c, sc, h, 0, product.data(), h, 1.0);
    accumulate_quadrant(c, sc, h, h, product.data(), h, -1.0);

    // M3=A11(B12-B22); C12+=M3, C22+=M3.
    set_sum(b, sb, 0, h, b, sb, h, h, s2.data(), h, -1.0);
    strassen_view(a, sa, s2.data(), h, product.data(), h, h);
    accumulate_quadrant(c, sc, 0, h, product.data(), h, 1.0);
    accumulate_quadrant(c, sc, h, h, product.data(), h, 1.0);

    // M4=A22(B21-B11); C11+=M4, C21+=M4.
    set_copy(a, sa, h, h, s1.data(), h);
    set_sum(b, sb, h, 0, b, sb, 0, 0, s2.data(), h, -1.0);
    strassen_view(s1.data(), h, s2.data(), h, product.data(), h, h);
    accumulate_quadrant(c, sc, 0, 0, product.data(), h, 1.0);
    accumulate_quadrant(c, sc, h, 0, product.data(), h, 1.0);

    // M5=(A11+A12)B22; C11-=M5, C12+=M5.
    set_sum(a, sa, 0, 0, a, sa, 0, h, s1.data(), h, 1.0);
    strassen_view(s1.data(), h, b + static_cast<std::size_t>(h) * sb + h, sb, product.data(), h, h);
    accumulate_quadrant(c, sc, 0, 0, product.data(), h, -1.0);
    accumulate_quadrant(c, sc, 0, h, product.data(), h, 1.0);

    // M6=(A21-A11)(B11+B12); C22+=M6.
    set_sum(a, sa, h, 0, a, sa, 0, 0, s1.data(), h, -1.0);
    set_sum(b, sb, 0, 0, b, sb, 0, h, s2.data(), h, 1.0);
    strassen_view(s1.data(), h, s2.data(), h, product.data(), h, h);
    accumulate_quadrant(c, sc, h, h, product.data(), h, 1.0);

    // M7=(A12-A22)(B21+B22); C11+=M7.
    set_sum(a, sa, 0, h, a, sa, h, h, s1.data(), h, -1.0);
    set_sum(b, sb, h, 0, b, sb, h, h, s2.data(), h, 1.0);
    strassen_view(s1.data(), h, s2.data(), h, product.data(), h, h);
    accumulate_quadrant(c, sc, 0, 0, product.data(), h, 1.0);
}

void multiply_strassen(const Matrix& a, const Matrix& b, Matrix& c) {
    const int largest = std::max({a.rows, a.cols, b.cols});
    int padded = 1;
    while (padded < largest) {
        if (padded > std::numeric_limits<int>::max() / 2) throw std::length_error("Слишком большая матрица для Strassen");
        padded *= 2;
    }
    std::vector<double> pa(static_cast<std::size_t>(padded) * padded, 0.0);
    std::vector<double> pb(static_cast<std::size_t>(padded) * padded, 0.0);
    std::vector<double> pc(static_cast<std::size_t>(padded) * padded, 0.0);
    for (int i = 0; i < a.rows; ++i)
        std::copy(a.values.begin() + static_cast<std::size_t>(i) * a.cols,
                  a.values.begin() + static_cast<std::size_t>(i + 1) * a.cols,
                  pa.begin() + static_cast<std::size_t>(i) * padded);
    for (int i = 0; i < b.rows; ++i)
        std::copy(b.values.begin() + static_cast<std::size_t>(i) * b.cols,
                  b.values.begin() + static_cast<std::size_t>(i + 1) * b.cols,
                  pb.begin() + static_cast<std::size_t>(i) * padded);
    strassen_view(pa.data(), padded, pb.data(), padded, pc.data(), padded, padded);
    for (int i = 0; i < a.rows; ++i)
        std::copy(pc.begin() + static_cast<std::size_t>(i) * padded,
                  pc.begin() + static_cast<std::size_t>(i) * padded + b.cols,
                  c.values.begin() + static_cast<std::size_t>(i) * c.cols);
}

void write_matrix_row(std::ofstream& out, const std::string& name, const Shape& shape,
                      int threads, const Stats& stats, double baseline, int repeats) {
    const double sp = speedup(baseline, stats.median_ms);
    out << name << ',' << shape.label << ',' << shape.m << ',' << shape.n << ',' << shape.k << ',' << threads << ','
        << std::fixed << std::setprecision(6) << stats.median_ms << ',' << stats.mean_ms << ','
        << stats.stddev_ms << ',' << stats.min_ms << ',' << stats.max_ms << ',' << sp << ','
        << sp / threads << ',' << stats.median_ms * threads << ',' << repeats << '\n';
}

double max_difference(const Matrix& a, const Matrix& b) {
    double maximum = 0.0;
    for (std::size_t i = 0; i < a.values.size(); ++i) maximum = std::max(maximum, std::abs(a.values[i] - b.values[i]));
    return maximum;
}

} // namespace

void run_lab2_pi(const Options& options) {
    const std::vector<int> sizes = parse_int_list(options.get("sizes", "250000,500000,1000000,2000000"));
    const std::vector<int> threads = parse_int_list(options.get("threads", "2,3,4"));
    const int repeats = options.get_int("repeats", 20);
    const std::string path = options.get("out", "results/lab2_pi.csv");
    ensure_parent_directory(path);
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Не удалось создать CSV: " + path);
    out << "function,threads,num_steps,median_ms,mean_ms,stddev_ms,min_ms,max_ms,speedup,efficiency,cost_ms,repeats,pi,abs_error\n";
    omp_set_dynamic(0);

    for (const int n : sizes) {
        std::cerr << "[ЛР2/Pi] num_steps=" << n << '\n';
        const Stats baseline = measure_ms(repeats, [&] { return pi_sequential(n); });
        const double pi_value = pi_sequential(n);
        const double baseline_sp = 1.0;
        write_csv_row(out, "sequential", 1, n, baseline, baseline_sp, 1.0, repeats);
        // Для Pi сохраняем вычисленное значение и абсолютную ошибку отдельными столбцами.
        out.seekp(-1, std::ios_base::cur);
        out << ',' << std::setprecision(15) << pi_value << ',' << std::abs(pi_value - std::acos(-1.0)) << '\n';

        const std::array<std::pair<const char*, Schedule>, 3> schedules{{
            {"for-static", Schedule::Static}, {"for-dynamic", Schedule::Dynamic}, {"for-guided", Schedule::Guided}
        }};
        for (const auto& entry : schedules) {
            for (const int t : threads) {
                const Stats stats = measure_ms(repeats, [&] { return pi_openmp(n, t, entry.second); });
                const double value = pi_openmp(n, t, entry.second);
                const double sp = speedup(baseline.median_ms, stats.median_ms);
                out << entry.first << ',' << t << ',' << n << ',' << std::fixed << std::setprecision(6)
                    << stats.median_ms << ',' << stats.mean_ms << ',' << stats.stddev_ms << ','
                    << stats.min_ms << ',' << stats.max_ms << ',' << sp << ',' << sp / t << ','
                    << stats.median_ms * t << ',' << repeats << ',' << std::setprecision(15)
                    << value << ',' << std::abs(value - std::acos(-1.0)) << '\n';
            }
        }
        for (const int t : threads) {
            const Stats section_stats = measure_ms(repeats, [&] { return pi_sections(n, t); });
            const double section_value = pi_sections(n, t);
            const double section_sp = speedup(baseline.median_ms, section_stats.median_ms);
            out << "sections," << t << ',' << n << ',' << std::fixed << std::setprecision(6)
                << section_stats.median_ms << ',' << section_stats.mean_ms << ',' << section_stats.stddev_ms << ','
                << section_stats.min_ms << ',' << section_stats.max_ms << ',' << section_sp << ',' << section_sp / t << ','
                << section_stats.median_ms * t << ',' << repeats << ',' << std::setprecision(15)
                << section_value << ',' << std::abs(section_value - std::acos(-1.0)) << '\n';

            const Stats custom_stats = measure_ms(repeats, [&] { return pi_parallel_sequential(n, t); });
            const double custom_value = pi_parallel_sequential(n, t);
            const double custom_sp = speedup(baseline.median_ms, custom_stats.median_ms);
            out << "parallel-sequential-chunks," << t << ',' << n << ',' << std::fixed << std::setprecision(6)
                << custom_stats.median_ms << ',' << custom_stats.mean_ms << ',' << custom_stats.stddev_ms << ','
                << custom_stats.min_ms << ',' << custom_stats.max_ms << ',' << custom_sp << ',' << custom_sp / t << ','
                << custom_stats.median_ms * t << ',' << repeats << ',' << std::setprecision(15)
                << custom_value << ',' << std::abs(custom_value - std::acos(-1.0)) << '\n';
        }
        out.flush();
        std::cout << "Pi(" << n << ")=" << std::setprecision(15) << pi_value << '\n';
    }
    std::cout << "Результаты вычисления Pi записаны в " << path << '\n';
}

void run_lab2_matrix(const Options& options) {
    const std::vector<Shape> shapes = parse_shapes(options.get("shapes", "128x128x128,192x256x128,256x128x256,192x192x192"));
    const std::vector<int> threads = parse_int_list(options.get("threads", "2,3,4"));
    const int repeats = options.get_int("repeats", 5);
    const int block_size = options.get_int("block", 32);
    const std::string path = options.get("out", "results/lab2_matrix.csv");
    if (block_size < 1) throw std::invalid_argument("--block должен быть положительным");
    ensure_parent_directory(path);
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Не удалось создать CSV: " + path);
    out << "function,dataset,M,N,K,threads,median_ms,mean_ms,stddev_ms,min_ms,max_ms,speedup,efficiency,cost_ms,repeats\n";
    omp_set_dynamic(0);

    for (const Shape& shape : shapes) {
        std::cerr << "[ЛР2/Матрицы] " << shape.label << '\n';
        Matrix a(shape.m, shape.n);
        Matrix b(shape.n, shape.k);
        Matrix c(shape.m, shape.k);
        const long long element_count = static_cast<long long>(shape.m) * shape.n +
                                        static_cast<long long>(shape.n) * shape.k;
        const Stats fill_seq = measure_ms(repeats, [&] { fill_matrices(a, b); });
        write_matrix_row(out, "fill-sequential", shape, 1, fill_seq, fill_seq.median_ms, repeats);
        for (const int t : threads) {
            const Stats fill_par = measure_ms(repeats, [&] { fill_matrices_parallel(a, b, t); });
            write_matrix_row(out, "fill-openmp-striped", shape, t, fill_par, fill_seq.median_ms, repeats);
        }
        fill_matrices(a, b);

        const Stats baseline = measure_ms(repeats, [&] { multiply_ijk(a, b, c); });
        write_matrix_row(out, "ijk-sequential", shape, 1, baseline, baseline.median_ms, repeats);
        Matrix reference(shape.m, shape.k);
        multiply_ijk(a, b, reference);
        const Stats blocked = measure_ms(repeats, [&] { multiply_blocked(a, b, c, block_size); });
        write_matrix_row(out, "blocked-sequential", shape, 1, blocked, blocked.median_ms, repeats);
        for (const int t : threads) {
            const Stats row_stats = measure_ms(repeats, [&] { multiply_ijk_rows(a, b, c, t); });
            write_matrix_row(out, "ijk-openmp-rows", shape, t, row_stats, baseline.median_ms, repeats);
            const Stats collapse_stats = measure_ms(repeats, [&] { multiply_ijk_collapse_dynamic(a, b, c, t); });
            write_matrix_row(out, "ijk-collapse-dynamic", shape, t, collapse_stats, baseline.median_ms, repeats);
            const Stats block_stats = measure_ms(repeats, [&] { multiply_blocked_parallel(a, b, c, t, block_size); });
            write_matrix_row(out, "blocked-openmp-tiles", shape, t, block_stats, blocked.median_ms, repeats);
        }

        // Strassen работает с дополнением матриц нулями до ближайшей степени двойки.
        const Stats strassen = measure_ms(repeats, [&] { multiply_strassen(a, b, c); });
        write_matrix_row(out, "strassen-sequential", shape, 1, strassen, strassen.median_ms, repeats);

        // Проверка на каждом наборе ограничена оценкой O(M*N*K), чтобы не добавлять
        // второй полный кубический проход к длительным большим экспериментам.
        const long double operations = static_cast<long double>(shape.m) * shape.n * shape.k;
        double max_error = std::numeric_limits<double>::quiet_NaN();
        if (operations <= 100000000.0L) {
            max_error = max_difference(reference, c);
            if (max_error > 1e-7) throw std::runtime_error("Ошибка проверки Strassen/умножения для " + shape.label);
        }
        out.flush();
        std::cout << "ЛР2 матрицы " << shape.label << ": A*B = " << shape.m << 'x' << shape.k
                  << ", элементов входа=" << element_count;
        if (std::isfinite(max_error)) std::cout << ", max|C_ref-C_strassen|=" << max_error;
        else std::cout << ", проверка полной матрицы пропущена из-за размера";
        std::cout << '\n';
    }
    std::cout << "Результаты умножения матриц записаны в " << path << '\n';
}

} // namespace cppp
