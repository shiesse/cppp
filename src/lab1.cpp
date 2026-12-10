#include "common.hpp"
#include "labs.hpp"

#include <cstdio>
#include <vector>

namespace cppp {
namespace {

void fill_vectors_sequential(std::vector<double>& a, std::vector<double>& b) {
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(i + 1);
        // Вариант 3 (нечётный): дробная степень и тригонометрические функции.
        a[i] = std::pow(x, 1.0 / 3.0) * std::cos(x);
        b[i] = std::pow(x, 1.0 / 2.0) * std::atan(x);
    }
}

void fill_vectors_parallel(std::vector<double>& a, std::vector<double>& b, int threads) {
    const long long n = static_cast<long long>(a.size());
#pragma omp parallel for num_threads(threads) schedule(static)
    for (long long i = 0; i < n; ++i) {
        const double x = static_cast<double>(i + 1);
        a[static_cast<std::size_t>(i)] = std::pow(x, 1.0 / 3.0) * std::cos(x);
        b[static_cast<std::size_t>(i)] = std::pow(x, 1.0 / 2.0) * std::atan(x);
    }
}

void add_sequential(const std::vector<double>& a, const std::vector<double>& b,
                    std::vector<double>& c) {
    for (std::size_t i = 0; i < a.size(); ++i) c[i] = a[i] + b[i];
}

void add_parallel_for(const std::vector<double>& a, const std::vector<double>& b,
                      std::vector<double>& c, int threads) {
    const long long n = static_cast<long long>(a.size());
#pragma omp parallel for num_threads(threads) schedule(static)
    for (long long i = 0; i < n; ++i) c[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i)] + b[static_cast<std::size_t>(i)];
}

void add_parallel_sections(const std::vector<double>& a, const std::vector<double>& b,
                           std::vector<double>& c, int threads) {
    const std::size_t n = a.size();
    const std::size_t q = n / 4;
#pragma omp parallel sections num_threads(threads)
    {
#pragma omp section
        for (std::size_t i = 0; i < q; ++i) c[i] = a[i] + b[i];
#pragma omp section
        for (std::size_t i = q; i < 2 * q; ++i) c[i] = a[i] + b[i];
#pragma omp section
        for (std::size_t i = 2 * q; i < 3 * q; ++i) c[i] = a[i] + b[i];
#pragma omp section
        for (std::size_t i = 3 * q; i < n; ++i) c[i] = a[i] + b[i];
    }
}

double sum_sequential(const std::vector<double>& values) {
    double result = 0.0;
    for (double value : values) result += value;
    return result;
}

double sum_reduction(const std::vector<double>& values, int threads) {
    double result = 0.0;
    const long long n = static_cast<long long>(values.size());
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+:result)
    for (long long i = 0; i < n; ++i) result += values[static_cast<std::size_t>(i)];
    return result;
}

double sum_critical(const std::vector<double>& values, int threads) {
    double result = 0.0;
    const long long n = static_cast<long long>(values.size());
#pragma omp parallel num_threads(threads)
    {
        double local = 0.0;
#pragma omp for nowait schedule(static)
        for (long long i = 0; i < n; ++i) local += values[static_cast<std::size_t>(i)];
#pragma omp critical(cppp_sum_critical)
        result += local;
    }
    return result;
}

void write_row(std::ofstream& out, const std::string& name, int threads, int n,
               const Stats& stats, double baseline, int repeats) {
    const double sp = speedup(baseline, stats.median_ms);
    write_csv_row(out, name, threads, n, stats, sp, sp / threads, repeats);
}

} // namespace

void run_hello(const Options& options) {
    const int threads = options.get_int("threads", 4);
    if (threads < 1) throw std::invalid_argument("--threads должен быть положительным");
    omp_set_dynamic(0);
    std::cout << "Максимум потоков OpenMP runtime: " << omp_get_max_threads()
              << "; доступных процессоров: " << omp_get_num_procs() << '\n';

    std::cout << "Сообщения через cout:\n";
#pragma omp parallel num_threads(threads)
    {
        std::ostringstream message;
        message << "Hello World! Привет от потока #" << omp_get_thread_num() << '\n';
#pragma omp critical(cppp_hello_cout)
        std::cout << message.str();
    }

    std::printf("Сообщения через printf:\n");
#pragma omp parallel num_threads(threads)
    {
        const int id = omp_get_thread_num();
#pragma omp critical(cppp_hello_printf)
        std::printf("Hello World! Привет от потока #%d\n", id);
    }
}

void run_lab1(const Options& options) {
    const std::vector<int> sizes = parse_int_list(options.get("sizes", "75000,100000,125000,150000"));
    const std::vector<int> threads = parse_int_list(options.get("threads", "2,3,4"));
    const int repeats = options.get_int("repeats", 20);
    const std::string output_path = options.get("out", "results/lab1.csv");
    ensure_parent_directory(output_path);
    std::ofstream out(output_path);
    if (!out) throw std::runtime_error("Не удалось создать CSV: " + output_path);
    out << "function,threads,N,median_ms,mean_ms,stddev_ms,min_ms,max_ms,speedup,efficiency,cost_ms,repeats\n";
    omp_set_dynamic(0);

    for (const int n : sizes) {
        std::cerr << "[ЛР1] N=" << n << '\n';
        std::vector<double> a(static_cast<std::size_t>(n));
        std::vector<double> b(static_cast<std::size_t>(n));
        std::vector<double> c(static_cast<std::size_t>(n));

        const Stats fill_seq = measure_ms(repeats, [&] { fill_vectors_sequential(a, b); });
        write_row(out, "fill-sequential", 1, n, fill_seq, fill_seq.median_ms, repeats);
        for (const int t : threads) {
            const Stats stats = measure_ms(repeats, [&] { fill_vectors_parallel(a, b, t); });
            write_row(out, "fill-openmp-for", t, n, stats, fill_seq.median_ms, repeats);
        }
        fill_vectors_sequential(a, b);

        const Stats add_seq = measure_ms(repeats, [&] { add_sequential(a, b, c); });
        write_row(out, "add-sequential", 1, n, add_seq, add_seq.median_ms, repeats);
        for (const int t : threads) {
            const Stats for_stats = measure_ms(repeats, [&] { add_parallel_for(a, b, c, t); });
            write_row(out, "add-openmp-for", t, n, for_stats, add_seq.median_ms, repeats);
            const Stats sections_stats = measure_ms(repeats, [&] { add_parallel_sections(a, b, c, t); });
            write_row(out, "add-openmp-sections", t, n, sections_stats, add_seq.median_ms, repeats);
        }

        add_sequential(a, b, c);
        const double checksum = sum_sequential(c);
        const Stats sum_seq = measure_ms(repeats, [&] { return sum_sequential(c); });
        write_row(out, "sum-sequential", 1, n, sum_seq, sum_seq.median_ms, repeats);
        for (const int t : threads) {
            const Stats reduction_stats = measure_ms(repeats, [&] { return sum_reduction(c, t); });
            write_row(out, "sum-openmp-reduction", t, n, reduction_stats, sum_seq.median_ms, repeats);
            const Stats critical_stats = measure_ms(repeats, [&] { return sum_critical(c, t); });
            write_row(out, "sum-openmp-critical", t, n, critical_stats, sum_seq.median_ms, repeats);
        }

        const auto all_sequential = [&]() {
            fill_vectors_sequential(a, b);
            add_sequential(a, b, c);
            return sum_sequential(c);
        };
        const Stats all_seq = measure_ms(repeats, all_sequential);
        write_row(out, "all-sequential", 1, n, all_seq, all_seq.median_ms, repeats);
        for (const int t : threads) {
            const Stats for_stats = measure_ms(repeats, [&] {
                fill_vectors_sequential(a, b);
                add_parallel_for(a, b, c, t);
                return sum_sequential(c);
            });
            write_row(out, "fill-seq+add-for+sum-seq", t, n, for_stats, all_seq.median_ms, repeats);
            const Stats sections_stats = measure_ms(repeats, [&] {
                fill_vectors_sequential(a, b);
                add_parallel_sections(a, b, c, t);
                return sum_sequential(c);
            });
            write_row(out, "fill-seq+sections+sum-seq", t, n, sections_stats, all_seq.median_ms, repeats);
            const Stats reduction_stats = measure_ms(repeats, [&] {
                fill_vectors_sequential(a, b);
                add_parallel_for(a, b, c, t);
                return sum_reduction(c, t);
            });
            write_row(out, "fill-seq+for+reduction", t, n, reduction_stats, all_seq.median_ms, repeats);
            const Stats critical_stats = measure_ms(repeats, [&] {
                fill_vectors_sequential(a, b);
                add_parallel_sections(a, b, c, t);
                return sum_critical(c, t);
            });
            write_row(out, "fill-seq+sections+critical", t, n, critical_stats, all_seq.median_ms, repeats);
        }
        out.flush();
        std::cout << "ЛР1: N=" << n << ", checksum=" << std::setprecision(10) << checksum << '\n';
    }
    std::cout << "Результаты ЛР1 записаны в " << output_path << '\n';
}

} // namespace cppp
