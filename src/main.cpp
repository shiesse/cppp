#include "common.hpp"
#include "labs.hpp"

#include <exception>

namespace {
void print_help() {
    std::cout << R"(Комплект лабораторных работ по OpenMP, вариант 3

Сборка: make

Команды:
  ./build/cppp hello --threads 4
  ./build/cppp lab1 --sizes 75000,100000,125000,150000 --repeats 20 --out results/lab1.csv
  ./build/cppp lab2-pi --sizes 250000,500000,1000000,2000000 --repeats 20 --out results/lab2_pi.csv
  ./build/cppp lab2-mat --shapes 128x128x128,192x256x128 --repeats 5 --out results/lab2_matrix.csv
  ./build/cppp lab3-sort --sizes 512,1024,2048 --repeats 5 --out results/lab3_sort.csv
  ./build/cppp make-image --path assets/input.bmp --width 640 --height 480
  ./build/cppp lab3-image --input assets/input.bmp --ksizes 3,5,7 --threads 2 --repeats 3
  ./build/cppp lab4 --input assets/input.bmp --ksizes 3,5,7 --threads 2 --repeats 3

Для полного профиля замените параметры размеров/повторов согласно заданию; команды
по умолчанию ограничены умеренными объёмами, чтобы безопасно запускаться на обычном ПК.
)" << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "help") {
            print_help();
            return 0;
        }
        const std::string command = argv[1];
        const cppp::Options options(argc, argv, 2);
        if (command == "hello") cppp::run_hello(options);
        else if (command == "lab1") cppp::run_lab1(options);
        else if (command == "lab2-pi") cppp::run_lab2_pi(options);
        else if (command == "lab2-mat") cppp::run_lab2_matrix(options);
        else if (command == "lab3-sort") cppp::run_lab3_sort(options);
        else if (command == "lab3-image") cppp::run_lab3_image(options);
        else if (command == "lab4") cppp::run_lab4(options);
        else if (command == "make-image") cppp::run_make_image(options);
        else {
            std::cerr << "Неизвестная команда: " << command << "\n\n";
            print_help();
            return 2;
        }
    } catch (const std::exception& error) {
        std::cerr << "Ошибка: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
