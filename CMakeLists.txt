cmake_minimum_required(VERSION 3.16)
project(cppp_openmp_labs LANGUAGES CXX)

find_package(OpenMP REQUIRED)

add_executable(cppp
    src/main.cpp
    src/image.cpp
    src/lab1.cpp
    src/lab2.cpp
    src/lab3.cpp
    src/lab4.cpp
)
target_include_directories(cppp PRIVATE include)
target_compile_features(cppp PRIVATE cxx_std_17)
target_compile_options(cppp PRIVATE -O3 -DNDEBUG -Wall -Wextra -Wpedantic)
target_link_libraries(cppp PRIVATE OpenMP::OpenMP_CXX)
