cmake_minimum_required(VERSION 3.14)
project(ShogiEngine CXX)
find_package(Threads REQUIRED)
include(CheckCXXCompilerFlag)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (default Release for engine speed)" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(SHOGIAI_MARCH_NATIVE "Enable host SIMD instructions (-march=native) for NNUE speed" ON)

# Warnings & optimization defaults
if(MSVC)
    add_compile_options(/W3)
    if(SHOGIAI_MARCH_NATIVE)
        check_cxx_compiler_flag("/arch:AVX2" COMPILER_SUPPORTS_ARCH_AVX2)
        if(COMPILER_SUPPORTS_ARCH_AVX2)
            add_compile_options(/arch:AVX2)
        endif()
    endif()
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
    if(SHOGIAI_MARCH_NATIVE)
        check_cxx_compiler_flag("-march=native" COMPILER_SUPPORTS_MARCH_NATIVE)
        if(COMPILER_SUPPORTS_MARCH_NATIVE)
            add_compile_options(-march=native)
        endif()
        if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            # Avoid MinGW-w64 GCC PR65782 / PR54412 (.seh_savexmm %xmm16+ & ZMM SEH spills)
            add_compile_options(-mno-avx512f)
        endif()
    endif()
endif()

# ---- Engine library (shared between engine, book tools, benchmark, and tests) ----
add_library(shogi_core STATIC
    src/board.cpp
    src/movegen.cpp
    src/eval.cpp
    src/search.cpp
    src/usi_proc.cpp
    src/winrate_book.cpp
)
target_include_directories(shogi_core PUBLIC src)
target_compile_definitions(shogi_core PRIVATE SHOGIAI_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

# ---- 1. Main USI engine executable ----
add_executable(shogi_engine src/main.cpp)
target_link_libraries(shogi_engine PRIVATE shogi_core Threads::Threads)

# ---- 2. Evaluation Opening Book Generator (Single-Pass 12.8M Diverse Greedy Self-Play -> (hash, black_eval) DB) ----
add_executable(winrate_book_gen src/book_gen_main.cpp)
target_link_libraries(winrate_book_gen PRIVATE shogi_core Threads::Threads)

# ---- 3. Evaluation Opening Book USI Minimax Player / External Engine Proxy (for ShogiGUI) ----
add_executable(winrate_book_player src/book_player_main.cpp)
target_link_libraries(winrate_book_player PRIVATE shogi_core Threads::Threads)

# ---- 4. Diversity Margin Elo & 95% CI Benchmark Tool (`--diversity-cp x --midgame-margin y` vs Base Engine) ----
add_executable(diversity_bench src/diversity_bench_main.cpp)
target_link_libraries(diversity_bench PRIVATE shogi_core Threads::Threads)

# ---- Tests ----
add_executable(shogi_tests tests/test_main.cpp)
target_link_libraries(shogi_tests PRIVATE shogi_core Threads::Threads)
target_include_directories(shogi_tests PRIVATE src)

enable_testing()
add_test(NAME shogi_tests COMMAND shogi_tests)

# ---- Copy eval parameter files (nn.bin, progress.bin) to build directory ----
file(COPY ${CMAKE_SOURCE_DIR}/src/eval DESTINATION ${CMAKE_BINARY_DIR})
