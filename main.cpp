#include <iostream>
#include <vector>
#include <algorithm>
#include <tuple>
#include <chrono>
#include <random>
#include <iomanip>

#include <omp.h>

typedef double fval_t;

template<typename T>
using row = ::std::vector<T>;

template<typename T>
using matrix = ::std::vector<::std::vector<T>>;

template<typename T>
struct elem_info_in_row {
    T val;
    size_t col;

};

template<typename T>
struct CSR {
    row<T> vals;
    row<size_t> cols;
    row<size_t> rows;

};

bool equal(fval_t x, fval_t y) {
    static constexpr fval_t eps = 1e-7;
    return (x - eps <= y) && (x + eps >= y);
}

CSR<fval_t> decomposeMatrix(const matrix<fval_t>& mtx) {
    matrix<elem_info_in_row<fval_t>> vals_2d;
    CSR<fval_t> res_csr;

    if (mtx.size() == 0) return {};
    const size_t row_n = mtx.size();
    const size_t col_n = mtx[0].size();

    vals_2d.resize(row_n);
    res_csr.rows.reserve(row_n + 1);
    res_csr.rows.emplace_back(0);

    size_t piece_size;
#pragma omp parallel for private(piece_size)
    for (size_t row_i = 0; row_i < row_n; ++row_i) {
        piece_size = 0;
        for (size_t col_i = 0; col_i < col_n; ++col_i) {
            fval_t x = mtx[row_i][col_i];
            if (!equal(x, 0.)) {
                ++piece_size;
            }
        }
        vals_2d[row_i].resize(piece_size);
    }

#pragma omp parallel for
    for (size_t row_i = 0; row_i < row_n; ++row_i) {
        size_t vals_count = 0;
#pragma omp parallel for
        for (size_t col_i = 0; col_i < col_n; ++col_i) {
            fval_t x = mtx[row_i][col_i];
            if (!equal(x, 0.)) {
#pragma omp critical
                {
                    vals_2d[row_i][vals_count] = { x, col_i }; // pairs are unsorted inside each vals_2d[row_i]
                    ++vals_count;
                }
            }
        }
    }

    for (size_t row_i = 0; row_i < row_n; ++row_i) {
        for (size_t col_i = 0; col_i < vals_2d[row_i].size(); ++col_i) {
            res_csr.vals.push_back(vals_2d[row_i][col_i].val);
            res_csr.cols.push_back(vals_2d[row_i][col_i].col);
        }
        res_csr.rows.emplace_back(res_csr.rows[row_i] + vals_2d[row_i].size());
    }

    return res_csr;
}

bool multiply_and_check(const matrix<fval_t>& A, const CSR<fval_t>& csr, const row<fval_t>& b) {
    row<fval_t> res1;
    row<fval_t> res2;

    if (A.empty()) return false;
    if (csr.vals.empty()) return true;
    const size_t rows_count = A.size();
    const size_t cols_count = A[0].size();
    res1.reserve(cols_count);
    res2.reserve(cols_count);

    for (size_t i{ 0 }; i < rows_count; ++i) {
        fval_t local_res{};
        for (size_t j{ 0 }; j < cols_count; ++j) {
            local_res += A[i][j] * b[j];
        }
        res1.emplace_back(local_res);
    }

    for (size_t row_i{ 0 }; row_i < rows_count; ++row_i) {
        fval_t local_res{};
        for (size_t i = csr.rows[row_i]; i < csr.rows[row_i + 1]; ++i) {
            local_res += csr.vals[i] * b[csr.cols[i]];
        }
        res2.emplace_back(local_res);
    }

    for (size_t i{ 0 }; i < rows_count; ++i) {
        if (!equal(res1[i], res2[i])) {
            return false;
        }
    }

    return true;
}

double benchmark(const size_t mx, const size_t my, ::std::mt19937& gen, ::std::normal_distribution<double>& distrib) {
    matrix<fval_t> mtx;
    row<fval_t> b;
    mtx.resize(my);
    b.resize(my);
    for (size_t i{ 0 }; i < my; ++i) {
        mtx[i].resize(mx);
    }

    for (size_t i{ 0 }; i < my; ++i) {
        for (size_t j{ 0 }; j < mx; ++j) {
            double prob = distrib(gen);
            if (prob < -1.5 || prob > 1.5) {
                double rx = distrib(gen);
                mtx[i][j] = rx;
            }
            //::std::cout << std::setprecision(3) << ::std::setw(7) << ::std::right << mtx[i][j] << ' ';
        }
        double rx = distrib(gen);
        b[i] = rx;
        //::std::cout << '\n';
    }

    auto start = ::std::chrono::steady_clock::now();
    CSR<fval_t> csr = decomposeMatrix(mtx);
    auto end = ::std::chrono::steady_clock::now();
    auto elapsed_us = ::std::chrono::duration_cast<::std::chrono::microseconds>(end - start);

    /*::std::cout << "Исходная матрица:\n";
    ::std::cout << "Vals: ";
    for (fval_t v : csr.vals) { ::std::cout << std::setprecision(3) << ::std::setw(7) << ::std::right << v << ' '; }
    ::std::cout << "\nCols: ";
    for (size_t c : csr.cols) { ::std::cout << std::setprecision(3) << ::std::setw(7) << ::std::right << c << ' '; }
    ::std::cout << "\nRows: ";
    for (size_t r : csr.rows) { ::std::cout << r << ' '; }
    ::std::cout << "\nElapsed time = " << elapsed_us << '\n';*/

    if (!multiply_and_check(mtx, csr, b)) return -1.;

    return static_cast<double>(elapsed_us.count());
}

int main() {
    setlocale(LC_ALL, "Russian");

    ::std::random_device rd;
    ::std::mt19937 gen(rd());
    ::std::normal_distribution<double> distrib(0., 1.);

    ::std::cout << "Введите размерности матрицы [<кол-во строк> <кол-во столбцов>]:\n";
    size_t mx;
    size_t my;
    ::std::cin >> my >> mx;
    size_t loop_count;
    ::std::cout << "Введите кол-во итераций:\n";
    ::std::cin >> loop_count;
    
    double res = 0.;
    for (size_t loop{ 0 }; loop < loop_count; ++loop) {
        res += benchmark(mx, my, gen, distrib);
    }
    res /= loop_count;
    ::std::cout << "\nВыборочное среднее: " << res;

    return 0;
}