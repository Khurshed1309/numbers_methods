#include "slau.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <new>

using namespace std;

int main() {
    int init_type;
    cout << "Input matrix init type:\n"
         << "0 - Keyboard\n"
         << "2 - Random\n"
         << "Your choice: ";
    if (!(cin >> init_type) || (init_type != 0 && init_type != 2)) {
        cerr << "Wrong initialization type!\n";
        return 1;
    }

    const int max_size = 5000;
    int n;
    cout << "Input matrix size N: ";
    if (!(cin >> n) || n <= 0 || n > max_size) {
        cerr << "Matrix size must be between 1 and " << max_size << "!\n";
        return 1;
    }

    int matrix_size = n * n;
    try {
        // One-dimensional dynamic arrays; memory is released automatically.
        auto a_original = make_unique<double[]>(matrix_size);
        auto b_original = make_unique<double[]>(n);
        auto a = make_unique<double[]>(matrix_size);
        auto b = make_unique<double[]>(n);
        auto x = make_unique<double[]>(n);
        auto residual = make_unique<double[]>(n);

        if (init_type == 0) {
            if (!fill_up_keyboard(a_original.get(), b_original.get(), n)) {
                cerr << "Wrong matrix or vector input!\n";
                return 1;
            }
        } else {
            fill_up_random(a_original.get(), b_original.get(), n);
        }

        int display_size;
        cout << "Enter the size of matrix display: ";
        if (!(cin >> display_size) || display_size <= 0 || display_size > n) {
            cerr << "Display size must be between 1 and N!\n";
            return 1;
        }

        cout << "\nOriginal matrix:\n";
        print_submatrix(a_original.get(), b_original.get(), n, display_size);

        int method;
        cout << "\nSelect the type of matrix solution:\n"
             << "0 - Gauss without pivoting\n"
             << "1 - Gauss with column pivot search\n"
             << "Your choice: ";
        if (!(cin >> method) || (method != 0 && method != 1)) {
            cerr << "Wrong solution method!\n";
            return 1;
        }

        // Keep the initial system for computing the residual.
        for (int i = 0; i < matrix_size; ++i) {
            a[i] = a_original[i];
        }
        for (int i = 0; i < n; ++i) {
            b[i] = b_original[i];
        }

        auto start = chrono::steady_clock::now();
        int result;
        if (method == 0) {
            result = gauss(a.get(), b.get(), x.get(), n);
        } else {
            result = gauss_max_column(a.get(), b.get(), x.get(), n);
        }
        auto finish = chrono::steady_clock::now();
        double elapsed = chrono::duration<double>(finish - start).count();

        if (result != 0) {
            cerr << "Cannot solve the system with the selected method.\n";
            if (method == 0) {
                cerr << "Try Gauss with column pivot search.\n";
            }
            cout << "Elapsed time: " << elapsed << " seconds\n";
            return 2;
        }

        cout << "\nMatrix after selected Gauss method:\n";
        print_submatrix(a.get(), b.get(), n, display_size);
        cout << "\nAnswer:\n";
        print_vector(x.get(), n, display_size);

        calc_residual(a_original.get(), x.get(), b_original.get(), residual.get(), n);
        double norm = euclidean_norm(residual.get(), n);
        if (!isfinite(norm)) {
            cerr << "Cannot calculate a finite residual norm.\n";
            return 2;
        }
        cout << "\nAx-b vector:\n";
        print_vector(residual.get(), n, display_size);
        cout << "\nEuclidean norm: " << scientific << setprecision(7)
             << norm << '\n';
        cout << "Elapsed time: " << fixed << setprecision(6)
             << elapsed << " seconds\n";
    } catch (const bad_alloc&) {
        cerr << "Not enough memory!\n";
        return 1;
    }
    return 0;
}
