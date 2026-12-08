#include "slau.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>

using namespace std;

bool fill_up_keyboard(double* a, double* b, int n) {
    cout << "Input matrix A (" << n << " x " << n << "):\n";
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (!(cin >> a[i * n + j]) || !isfinite(a[i * n + j])) {
                return false;
            }
        }
    }

    cout << "Input vector b:\n";
    for (int i = 0; i < n; ++i) {
        if (!(cin >> b[i]) || !isfinite(b[i])) {
            return false;
        }
    }
    return true;
}

void fill_up_random(double* a, double* b, int n) {
    mt19937 generator(random_device{}());
    uniform_real_distribution<double> distribution(-5.0, 5.0);

    // Symmetry: a[i][j] = a[j][i].
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double value = distribution(generator);
            a[i * n + j] = value;
            a[j * n + i] = value;
        }
    }

    // Make the diagonal positive and strictly dominant.
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int j = 0; j < n; ++j) {
            if (j != i) {
                sum += abs(a[i * n + j]);
            }
        }
        a[i * n + i] = sum + 1.0;
    }

    // b = A*x, where the known solution is (1, -1, 1, -1, ...).
    for (int i = 0; i < n; ++i) {
        b[i] = 0.0;
        for (int j = 0; j < n; ++j) {
            double x_exact = (j % 2 == 0) ? 1.0 : -1.0;
            b[i] += a[i * n + j] * x_exact;
        }
    }
}

static void print_matrix_row(const double* a, const double* b,
                             int n, int i, int size) {
    for (int j = 0; j < size; ++j) {
        cout << setw(12) << a[i * n + j] << ' ';
    }
    if (size < n) {
        if (size < n - 1) {
            cout << setw(12) << "..." << ' ';
        }
        cout << setw(12) << a[i * n + n - 1] << ' ';
    }
    cout << "| " << setw(12) << b[i] << '\n';
}

void print_submatrix(const double* a, const double* b, int n, int display_size) {
    int size = min(n, display_size);
    cout << fixed << setprecision(2);

    for (int i = 0; i < size; ++i) {
        print_matrix_row(a, b, n, i, size);
    }
    if (size < n - 1) {
        for (int j = 0; j < size + 2; ++j) {
            cout << setw(12) << "..." << ' ';
        }
        cout << "| " << setw(12) << "..." << '\n';
    }
    if (size < n) {
        print_matrix_row(a, b, n, n - 1, size);
    }
}

void print_vector(const double* x, int n, int display_size) {
    int size = min(n, display_size);
    cout << scientific << setprecision(7);
    for (int i = 0; i < size; ++i) {
        cout << '[' << i << "] " << x[i] << '\n';
    }
    if (size < n - 1) {
        cout << "...\n";
    }
    if (size < n) {
        cout << '[' << n - 1 << "] " << x[n - 1] << '\n';
    }
}

static int gauss_impl(double* a, double* b, double* x, int n, bool choose_pivot) {
    double scale = 0.0;
    for (int i = 0; i < n * n; ++i) {
        if (!isfinite(a[i])) {
            return -1;
        }
        scale = max(scale, abs(a[i]));
    }
    const double eps = 1e-14 * scale;

    // Forward elimination.
    for (int k = 0; k < n; ++k) {
        int pivot_row = k;
        if (choose_pivot) {
            for (int i = k + 1; i < n; ++i) {
                if (abs(a[i * n + k]) > abs(a[pivot_row * n + k])) {
                    pivot_row = i;
                }
            }
        }
        if (pivot_row != k) {
            for (int j = 0; j < n; ++j) {
                swap(a[k * n + j], a[pivot_row * n + j]);
            }
            swap(b[k], b[pivot_row]);
        }

        double pivot = a[k * n + k];
        if (!isfinite(pivot) || abs(pivot) <= eps) {
            return -1;
        }
        for (int i = k + 1; i < n; ++i) {
            double factor = a[i * n + k] / pivot;
            a[i * n + k] = 0.0;
            for (int j = k + 1; j < n; ++j) {
                a[i * n + j] -= factor * a[k * n + j];
            }
            b[i] -= factor * b[k];
        }
    }

    // Back substitution.
    for (int i = n - 1; i >= 0; --i) {
        double sum = b[i];
        for (int j = i + 1; j < n; ++j) {
            sum -= a[i * n + j] * x[j];
        }
        x[i] = sum / a[i * n + i];
        if (!isfinite(x[i])) {
            return -1;
        }
    }
    return 0;
}

int gauss(double* a, double* b, double* x, int n) {
    return gauss_impl(a, b, x, n, false);
}

int gauss_max_column(double* a, double* b, double* x, int n) {
    return gauss_impl(a, b, x, n, true);
}

void calc_residual(const double* a, const double* x, const double* b,
                   double* residual, int n) {
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int j = 0; j < n; ++j) {
            sum += a[i * n + j] * x[j];
        }
        residual[i] = sum - b[i];
    }
}

double euclidean_norm(const double* r, int n) {
    // Use a wider accumulator where supported by the compiler.
    long double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        long double value = r[i];
        sum += value * value;
    }
    return sqrt(sum);
}
