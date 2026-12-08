#ifndef SLAU_H
#define SLAU_H

// Input and output
bool fill_up_keyboard(double* a, double* b, int n);
void fill_up_random(double* a, double* b, int n);
void print_submatrix(const double* a, const double* b, int n, int display_size);
void print_vector(const double* x, int n, int display_size);

// Return 0 on success, -1 if a suitable pivot cannot be used.
int gauss(double* a, double* b, double* x, int n);
int gauss_max_column(double* a, double* b, double* x, int n);

// Accuracy
void calc_residual(const double* a, const double* x, const double* b,
                   double* residual, int n);
double euclidean_norm(const double* r, int n);

#endif
