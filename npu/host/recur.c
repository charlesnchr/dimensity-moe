// DeltaNet's state for whole.py: every head by itself, one token after another. Build: gcc -O3 -march=native -fopenmp
// -ffast-math -shared -fPIC. All arrays are float32 [token, head, 128], `left` and `beta` are [token, head].
#include <stdlib.h>
#include <string.h>
enum { DIM = 128 };
void recur(int texts, const int *first, int heads, const float *q, const float *k, const float *v, const float *left,
           const float *beta, float *y) {
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (int text = 0; text < texts; ++text)
        for (int h = 0; h < heads; ++h) {
            float s[DIM][DIM] __attribute__((aligned(64)));
            memset(s, 0, sizeof s);
            for (int t = first[text]; t < first[text + 1]; ++t) {
                const size_t at = ((size_t)t * heads + h) * DIM;
                const float keep = left[(size_t)t * heads + h], b = beta[(size_t)t * heads + h];
                for (int i = 0; i < DIM; ++i) {
                    float seen = 0, out = 0;
                    for (int j = 0; j < DIM; ++j)
                        s[i][j] *= keep, seen += s[i][j] * k[at + j];
                    const float u = (v[at + i] - seen) * b;
                    for (int j = 0; j < DIM; ++j)
                        s[i][j] += u * k[at + j], out += s[i][j] * q[at + j];
                    y[at + i] = out;
                }
            }
        }
}
