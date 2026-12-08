// Independent GPU check of the chunk GEMM layout contract.
// Standalone: hipcc --offload-arch=gfx1100 this.cpp -lhipblas -o layout-test
// Logical row-major Y[T,N] = X[T,K] * W[N,K]^T, expressed as column-major
// GEMM(T,N): m=N, n=T, k=K, lda=K, ldb=activation_stride, ldc=output_stride.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
static void check(hipblasStatus_t status) {
    if (status != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("hipBLAS status " + std::to_string((int) status));
}
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t count) { check(hipMalloc((void**) &p, count * sizeof(T))); }
    ~Device() { if (p) hipFree(p); }
};

static void run(hipblasHandle_t handle, int rows, int row0, int input_column = 0, int output_column = 0) {
    constexpr int K = 13, N = 7, input_stride = 19, output_stride = 11;
    constexpr float sentinel = -1234.0f;
    const int total = rows + row0 + 2;
    std::vector<__half> w(N * K), x((size_t) total * input_stride);
    std::vector<float> y((size_t) total * output_stride, sentinel), expected = y;
    for (int j = 0; j < N; ++j)
        for (int k = 0; k < K; ++k)
            w[(size_t) j * K + k] = __float2half((float) ((j * 3 + k) % 7 - 3));
    for (int t = 0; t < total; ++t)
        for (int k = 0; k < input_stride; ++k)
            x[(size_t) t * input_stride + k] = __float2half((float) ((t * 5 + k) % 29 - 14));
    for (int t = row0; t < row0 + rows; ++t)
        for (int j = 0; j < N; ++j) {
            float dot = 0;
            for (int k = 0; k < K; ++k)
                dot += (float) ((j * 3 + k) % 7 - 3) * (float) ((t * 5 + input_column + k) % 29 - 14);
            expected[(size_t) t * output_stride + output_column + j] = dot;
        }
    Device<__half> dw(w.size()), dx(x.size());
    Device<float> dy(y.size());
    check(hipMemcpy(dw.p, w.data(), w.size() * sizeof(__half), hipMemcpyHostToDevice));
    check(hipMemcpy(dx.p, x.data(), x.size() * sizeof(__half), hipMemcpyHostToDevice));
    check(hipMemcpy(dy.p, y.data(), y.size() * sizeof(float), hipMemcpyHostToDevice));
    const float one = 1, zero = 0;
    check(hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, N, rows, K,
                       &one, dw.p, HIP_R_16F, K,
                       dx.p + (size_t) row0 * input_stride + input_column, HIP_R_16F, input_stride,
                       &zero, dy.p + (size_t) row0 * output_stride + output_column, HIP_R_32F, output_stride,
                       HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    check(hipMemcpy(y.data(), dy.p, y.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < y.size(); ++i)
        if (y[i] != expected[i])
            throw std::runtime_error("value/padding mismatch at element " + std::to_string(i));
    std::printf("chunk GEMM layout: rows=%d offset=%d input_column=%d output_column=%d padded strides PASS\n",
                rows, row0, input_column, output_column);
}

int main() {
    try {
        check(hipSetDevice(0));
        hipblasHandle_t handle;
        check(hipblasCreate(&handle));
        run(handle, 17, 0);
        run(handle, 13, 1);
        run(handle, 1, 3);
        run(handle, 129, 5);
        run(handle, 17, 1, 2, 1);
        check(hipblasDestroy(handle));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
