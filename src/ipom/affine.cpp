// CPU ABI for the diagonal affine recurrence. Row-major [batch, time, width].
// Arguments refer to validated contiguous buffers owned by the caller.
#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#define IPOM_ENTRY extern "C" __declspec(dllexport)
#else
#define IPOM_ENTRY extern "C" __attribute__((visibility("default")))
#endif

namespace {
using std::size_t;

template<class Real>
void forward(const Real* a, const Real* b, const Real* h, Real* y,
             size_t lanes, size_t length, size_t width) noexcept {
    for (size_t n = 0; n < lanes; ++n) {
        const Real* previous = h + n * width;
        for (size_t t = 0; t < length; ++t) {
            const size_t base = (n * length + t) * width;
            for (size_t i = 0; i < width; ++i)
                y[base+i] = a[base+i] * previous[i] + b[base+i];
            previous = y + base;
        }
    }
}

template<class Real>
void reverse(const Real* a, const Real* h, const Real* y, const Real* dy,
             Real* da, Real* db, Real* dh,
             size_t lanes, size_t length, size_t width) noexcept {
    for (size_t n = 0; n < lanes; ++n) {
        Real* adjoint = dh + n * width;
        for (size_t t = length; t-- > 0;) {
            const size_t base = (n * length + t) * width;
            const Real* previous = t == 0 ? h + n * width : y + (base - width);
            for (size_t i = 0; i < width; ++i) {
                const Real p = t + 1 == length ? dy[base+i] : dy[base+i] + adjoint[i];
                da[base+i] = p * previous[i];
                db[base+i] = p;
                adjoint[i] = p * a[base+i];
            }
        }
    }
}
} // namespace

IPOM_ENTRY std::uint32_t ipom_scan_abi() noexcept { return 1; }

#define IPOM_SCAN(TYPE, BITS) \
IPOM_ENTRY void ipom_apply_##BITS( \
        const TYPE* a, const TYPE* b, const TYPE* h, TYPE* y, \
        std::size_t n, std::size_t t, std::size_t d) noexcept { \
    forward(a, b, h, y, n, t, d); \
} \
IPOM_ENTRY void ipom_grad_##BITS( \
        const TYPE* a, const TYPE* h, const TYPE* y, const TYPE* dy, \
        TYPE* da, TYPE* db, TYPE* dh, std::size_t n, std::size_t t, std::size_t d) noexcept { \
    reverse(a, h, y, dy, da, db, dh, n, t, d); \
}

IPOM_SCAN(float, 32)
IPOM_SCAN(double, 64)
