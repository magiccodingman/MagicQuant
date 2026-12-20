// Bounded one-device HIP copy witness. Compile with hipcc; see
// docs/research/benchmark-residency-boundaries.md for interpretation.
#include <hip/hip_runtime_api.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>

static void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

int main(int argc, char ** argv) {
    if (argc != 2 || !std::getenv("ROCR_VISIBLE_DEVICES")) {
        std::fprintf(stderr, "Set ROCR_VISIBLE_DEVICES and pass the expected PCI address.\n");
        return 2;
    }
    int count = 0;
    check(hipGetDeviceCount(&count));
    if (count != 1) {
        std::fprintf(stderr, "Exactly one visible device is required.\n");
        return 2;
    }
    char pci[32] = {};
    check(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
    if (strcasecmp(pci, argv[1]) != 0) {
        std::fprintf(stderr, "Observed unexpected PCI address %s.\n", pci);
        return 2;
    }
    check(hipSetDevice(0));
    constexpr size_t mib = 1024 * 1024;
    constexpr size_t capacity = 64 * mib;
    void * device = nullptr;
    void * pinned = nullptr;
    auto * pageable = std::malloc(capacity);
    if (!pageable) return 1;
    check(hipMalloc(&device, capacity));
    check(hipHostMalloc(&pinned, capacity, hipHostMallocDefault));
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    std::puts("pci,host_memory,direction,bytes,sample,submit_us,completion_us");

    using clock = std::chrono::steady_clock;
    using microseconds = std::chrono::duration<double, std::micro>;
    for (void * host : {pageable, pinned}) {
        std::memset(host, 0x5a, capacity);
        for (size_t bytes : std::array<size_t, 5>{4096, 64 * 1024, mib, 8 * mib, capacity}) {
            check(hipMemcpyAsync(device, host, bytes, hipMemcpyHostToDevice, stream));
            check(hipStreamSynchronize(stream));
            for (auto direction : {hipMemcpyHostToDevice, hipMemcpyDeviceToHost}) {
                for (int sample = 0; sample < 9; ++sample) {
                    const auto start = clock::now();
                    if (direction == hipMemcpyHostToDevice) {
                        check(hipMemcpyAsync(device, host, bytes, direction, stream));
                    } else {
                        check(hipMemcpyAsync(host, device, bytes, direction, stream));
                    }
                    const auto submitted = clock::now();
                    check(hipStreamSynchronize(stream));
                    std::printf("%s,%s,%s,%zu,%d,%.3f,%.3f\n", pci,
                                host == pinned ? "pinned" : "pageable",
                                direction == hipMemcpyHostToDevice ? "H2D" : "D2H",
                                bytes, sample, microseconds(submitted - start).count(),
                                microseconds(clock::now() - start).count());
                }
            }
        }
    }

    check(hipStreamDestroy(stream));
    check(hipHostFree(pinned));
    check(hipFree(device));
    std::free(pageable);
}
