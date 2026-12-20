// Metadata-only probe for the pinned llama.cpp loader. Never creates a context.
#include "llama.h"

#include <cinttypes>
#include <cstdio>

int main(int argc, char ** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s BACKBONE [PLE_SIDECAR]\n", argv[0]);
        return 2;
    }

    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.no_alloc = true;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.lazy_mode = LLAMA_LAZY_MODE_OFF;
    ggml_backend_dev_t devices[] = {nullptr};
    params.devices = devices;
    const char * paths[] = {argv[1], argc == 3 ? argv[2] : nullptr};
    auto * model = argc == 3 ? llama_model_load_from_splits(paths, 2, params)
                            : llama_model_load_from_file(paths[0], params);
    if (!model) {
        llama_backend_free();
        return 1;
    }

    std::printf("metadata_only_model_bytes=%" PRIu64 "\n", llama_model_size(model));
    std::printf("metadata_only_model_parameters=%" PRIu64 "\n", llama_model_n_params(model));
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
