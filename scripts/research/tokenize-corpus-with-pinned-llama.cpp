// Vocabulary-only tokenizer for a small offline evaluation corpus.
#include "llama.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    std::ifstream source(argv[2], std::ios::binary);
    if (!source) return 2;
    std::string text((std::istreambuf_iterator<char>(source)), std::istreambuf_iterator<char>());
    if (text.empty() || text.size() > 1024 * 1024) return 2;

    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    ggml_backend_dev_t devices[] = {nullptr};
    params.devices = devices;
    auto * model = llama_model_load_from_file(argv[1], params);
    if (!model) {
        llama_backend_free();
        return 1;
    }
    const auto * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(text.size() + 16);
    const auto count = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, false);
    if (count > 0) std::fwrite(tokens.data(), sizeof(llama_token), count, stdout);
    llama_model_free(model);
    llama_backend_free();
    return count > 0 ? 0 : 1;
}
