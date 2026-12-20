#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Model=std::unique_ptr<llama_model,decltype(&llama_model_free)>;
using Context=std::unique_ptr<llama_context,decltype(&llama_free)>;
using Clock=std::chrono::steady_clock;

static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

static std::vector<uint8_t> decode(llama_context * ctx, const std::vector<llama_token> & tokens,
                                   int offset, int vocab, bool logits) {
    auto batch=llama_batch_init(tokens.size(),0,1);
    try {
        for (size_t i=0;i<tokens.size();i++) {
            batch.token[i]=tokens[i];
            batch.pos[i]=offset+i;
            batch.n_seq_id[i]=1;
            batch.seq_id[i][0]=0;
            batch.logits[i]=logits;
        }
        batch.n_tokens=tokens.size();
        if (llama_decode(ctx,batch)!=0) throw std::runtime_error("Decode failed");
        llama_synchronize(ctx);
        std::vector<uint8_t> out;
        if (logits) {
            const size_t width=vocab*sizeof(float);
            out.resize(width*tokens.size());
            for (size_t i=0;i<tokens.size();i++) {
                const float * row=llama_get_logits_ith(ctx,i);
                if (!row) throw std::runtime_error("Missing suffix logits");
                std::memcpy(out.data()+i*width,row,width);
            }
        }
        llama_batch_free(batch);
        return out;
    } catch (...) {
        llama_batch_free(batch);
        throw;
    }
}

int main(int argc,char ** argv) try {
    if (argc!=3) throw std::runtime_error("Pass GPU PCI and model file");
    ggml_backend_load_all();
    auto * gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu) throw std::runtime_error("GPU backend missing");
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(gpu,&props);
    if (!props.device_id || std::string(props.device_id)!=argv[1])
        throw std::runtime_error("Wrong physical GPU");
    llama_model_params mp=llama_model_default_params();
    ggml_backend_dev_t devices[]={gpu,nullptr};
    mp.devices=devices;
    mp.n_gpu_layers=25;
    Model model(llama_model_load_from_file(argv[2],mp),llama_model_free);
    if (!model) throw std::runtime_error("Model load failed");
    auto cp=llama_context_default_params();
    cp.n_ctx=512;cp.n_batch=128;cp.n_ubatch=128;
    cp.n_threads=4;cp.n_threads_batch=4;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto make_context=[&]{
        Context c(llama_init_from_model(model.get(),cp),llama_free);
        if (!c) throw std::runtime_error("Context init failed");
        return c;
    };
    auto control=make_context();
    auto restored=make_context();
    int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::vector<llama_token> prefix(128);
    prefix[0]=llama_vocab_bos(llama_model_get_vocab(model.get()));
    for (size_t i=1;i<prefix.size();i++) prefix[i]=(i*199+17)%vocab;
    std::vector<std::vector<llama_token>> branches(2,std::vector<llama_token>(16));
    for(size_t branch=0;branch<branches.size();branch++)
        for(size_t i=0;i<branches[branch].size();i++)
            branches[branch][i]=(i*37+branch*67+19)%vocab;
    // Warm both contexts, the restore route and each decode geometry before timing.
    decode(control.get(),prefix,0,vocab,false);
    std::vector<uint8_t> warm_state(llama_state_seq_get_size(control.get(),0));
    if (warm_state.empty() ||
        llama_state_seq_get_data(control.get(),warm_state.data(),warm_state.size(),0)!=warm_state.size() ||
        llama_state_seq_set_data(restored.get(),warm_state.data(),warm_state.size(),0)!=warm_state.size())
        throw std::runtime_error("Warm restore failed");
    auto warm_control=decode(control.get(),branches.front(),prefix.size(),vocab,true);
    if (decode(restored.get(),branches.front(),prefix.size(),vocab,true)!=warm_control)
        throw std::runtime_error("Warm restore logits differ");
    std::vector<std::vector<uint8_t>> expected;
    double rerun=0;
    for (const auto & branch:branches) {
        llama_memory_clear(llama_get_memory(control.get()),true);
        auto t=Clock::now();
        decode(control.get(),prefix,0,vocab,false);
        expected.push_back(decode(control.get(),branch,prefix.size(),vocab,true));
        rerun+=elapsed(t);
    }
    if (expected.front()==expected.back()) throw std::runtime_error("Control branches are identical");
    llama_memory_clear(llama_get_memory(control.get()),true);
    auto start=Clock::now();
    decode(control.get(),prefix,0,vocab,false);
    double prefix_time=elapsed(start);
    start=Clock::now();
    size_t bytes=llama_state_seq_get_size(control.get(),0);
    std::vector<uint8_t> state(bytes);
    if (bytes==0 || llama_state_seq_get_data(control.get(),state.data(),state.size(),0)!=state.size())
        throw std::runtime_error("Cannot serialize complete sequence state");
    double save=elapsed(start),load=0,suffix=0;
    for (size_t i=0;i<branches.size();i++) {
        llama_memory_clear(llama_get_memory(restored.get()),true);
        auto t=Clock::now();
        if (llama_state_seq_set_data(restored.get(),state.data(),state.size(),0)!=state.size())
            throw std::runtime_error("Sequence restore failed");
        load+=elapsed(t);
        t=Clock::now();
        auto observed=decode(restored.get(),branches[i],prefix.size(),vocab,true);
        suffix+=elapsed(t);
        if (observed!=expected[i]) throw std::runtime_error("Restored suffix logits differ");
    }
    std::cout<<"{\"prefix_tokens\":"<<prefix.size()<<",\"branches\":"<<branches.size()
             <<",\"suffix_tokens\":"<<branches.front().size()<<",\"vocab\":"<<vocab<<",\"snapshot_bytes\":"<<bytes
             <<",\"independent_prefix_and_suffix_seconds\":"<<rerun<<",\"single_prefix_seconds\":"<<prefix_time
             <<",\"save_seconds\":"<<save<<",\"restore_total_seconds\":"<<load
             <<",\"suffix_total_seconds\":"<<suffix<<",\"exact\":true}\n";
} catch (const std::exception & error) {
    std::cerr<<error.what()<<'\n';return 1;
}
