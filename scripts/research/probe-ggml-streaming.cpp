#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <chrono>
#include <cmath>
#include <array>
#include <cstring>
#include <strings.h>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct Arena {
    ggml_context * ctx = ggml_init({1024 * 1024, nullptr, true});
    ggml_backend_buffer_t buffer = nullptr;
    Arena() {
        if (!ctx) throw std::runtime_error("No ggml context");
    }
    ~Arena() {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    void allocate(ggml_backend_t backend) {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) throw std::runtime_error("GPU buffer allocation failed");
    }
    size_t bytes() const { return ggml_backend_buffer_get_size(buffer); }
};

struct Slice {
    std::string path;
    size_t offset;
    size_t length;
    ggml_type type;
    int64_t width;
    int64_t height;

    static Slice parse(char ** argv) {
        ggml_type type = GGML_TYPE_COUNT;
        for (int i=0; i<GGML_TYPE_COUNT; i++) {
            auto candidate = static_cast<ggml_type>(i);
            const char * name = ggml_type_name(candidate);
            if (name && strcasecmp(argv[3],name)==0) type = candidate;
        }
        if (type == GGML_TYPE_COUNT) throw std::runtime_error("Unsupported type");
        return {argv[0],std::stoull(argv[1]),std::stoull(argv[2]),type,
                std::stoll(argv[4]),std::stoll(argv[5])};
    }
};

struct Slot {
    Arena weight;
    Arena compute;
    ggml_backend_t backend;
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> staging{nullptr,ggml_backend_buffer_free};
    ggml_tensor * tensor;
    ggml_tensor * output;
    ggml_cgraph * graph;
    Slot(ggml_backend_t dev,ggml_backend_buffer_type_t host,const Slice & shape,bool pinned) : backend(dev) {
        tensor=ggml_new_tensor_2d(weight.ctx,shape.type,shape.width,shape.height);
        if (ggml_nbytes(tensor)!=shape.length) throw std::runtime_error("Weight size mismatch");
        weight.allocate(backend);
        ggml_backend_buffer_set_usage(weight.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (pinned) {
            staging.reset(ggml_backend_buft_alloc_buffer(host,shape.length));
            if (!staging) throw std::runtime_error("Pinned staging allocation failed");
        }
        auto * input=ggml_new_tensor_2d(compute.ctx,GGML_TYPE_F32,shape.width,128);
        output=ggml_mul_mat(compute.ctx,tensor,input);
        graph=ggml_new_graph(compute.ctx);
        ggml_build_forward_expand(graph,output);
        compute.allocate(backend);
        std::vector<float> activations(ggml_nelements(input));
        for (size_t i=0;i<activations.size();i++) activations[i]=(int(i%97)-48)/64.0f;
        ggml_backend_tensor_set(input,activations.data(),0,ggml_nbytes(input));
    }
    static void read_into(const Slice & slice,void * dst) {
        std::ifstream input(slice.path,std::ios::binary);
        input.seekg(slice.offset);
        if (!input.read(static_cast<char *>(dst),slice.length))
            throw std::runtime_error("Failed to read payload extent");
    }
    void make_resident(const Slice & slice) {
        std::vector<char> bytes(slice.length);
        read_into(slice,bytes.data());
        ggml_backend_tensor_set(tensor,bytes.data(),0,bytes.size());
    }
    void submit(const Slice & slice) {
        void * pinned=ggml_backend_buffer_get_base(staging.get());
        read_into(slice,pinned);
        ggml_backend_tensor_set_async(backend,tensor,pinned,0,slice.length);
        dispatch();
    }
    void dispatch() {
        if (ggml_backend_graph_compute_async(backend,graph)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("Graph execution failed");
    }
    std::vector<char> finish() {
        ggml_backend_synchronize(backend);
        std::vector<char> result(ggml_nbytes(output));
        ggml_backend_tensor_get(output,result.data(),0,result.size());
        return result;
    }
};

int main(int argc,char ** argv) try {
    if (argc<26 || (argc-2)%6!=0) throw std::runtime_error("Pass at least four weight slices");
    std::vector<Slice> slices;
    for (int i=2;i<argc;i+=6)slices.push_back(Slice::parse(argv+i));
    for (const auto & s:slices)
        if (s.length!=slices.front().length || s.width!=slices.front().width || s.height!=slices.front().height ||
            s.type!=slices.front().type) throw std::runtime_error("Streaming slots need identical tensor layouts");
    ggml_backend_load_all();
    auto * dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) throw std::runtime_error("No GPU");
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev,&props);
    if (!props.device_id || std::string(props.device_id)!=argv[1]) throw std::runtime_error("Wrong GPU");
    auto * host=ggml_backend_dev_host_buffer_type(dev);
    if (!host || !props.caps.async) throw std::runtime_error("Async pinned staging unavailable");
    auto a=std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)>(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
    auto b=std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)>(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
    if (!a || !b) throw std::runtime_error("Backend init failed");
    using clock=std::chrono::steady_clock;
    auto time=[](auto t){return std::chrono::duration<double>(clock::now()-t).count();};
    std::vector<std::unique_ptr<Slot>> resident;
    std::vector<std::vector<char>> correct;
    size_t resident_bytes=0, resident_compute_bytes=0;
    const auto load_start=clock::now();
    for (const auto & slice:slices) {
        auto slot=std::make_unique<Slot>(a.get(),host,slice,false);
        slot->make_resident(slice);
        resident_bytes+=slot->weight.bytes();
        resident_compute_bytes+=slot->compute.bytes();
        resident.push_back(std::move(slot));
    }
    auto load_seconds=time(load_start);
    for (const auto & slot:resident) {
        slot->dispatch();
        correct.push_back(slot->finish());
    }
    double resident_seconds=0;
    constexpr int passes=3;
    for(int pass=0;pass<passes;pass++) {
        auto start=clock::now();
        for (size_t i=0;i<slices.size();i++) {
            resident[i]->dispatch();
            if (resident[i]->finish()!=correct[i]) throw std::runtime_error("Resident repeat changed");
        }
        resident_seconds+=time(start);
    }
    resident.clear();
    std::array<std::unique_ptr<Slot>,2> staging{
        std::make_unique<Slot>(a.get(),host,slices.front(),true),
        std::make_unique<Slot>(b.get(),host,slices.front(),true)
    };
    double stream_seconds=0;
    const auto stream_begin=clock::now();
    uint64_t stream_begin_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(stream_begin.time_since_epoch()).count();
    for(int pass=0;pass<passes;pass++) {
        auto start=clock::now();
        for (size_t i=0;i<slices.size();i++) {
            auto & slot=*staging[i%staging.size()];
            if (i>=staging.size() && slot.finish()!=correct[i-staging.size()]) throw std::runtime_error("Stream output changed");
            slot.submit(slices[i]);
        }
        for (size_t i=slices.size()-staging.size();i<slices.size();i++)
            if (staging[i%staging.size()]->finish()!=correct[i]) throw std::runtime_error("Drain output changed");
        stream_seconds+=time(start);
    }
    uint64_t stream_end_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch()).count();
    auto cpu=std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)>(
        ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU,nullptr),ggml_backend_free);
    if (!cpu) throw std::runtime_error("CPU control unavailable");
    ggml_backend_cpu_set_n_threads(cpu.get(),4);
    std::vector<std::unique_ptr<Slot>> cpu_weights;
    for (const auto & slice:slices) {
        auto slot=std::make_unique<Slot>(cpu.get(),nullptr,slice,false);
        slot->make_resident(slice);
        cpu_weights.push_back(std::move(slot));
    }
    double cpu_seconds=0, max_cpu_gpu_delta=0;
    for(int pass=-1;pass<passes;pass++) {
        auto start=clock::now();
        for(size_t i=0;i<slices.size();i++) {
            cpu_weights[i]->dispatch();
            auto out=cpu_weights[i]->finish();
            if (pass!=-1) continue;
            for(size_t j=0;j<out.size();j+=sizeof(float)) {
                float left,right;
                std::memcpy(&left,out.data()+j,sizeof(float));
                std::memcpy(&right,correct[i].data()+j,sizeof(float));
                if (!std::isfinite(left) || !std::isfinite(right))throw std::runtime_error("Nonfinite CPU/GPU result");
                max_cpu_gpu_delta=std::max(max_cpu_gpu_delta,std::abs(double(left)-right));
            }
        }
        if(pass>=0)cpu_seconds+=time(start);
    }
    std::cout<<"{\"slices\":"<<slices.size()<<",\"passes\":"<<passes<<",\"input_columns\":128"
             <<",\"resident_weight_allocated_bytes\":"<<resident_bytes
             <<",\"resident_private_graph_allocated_bytes\":"<<resident_compute_bytes
             <<",\"stream_weight_allocated_bytes\":"<<staging[0]->weight.bytes()+staging[1]->weight.bytes()
             <<",\"stream_private_graph_allocated_bytes\":"<<staging[0]->compute.bytes()+staging[1]->compute.bytes()
             <<",\"stream_pinned_host_bytes\":"<<ggml_backend_buffer_get_size(staging[0]->staging.get())+ggml_backend_buffer_get_size(staging[1]->staging.get())
             <<",\"stream_logical_read_and_copy_bytes_per_pass\":"<<slices.size()*slices.front().length
             <<",\"resident_load_seconds\":"<<load_seconds
             <<",\"resident_evaluation_seconds\":"<<resident_seconds
             <<",\"stream_evaluation_seconds\":"<<stream_seconds
             <<",\"stream_begin_ns\":"<<stream_begin_ns<<",\"stream_end_ns\":"<<stream_end_ns
             <<",\"cpu_evaluation_seconds\":"<<cpu_seconds<<",\"cpu_control_threads\":4"
             <<",\"max_cpu_gpu_output_abs_delta\":"<<max_cpu_gpu_delta
             <<",\"exact\":true}\n";
} catch (const std::exception & e) {
    std::cerr<<e.what()<<'\n';return 1;
}
