#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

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

struct Weight {
    Arena arena;
    ggml_tensor * tensor;
    Weight(ggml_backend_t backend, const Slice & slice) {
        tensor=ggml_new_tensor_2d(arena.ctx,slice.type,slice.width,slice.height);
        if (ggml_nbytes(tensor)!=slice.length) throw std::runtime_error("Payload length mismatch");
        arena.allocate(backend);
        ggml_backend_buffer_set_usage(arena.buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<char> bytes(slice.length);
        std::ifstream input(slice.path,std::ios::binary);
        input.seekg(slice.offset);
        if (!input.read(bytes.data(),bytes.size())) throw std::runtime_error("Incomplete model extent");
        ggml_backend_tensor_set(tensor,bytes.data(),0,bytes.size());
    }
};

struct Work {
    Arena arena;
    ggml_backend_t backend;
    ggml_tensor * first;
    ggml_tensor * second;
    ggml_cgraph * graph;
    Work(ggml_backend_t worker, ggml_tensor * common, ggml_tensor * changed) : backend(worker) {
        auto make_output=[&](ggml_tensor * weight) {
            auto * in=ggml_new_tensor_2d(arena.ctx,GGML_TYPE_F32,weight->ne[0],16);
            return std::pair{in,ggml_mul_mat(arena.ctx,weight,in)};
        };
        auto [x,y]=make_output(common);
        auto [u,v]=make_output(changed);
        first=y;second=v;
        graph=ggml_new_graph(arena.ctx);
        ggml_build_forward_expand(graph,y);
        ggml_build_forward_expand(graph,v);
        arena.allocate(backend);
        for (auto * in:{x,u}) {
            std::vector<float> data(ggml_nelements(in));
            for (size_t i=0;i<data.size();i++) data[i]=(int(i%97)-48)/64.0f;
            ggml_backend_tensor_set(in,data.data(),0,ggml_nbytes(in));
        }
    }
    std::vector<char> evaluate() {
        if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("GPU graph did not execute");
        std::vector<char> out(ggml_nbytes(first)+ggml_nbytes(second));
        ggml_backend_tensor_get(first,out.data(),0,ggml_nbytes(first));
        ggml_backend_tensor_get(second,out.data()+ggml_nbytes(first),0,ggml_nbytes(second));
        return out;
    }
};

int main(int argc,char ** argv) try {
    if (argc!=20) throw std::runtime_error("Pass PCI ID and three six-field slices");
    auto common=Slice::parse(argv+2);
    auto left=Slice::parse(argv+8);
    auto right=Slice::parse(argv+14);
    ggml_backend_load_all();
    auto * dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) throw std::runtime_error("No discrete GPU");
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev,&props);
    if (!props.device_id || std::string(props.device_id)!=argv[1])
        throw std::runtime_error("Wrong physical GPU");
    auto a=std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)>(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
    auto b=std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)>(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
    if (!a || !b) throw std::runtime_error("Backend init failed");
    auto common_a=std::make_unique<Weight>(a.get(),common);
    auto common_b=std::make_unique<Weight>(b.get(),common);
    auto wa=std::make_unique<Weight>(a.get(),left);
    auto wb=std::make_unique<Weight>(b.get(),right);
    ggml_backend_synchronize(a.get());ggml_backend_synchronize(b.get());
    std::vector<char> exact_a,exact_b;
    size_t independent=common_a->arena.bytes()+common_b->arena.bytes()+wa->arena.bytes()+wb->arena.bytes();
    {
        Work own_a(a.get(),common_a->tensor,wa->tensor);
        Work own_b(b.get(),common_b->tensor,wb->tensor);
        exact_a=own_a.evaluate();
        exact_b=own_b.evaluate();
    }
    if (exact_a==exact_b) throw std::runtime_error("Distinct maps returned the same bytes");
    common_b.reset();
    auto scope_a=std::make_unique<Work>(a.get(),common_a->tensor,wa->tensor);
    auto scope_b=std::make_unique<Work>(b.get(),common_a->tensor,wb->tensor);
    if (scope_a->evaluate()!=exact_a || scope_b->evaluate()!=exact_b)
        throw std::runtime_error("Sequential outputs changed with shared weight");
    auto p=std::async(std::launch::async,[&]{return scope_a->evaluate();});
    auto q=std::async(std::launch::async,[&]{return scope_b->evaluate();});
    if (p.get()!=exact_a || q.get()!=exact_b) throw std::runtime_error("Concurrent outputs changed with shared weight");
    const size_t wa_bytes=wa->arena.bytes();
    size_t private_bytes=scope_a->arena.bytes()+scope_b->arena.bytes();
    scope_a.reset();wa.reset();
    if (scope_b->evaluate()!=exact_b) throw std::runtime_error("Surviving context changed after sibling teardown");
    size_t shared=common_a->arena.bytes()+ggml_backend_buffer_get_size(wb->arena.buffer)+wa_bytes;
    std::cout<<"{\"independent_weight_allocated_bytes\":"<<independent
             <<",\"shared_weight_allocated_bytes\":"<<shared
             <<",\"shared_payload_transfer_avoided_bytes\":"<<common.length
             <<",\"private_graph_allocated_bytes\":"<<private_bytes
             <<",\"exact_sequential\":true,\"exact_concurrent\":true,\"exact_after_sibling_teardown\":true}\n";
} catch (const std::exception & error) {
    std::cerr<<error.what()<<"\n";
    return 1;
}
