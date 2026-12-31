// Read logits from one isolated, text-only GGUF model. No sampling or draft.
// Compile against the llama.cpp revision recorded in community.py.
#include <cstdint>
#include <memory>

#include "llama.h"

namespace {
constexpr int vocabulary = 248320;
constexpr int block = 2048;

struct runtime {
    llama_model * model = nullptr;
    llama_context * context = nullptr;
    llama_batch_ext * batch = nullptr;

    runtime() { llama_backend_init(); }
    ~runtime() {
        if (batch) llama_batch_ext_free(batch);
        if (context) llama_free(context);
        if (model) llama_model_free(model);
        llama_backend_free();
    }

    bool load(const char * path) {
        if (!llama_supports_gpu_offload()) return false;
        auto weights = llama_model_default_params();
        weights.n_gpu_layers = 999;
        model = llama_model_load_from_file(path, weights);
        if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != vocabulary) return false;
        auto options = llama_context_default_params();
        options.n_ctx = 8192;
        options.n_batch = options.n_ubatch = options.n_outputs_max = block;
        options.n_seq_max = 1;
        options.n_threads = 6;
        options.n_threads_batch = 10;
        options.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        options.offload_kqv = true;
        context = llama_init_from_model(model, options);
        if (!context || !llama_get_memory(context)) return false;
        batch = llama_batch_ext_init(context);
        return batch != nullptr;
    }

    // Reset every block. Position i predicts token i+1. The final unscored
    // input is present, just as it is in the Transformers control.
    const float * forward(const int64_t * ids, int n) {
        if (!ids || n < 2 || n > block) return nullptr;
        llama_memory_clear(llama_get_memory(context), true);
        llama_batch_ext_clear(batch);
        for (llama_pos i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= vocabulary) return nullptr;
            const auto token = static_cast<llama_token>(ids[i]);
            if (llama_batch_ext_add_token(batch, 0, token) != i ||
                !llama_batch_ext_set_pos(batch, i, &i) ||
                !llama_batch_ext_set_output_logits(batch, i, true)) return nullptr;
        }
        if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return nullptr;
        llama_synchronize(context);
        const auto * scores = llama_get_logits(context);
        if (!scores) return nullptr;
        for (int i = 0; i < n; ++i) {
            if (llama_get_logits_ith(context, i) != scores + i * vocabulary) return nullptr;
        }
        return scores;
    }
};
} // namespace

extern "C" {
void * krew_create(const char * path) noexcept {
    try {
        auto r = std::make_unique<runtime>();
        if (!r->load(path)) return nullptr;
        return r.release();
    } catch (...) {
        return nullptr;
    }
}

// The returned buffer belongs to this runtime until the next call or close.
const float * krew_logits(void * handle, const int64_t * ids, int n) noexcept {
    try {
        return static_cast<runtime *>(handle)->forward(ids, n);
    } catch (...) {
        return nullptr;
    }
}

void krew_release(void * handle) noexcept {
    delete static_cast<runtime *>(handle);
}
}
