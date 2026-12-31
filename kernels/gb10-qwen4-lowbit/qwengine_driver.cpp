// Feed exactly the already-tokenized Qwen4 requests to a pinned public C++ API.
// There is no socket, tokenizer call, prefix reuse or cross-request suffix lookup.
#include <qwengine/engine.h>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using clock_type = std::chrono::steady_clock;
using backend = qwengine::SpeculativeBackend;

std::int64_t duration_ns(clock_type::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now() - start).count();
}

std::int64_t ns(double seconds) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(seconds)).count();
}

void serve(const std::string& mode, const char* model, const char* draft) {
    qwengine::EngineOptions config;
    config.model_dir = model;
    config.max_context = 4096;
    config.prefill_chunk = 2048;
    config.kv_cache = qwengine::KvCacheStorage::K8V8;
    config.enable_vision = false;
    config.use_cuda_graph = true;
    if (mode == "df") {
        config.dflash_dir = draft;
        config.speculative.backend = backend::DFlash;
    } else if (mode == "mtp") {
        config.speculative.backend = backend::Mtp;
    } else if (mode == "base") {
        config.speculative.backend = backend::None;
    } else {
        throw std::invalid_argument("expected base, mtp or df");
    }
    const auto load = clock_type::now();
    qwengine::Engine engine(config);
    std::cout << "QW_READY " << mode << ' ' << duration_ns(load) << std::endl;
    for (int n = 0; std::cin >> n && n != 0;) {
        int limit = 0;
        if (!(std::cin >> limit) || n < 0 || n >= 4096 || limit < 1 || limit > 4096 - n)
            throw std::invalid_argument("out of context");
        std::vector<qwengine::TokenId> prompt(n);
        for (auto& id : prompt)
            if (!(std::cin >> id) || id < 0 || id >= 248320)
                throw std::invalid_argument("bad input token");
        qwengine::RequestOptions request;
        request.execution.requested_output_tokens = limit;
        request.execution.allow_prefix_reuse = false;
        auto& sampling = request.execution.sampling;
        sampling.temperature = 0.0F;
        sampling.presence_penalty = 0.0F;
        sampling.frequency_penalty = 0.0F;
        sampling.top_p = 1.0F;
        sampling.top_k = 0;
        sampling.min_p = 0.0F;
        sampling.seed = 741;
        request.stop.include_model_defaults = false;
        request.stop.token_ids = {248044, 248046};
        request.output.raw = true;
        const auto start = clock_type::now();
        auto ready = engine.prepare_tokens(std::move(prompt), false);
        const auto out = engine.generate(std::move(ready), request);
        const auto total = duration_ns(start);
        const auto& stats = out.speculative;
        if (out.prompt.prompt_tokens != static_cast<std::uint32_t>(n)
            || out.reused_prompt_tokens || stats.backend != config.speculative.backend
            || stats.lookup_rounds || out.thinking.injected_tokens)
            throw std::logic_error("unexpected input, backend or reuse");
        std::cout << "QW_RESULT " << mode << ' ' << n << ' ' << limit << ' ' << total
                  << ' ' << ns(out.timings.prefill_seconds)
                  << ' ' << ns(out.timings.decode_seconds)
                  << ' ' << ns(out.timings.first_token_seconds)
                  << ' ' << out.reused_prompt_tokens << ' ' << stats.rounds
                  << ' ' << stats.plain_steps << ' ' << stats.mtp_rounds
                  << ' ' << stats.lookup_rounds << ' ' << stats.drafted_tokens
                  << ' ' << stats.accepted_tokens << ' ' << out.generated_token_ids.size();
        for (auto id : out.generated_token_ids) std::cout << ' ' << id;
        std::cout << std::endl;
    }
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("usage: qw_peer MODE MODEL_DIR DRAFT_DIR");
    serve(argv[1], argv[2], argv[3]);
    return 0;
} catch (const std::exception& err) {
    std::cerr << err.what() << '\n';
    return 1;
}
