// Stream independent, tokenized requests through the upstream single-user API.
// Build outside the upstream checkout. Only IDs and measurements cross the pipe.
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>
#include "qwen4_config.h"

namespace {
using Clock = std::chrono::steady_clock;
constexpr int kContext = 4096;
constexpr int kVocabulary = 248320;

int run(const std::string& mode, const char* checkpoint, const char* ple,
        const char* draft) {
    Qwen4RuntimeOptions opts;
    opts.max_ctx = kContext;
    opts.prefill_chunk = 2048;
    opts.ple_fp8 = true;
    opts.ple_fp8_file = ple;
    opts.kv_nvfp4 = true;
    opts.indexer_fp8 = true;
    opts.gdn_state_bf16 = true;
    if (mode == "df") {
        opts.dflash2_dir = draft;
        opts.dflash2_nvfp4 = true;
        opts.dflash2_adaptive = true;
        opts.suffix_spec = true;
    } else if (mode == "mtp") {
        opts.mtp_depth = 3;
        opts.mtp_adaptive = true;
        opts.draft_vocab = 65536;
    } else if (mode != "base") {
        return 2;
    }

    double seconds = 0;
    std::unique_ptr<Qwen4Engine, decltype(&qwen4_engine_free)> engine(
        qwen4_engine_load(checkpoint, nullptr, opts, &seconds), qwen4_engine_free);
    if (!engine) return 3;
    const auto& config = qwen4_engine_config(engine.get());
    if (config.vocab_size != kVocabulary || config.eos_token_id_0 != 248046 ||
        config.eos_token_id_1 != 248044) return 4;
    std::cout << std::setprecision(17) << "SPARK_READY " << mode << " "
              << seconds << std::endl;
    int count, limit;
    while (std::cin >> count) {
        if (!count) return 0;
        if (!(std::cin >> limit) || limit < 1 || limit > 512 || count < 1 ||
            count > kContext - limit) return 5;
        std::vector<int32_t> ids(count);
        for (auto& token : ids) {
            if (!(std::cin >> token) || token < 0 || token >= kVocabulary) return 6;
        }
        // qwen4_engine_generate resets its session at the start of each call.
        std::vector<int32_t> out;
        Qwen4BenchStats stats{};
        if (cudaDeviceSynchronize() != cudaSuccess) return 7;
        const auto start = Clock::now();
        if (!qwen4_engine_generate(engine.get(), ids, limit, out, &stats) ||
            cudaDeviceSynchronize() != cudaSuccess) return 8;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now() - start).count();
        if (out.empty() || out.size() > static_cast<size_t>(limit) ||
            stats.prefill_tokens != ids.size() || stats.decode_tokens + 1 != out.size())
            return 9;
        std::cout << "SPARK_RESULT " << count << ' ' << limit << ' ' << ns << ' '
                  << stats.prefill_ms << ' ' << stats.decode_ms << ' '
                  << stats.graph_capture_ms << ' ' << stats.peak_gpu_gb << ' '
                  << stats.mtp_drafted << ' ' << stats.mtp_accepted << ' '
                  << stats.mtp_cycles << ' ' << stats.dflash2_hits << ' '
                  << stats.suffix_hits << ' ' << stats.mtp_fallback_hits << ' '
                  << out.size();
        for (const auto id : out) std::cout << ' ' << id;
        std::cout << std::endl;
    }
    return 10;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) return 1;
    return run(argv[1], argv[2], argv[3], argv[4]);
}
