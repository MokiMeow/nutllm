#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "generate.hpp"
#include "loader.hpp"
#include "llama2.hpp"
#include "perplexity.hpp"
#include "selftest.hpp"
#include "tokenizer.hpp"

namespace {

bool expect_rejected_truncation() {
    const char *source_path = "tests/fixtures/tiny.safetensors";
    const char *truncated_path = "build/truncated.safetensors";
    std::ifstream source(source_path, std::ios::binary);
    std::ofstream truncated(truncated_path, std::ios::binary);
    char bytes[12] = {};
    source.read(bytes, sizeof(bytes));
    truncated.write(bytes, source.gcount());
    truncated.close();
    try {
        (void)SafeTensorFile::load(truncated_path);
    } catch (const std::runtime_error &error) {
        return std::string(error.what()).find("truncated") !=
               std::string::npos;
    }
    return false;
}

size_t expected_storage_bytes(const ModelWeights &model) {
    size_t elements =
        model.embeddings.size() + model.final_norm.size() +
        model.lm_head.size();
    for (const LayerWeights &layer : model.layers) {
        elements += layer.query.size() + layer.key.size() +
                    layer.value.size() + layer.output.size() +
                    layer.gate.size() + layer.up.size() +
                    layer.down.size() + layer.attention_norm.size() +
                    layer.ffn_norm.size();
    }
    return elements * sizeof(float);
}

template <typename Model>
bool check_shared_prefix(const Model &model, const std::vector<int> &prefix,
                         const SamplingConfig &sampling) {
    auto left = prefix;
    left.push_back(2);
    auto right = prefix;
    right.push_back(3);
    const size_t capacity = std::min(model.config.max_seq, left.size() + sampling.max_tokens);
    const size_t cache_bytes = 2 * model.config.layers * capacity *
                               model.config.kv_dim() * sizeof(float);
    const std::vector<std::vector<int>> prompts{left, prefix, right, left};
    const auto results = generate_prompts(model, prompts, sampling);
    if (results.size() != prompts.size())
        return false;
    const size_t expected[] = {prefix.size(), 0, prefix.size(), left.size()};
    for (size_t i = 0; i < prompts.size(); i++) {
        const auto &result = results[i];
        const size_t reused = expected[i];
        if (result.tokens != generate_tokens_cached(model, prompts[i], sampling)
                || result.stats.reused_prefix_tokens != reused
                || result.stats.kv_cache_bytes != cache_bytes
                || result.stats.prefill_tokens + reused != prompts[i].size())
            return false;
    }

    // Two unrelated groups, a strict prefix, nested forks and a duplicate
    // arrive out of order. Each distinct nonempty token prefix costs one step.
    const std::vector<std::vector<int>> mixed{
        {1, 2, 3}, {0, 1}, {1, 2}, {0, 1, 2}, {1, 2, 3}, {1, 3}, {0, 1, 0}};
    const size_t reuse[] = {2, 0, 0, 2, 3, 1, 2};
    const auto grouped = generate_prompts(model, mixed, sampling);
    if (grouped.size() != mixed.size())
        return false;
    for (size_t i = 0; i < mixed.size(); i++) {
        const auto &result = grouped[i];
        if (result.tokens != generate_tokens_cached(model, mixed[i], sampling) ||
            result.stats.reused_prefix_tokens != reuse[i] ||
            result.stats.prefill_tokens + reuse[i] != mixed[i].size())
            return false;
    }
    return true;
}

bool check_batch_boundaries(const ModelWeights &model, const SamplingConfig &sampling) {
    const std::vector<int> full(model.config.max_seq, 0);
    const auto full_results = generate_prompts(model, {full, full}, sampling);
    if (full_results.size() != 2 || !full_results[0].tokens.empty() ||
        !full_results[1].tokens.empty() ||
        full_results[0].stats.prefill_tokens != full.size() ||
        full_results[1].stats.prefill_tokens != 0 ||
        full_results[1].stats.reused_prefix_tokens != full.size() ||
        !generate_prompts(model, {}, sampling).empty())
        return false;
    SamplingConfig prefill_only = sampling;
    prefill_only.max_tokens = 0;
    GenerationStats stats;
    if (!generate_tokens_cached(model, {0}, prefill_only, &stats).empty() ||
        stats.kv_cache_bytes != 2 * model.config.layers * model.config.kv_dim() * sizeof(float))
        return false;
    try {
        (void)generate_prompts(model, {{0}, {0, -1}}, sampling);
    } catch (const std::out_of_range &) {
        return true;
    }
    return false;
}

bool check_score_overflow() {
    auto model = load_model("tests/fixtures/tiny.safetensors");
    model.lm_head.at(1, 0) = 1000.0f;
    try {
        (void)score_prompt(model, {0, 2}, 1);
    } catch (const std::overflow_error &) {
        return true;
    }
    return false;
}

} // namespace

bool run_loader_selftests() {
    try {
        ModelWeights model =
            load_model("tests/fixtures/tiny.safetensors");
        Tokenizer tokenizer = Tokenizer::load(
            "tests/fixtures/tiny.vocab", "tests/fixtures/tiny.merges");
        const std::vector<int> prompt = tokenizer.encode("H");
        SamplingConfig greedy;
        greedy.max_tokens = 8;
        const std::vector<int> first =
            generate_tokens(model, prompt, greedy);
        const std::vector<int> second =
            generate_tokens(model, prompt, greedy);
        std::vector<int> complete = prompt;
        complete.insert(complete.end(), first.begin(), first.end());

        SamplingConfig sampled;
        sampled.max_tokens = 8;
        sampled.temperature = 0.7f;
        sampled.top_p = 0.9f;
        sampled.seed = 42;
        const std::vector<int> sampled_first =
            generate_tokens(model, prompt, sampled);
        const std::vector<int> sampled_second =
            generate_tokens(model, prompt, sampled);
        SamplingConfig top_one = sampled;
        top_one.top_k = 1;
        top_one.temperature = 100.0f;
        SamplingConfig unbounded = sampled;
        unbounded.top_k = model.config.vocab_size + 1;

        const bool generation_ok =
            model.config.layers == 2 && model.config.eos_token == 3 &&
            model.storage_bytes() == expected_storage_bytes(model) &&
            first == second && first == std::vector<int>({1, 2}) &&
            tokenizer.decode(complete) == "Hi!" &&
            sampled_first == sampled_second &&
            generate_tokens(model, prompt, unbounded) == sampled_first &&
            generate_tokens(model, prompt, top_one) == first &&
            generate_tokens_cached(model, prompt, top_one) == first;
        const bool malformed_ok = expect_rejected_truncation();
        ModelWeights llama2 =
            load_llama2c_model("tests/fixtures/tiny-llama2.bin");
        Llama2Tokenizer llama2_tokenizer = Llama2Tokenizer::load(
            "tests/fixtures/tiny-llama2.tokenizer",
            llama2.config.vocab_size);
        const std::vector<int> llama2_prompt =
            llama2_tokenizer.encode("H");
        const std::vector<int> llama2_generated =
            generate_tokens_cached(llama2, llama2_prompt, greedy);
        std::vector<int> llama2_complete = llama2_prompt;
        llama2_complete.insert(llama2_complete.end(),
                               llama2_generated.begin(),
                               llama2_generated.end());
        ModelWeights llama2_shared =
            load_llama2c_model("tests/fixtures/tiny-llama2-shared.bin");
        QuantizedModelWeights llama2_int8 =
            load_llama2c_quantized_model(
                "tests/fixtures/tiny-llama2.bin", QuantType::int8);
        QuantizedModelWeights llama2_int4 =
            load_llama2c_quantized_model(
                "tests/fixtures/tiny-llama2.bin", QuantType::int4);
        const std::vector<int> llama2_int8_generated =
            generate_tokens_cached(llama2_int8, llama2_prompt, greedy);
        const std::vector<int> llama2_int4_generated =
            generate_tokens_cached(llama2_int4, llama2_prompt, greedy);
        const bool llama2_ok =
            llama2.config.eos_token == 1 &&
            !llama2.tied_embeddings && llama2.lm_head.data() != nullptr &&
            llama2_shared.tied_embeddings &&
            llama2_shared.lm_head.data() == nullptr &&
            llama2_shared.output_weights().data() ==
                llama2_shared.embeddings.data() &&
            llama2_generated == std::vector<int>({4, 5}) &&
            llama2_int8_generated == llama2_generated &&
            llama2_int4_generated == llama2_generated &&
            llama2_tokenizer.decode(llama2_complete) == "Hi!";
        const auto unrelated = generate_prompts(model, {{0}, {1}}, greedy);
        const bool batch_ok =
            unrelated.size() == 2 &&
            unrelated[0].tokens == generate_tokens_cached(model, {0}, greedy) &&
            unrelated[1].tokens == generate_tokens_cached(model, {1}, greedy) &&
            unrelated[1].stats.reused_prefix_tokens == 0 &&
            check_batch_boundaries(model, greedy) &&
            check_shared_prefix(model, prompt, sampled) &&
            check_shared_prefix(llama2, llama2_prompt, greedy) &&
            check_shared_prefix(llama2_int8, llama2_prompt, greedy) &&
            check_shared_prefix(llama2_int4, llama2_prompt, greedy);
        std::printf(
            "  %s loader mmap/config + deterministic generation: %s\n",
            generation_ok && malformed_ok ? "ok" : "FAIL",
            generation_ok ? "Hi!" : "unexpected");
        std::printf("  %s truncated checkpoint rejected clearly\n",
                    malformed_ok ? "ok" : "FAIL");
        std::printf("  %s llama2.c fp32/INT8/INT4 + tokenizer: Hi!\n",
                    llama2_ok ? "ok" : "FAIL");
        std::printf("  %s shared-prefix branches and reuse counters across fp32/INT8/INT4\n",
                    batch_ok ? "ok" : "FAIL");
        const bool score_ok = check_score_overflow();
        std::printf("  %s score rejects overflowing perplexity\n", score_ok ? "ok" : "FAIL");
        return generation_ok && malformed_ok && llama2_ok && batch_ok && score_ok;
    } catch (const std::exception &error) {
        std::printf("  FAIL loader selftest: %s\n", error.what());
        return false;
    }
}
