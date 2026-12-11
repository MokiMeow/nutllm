#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli.hpp"
#include "generate.hpp"
#include "llama2.hpp"
#include "perplexity.hpp"
#include "tokenizer.hpp"

namespace {

size_t parse_size(const char *text, const char *option) {
    errno = 0;
    char *end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (*text < '0' || *text > '9' || errno != 0 || end == text || *end != '\0' ||
        value > std::numeric_limits<size_t>::max())
        throw std::invalid_argument(std::string("invalid ") + option);
    return size_t(value);
}

float parse_float(const char *text, const char *option) {
    errno = 0;
    char *end = nullptr;
    const float value = std::strtof(text, &end);
    if (errno != 0 || end == text || *end != '\0')
        throw std::invalid_argument(std::string("invalid ") + option);
    return value;
}

const char *take_value(int argc, char **argv, int &index) {
    if (index + 1 >= argc)
        throw std::invalid_argument(std::string("missing value for ") +
                                    argv[index]);
    return argv[++index];
}

void usage(FILE *stream = stderr) {
    std::fprintf(
        stream,
        "usage: nutllm --model FILE --vocab FILE --merges FILE "
        "--prompt TEXT [--prompt TEXT ...] [options]\n"
        "   or: nutllm --model FILE --tokenizer FILE "
        "--prompt TEXT [--prompt TEXT ...] [--max-tokens N] [--temperature T] "
        "[--top-k K] [--top-p P] [--seed N] [--threads N] "
        "[--quant fp32|int8|int4] [--stats]\n"
        "Score one prompt with --score or --score-details and omit generation options. "
        "Output is JSON.\n");
}

void print_stats(const std::string &format, size_t threads,
                 double load_seconds, size_t model_bytes,
                 const GenerationStats &stats) {
    const double prefill_rate =
        stats.prefill_seconds > 0.0 ?
            double(stats.prefill_tokens) / stats.prefill_seconds : 0.0;
    const double decode_rate =
        stats.decode_seconds > 0.0 ?
            double(stats.generated_tokens) / stats.decode_seconds : 0.0;
    std::fprintf(
        stderr,
        "stats format=%s threads=%zu model_mib=%.2f load_s=%.3f "
        "prefill_tokens=%zu prefill_tok_s=%.3f decode_tokens=%zu "
        "decode_tok_s=%.3f reused_prefix_tokens=%zu kv_cache_bytes=%zu\n",
        format.c_str(), threads,
        double(model_bytes) / (1024.0 * 1024.0), load_seconds,
        stats.prefill_tokens, prefill_rate, stats.generated_tokens,
        decode_rate, stats.reused_prefix_tokens, stats.kv_cache_bytes);
}

template <typename Model, typename ModelTokenizer>
void run_prompt(const Model &model, const ModelTokenizer &tokenizer,
                const std::vector<std::string> &prompts,
                const SamplingConfig &sampling, const std::string &format,
                double load_seconds, bool show_stats, bool scoring, bool details) {
    if (scoring) {
        const auto score = score_prompt(model, tokenizer.encode(prompts.front()), sampling.threads, details);
        std::printf("{\"format\":\"%s\",\"scored_tokens\":%zu,\"mean_nll\":%.17g,\"perplexity\":%.17g",
                    format.c_str(), score.scored_tokens, score.mean_nll, score.perplexity);
        if (details) {
            std::printf(",\"tokens\":[");
            size_t correct = 0;
            for (size_t i = 0; i < score.details.size(); ++i) {
                const auto &token = score.details[i];
                correct += token.expected == token.predicted;
                std::printf("%s{\"position\":%zu,\"expected\":%zu,\"predicted\":%zu,\"nll\":%.17g}",
                            i ? "," : "", i + 1, token.expected, token.predicted, token.nll);
            }
            std::printf("],\"correct\":%zu", correct);
        }
        std::puts("}");
        return;
    }
    std::vector<std::vector<int>> prompt_tokens;
    prompt_tokens.reserve(prompts.size());
    for (const auto &prompt : prompts)
        prompt_tokens.push_back(tokenizer.encode(prompt));
    const auto results = generate_prompts(model, prompt_tokens, sampling);
    for (size_t i = 0; i < results.size(); i++) {
        auto &complete = prompt_tokens[i];
        const auto &result = results[i];
        complete.insert(complete.end(), result.tokens.begin(), result.tokens.end());
        std::printf("%s\n", tokenizer.decode(complete).c_str());
        if (show_stats)
            print_stats(format, sampling.threads, load_seconds,
                        model.storage_bytes(), result.stats);
    }
}

} // namespace

int run_model_cli(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            usage(stdout);
            return 0;
        }
        std::string model_path;
        std::string vocabulary_path;
        std::string merges_path;
        std::string tokenizer_path;
        std::string quant_format = "fp32";
        std::vector<std::string> prompts;
        bool show_stats = false;
        bool scoring = false;
        bool details = false;
        std::string generation_option;
        SamplingConfig sampling;
        for (int index = 1; index < argc; index++) {
            const std::string option = argv[index];
            if (option == "--stats" || option == "--max-tokens" || option == "--temperature" ||
                option == "--top-p" || option == "--top-k" || option == "--seed")
                generation_option = option;
            if (option == "--model")
                model_path = take_value(argc, argv, index);
            else if (option == "--vocab")
                vocabulary_path = take_value(argc, argv, index);
            else if (option == "--merges")
                merges_path = take_value(argc, argv, index);
            else if (option == "--tokenizer")
                tokenizer_path = take_value(argc, argv, index);
            else if (option == "--quant")
                quant_format = take_value(argc, argv, index);
            else if (option == "--stats")
                show_stats = true;
            else if (option == "--score-details")
                scoring = details = true;
            else if (option == "--score")
                scoring = true;
            else if (option == "--prompt")
                prompts.emplace_back(take_value(argc, argv, index));
            else if (option == "--max-tokens")
                sampling.max_tokens =
                    parse_size(take_value(argc, argv, index), "--max-tokens");
            else if (option == "--temperature")
                sampling.temperature =
                    parse_float(take_value(argc, argv, index),
                                "--temperature");
            else if (option == "--top-p")
                sampling.top_p =
                    parse_float(take_value(argc, argv, index), "--top-p");
            else if (option == "--top-k")
                sampling.top_k =
                    parse_size(take_value(argc, argv, index), "--top-k");
            else if (option == "--threads")
                sampling.threads =
                    parse_size(take_value(argc, argv, index), "--threads");
            else if (option == "--seed") {
                const size_t seed =
                    parse_size(take_value(argc, argv, index), "--seed");
                if (seed > std::numeric_limits<uint32_t>::max())
                    throw std::invalid_argument("invalid --seed");
                sampling.seed = uint32_t(seed);
            } else {
                throw std::invalid_argument("unknown option " + option);
            }
        }
        if (scoring && !generation_option.empty())
            throw std::invalid_argument("--score cannot be combined with " + generation_option);
        if (scoring && prompts.size() != 1)
            throw std::invalid_argument("--score requires exactly one --prompt");
        const bool llama2_format = !tokenizer_path.empty();
        const bool byte_bpe_format =
            !vocabulary_path.empty() && !merges_path.empty();
        const bool any_byte_bpe_option =
            !vocabulary_path.empty() || !merges_path.empty();
        if (model_path.empty() || prompts.empty() ||
            (llama2_format && any_byte_bpe_option) ||
            (!llama2_format && !byte_bpe_format) ||
            (!llama2_format && quant_format != "fp32") ||
            (quant_format != "fp32" && quant_format != "int8" &&
             quant_format != "int4")) {
            usage();
            return 2;
        }
        for (const auto &prompt : prompts) {
            if (prompt.empty()) {
                usage();
                return 2;
            }
        }
        if (llama2_format) {
            if (quant_format == "fp32") {
                const auto load_start = std::chrono::steady_clock::now();
                ModelWeights model = load_llama2c_model(model_path);
                const double load_seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - load_start).count();
                Llama2Tokenizer tokenizer = Llama2Tokenizer::load(
                    tokenizer_path, model.config.vocab_size);
                run_prompt(model, tokenizer, prompts, sampling,
                           quant_format, load_seconds, show_stats, scoring, details);
            } else {
                const QuantType type = quant_format == "int8" ?
                                           QuantType::int8 :
                                           QuantType::int4;
                const auto load_start = std::chrono::steady_clock::now();
                QuantizedModelWeights model =
                    load_llama2c_quantized_model(model_path, type);
                const double load_seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - load_start).count();
                Llama2Tokenizer tokenizer = Llama2Tokenizer::load(
                    tokenizer_path, model.config.vocab_size);
                run_prompt(model, tokenizer, prompts, sampling,
                           quant_format, load_seconds, show_stats, scoring, details);
            }
        } else {
            const auto load_start = std::chrono::steady_clock::now();
            ModelWeights model = load_model(model_path);
            const double load_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - load_start).count();
            Tokenizer tokenizer =
                Tokenizer::load(vocabulary_path, merges_path);
            if (tokenizer.vocabulary_size() != model.config.vocab_size)
                throw std::runtime_error(
                    "tokenizer vocabulary does not match model");
            run_prompt(model, tokenizer, prompts, sampling,
                       quant_format, load_seconds, show_stats, scoring, details);
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "nutllm: %s\n", error.what());
        return 1;
    }
}
