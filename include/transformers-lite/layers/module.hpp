#pragma once
#include <algorithm>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"

namespace transformers_lite {

/** @brief Weights that loadStateDict() could not match up, sorted by name. */
struct LoadResult {
    std::vector<std::string> missing_keys;    ///< weights of the layer that the state dict lacks; they keep their values
    std::vector<std::string> unexpected_keys; ///< entries of the state dict that the layer does not use
};

/**
 * @brief Base class of all layers, like torch.nn.Module.
 *
 * A layer owns its weights and provides two things:
 *   - stateDict(), which returns views of all its weights by name, including those of its sub-layers
 *   - forward(...), whose arguments depend on the layer, so it is not declared here; operator() does the same, so that
 *     layer(x) works as in PyTorch
 *
 * Layers can be moved but not copied.
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam T element type, e.g. float
 */
template <class Device, class T>
class Module {
 public:
    Module() = default;
    virtual ~Module() = default;
    Module(Module &&) noexcept = default;
    Module &operator=(Module &&) noexcept = default;
    Module(const Module &) = delete;
    Module &operator=(const Module &) = delete;

    /** @brief Views of all weights by name. Valid while this layer exists. */
    [[nodiscard]] virtual auto stateDict() const -> StateDict<T> = 0;

    /**
     * @brief Copy weights into this layer and its sub-layers, like torch.nn.Module.load_state_dict.
     *
     * Everything is checked first, so the layer is unchanged if this throws. stateDict is not needed afterwards.
     * A KVCache filled with the old weights is no longer valid.
     *
     * @param stateDict weights to copy; may be strided views
     * @param weightMapping names in stateDict of weights stored under another name than in stateDict() of this layer, e.g.
     *        {{"wq.weight", "q_proj.weight"}}. Several weights may be mapped to the same entry.
     * @param strict require the names to match exactly; otherwise load what matches
     * @return the names that did not match, which can only be non-empty if strict is false
     * @throws std::invalid_argument if strict and names do not match, if a shape differs, or if weightMapping has a name this layer lacks
     */
    auto loadStateDict(const StateDict<T> &stateDict, const WeightMapping &weightMapping = {}, bool strict = true) -> LoadResult {
        const StateDict<T> own = this->stateDict();
        for (const auto &[name, source] : weightMapping) {
            if (!own.contains(name)) {
                throw std::invalid_argument("loadStateDict: weightMapping has '" + name + "', which is not a weight of this layer");
            }
        }

        LoadResult result;
        std::set<std::string> used;
        std::vector<std::pair<TensorView<T>, TensorView<T>>> copies; // (from, to)
        for (const auto &[name, weight] : own) {
            const auto mapped = weightMapping.find(name);
            const std::string &source = mapped == weightMapping.end() ? name : mapped->second;
            if (!stateDict.contains(source)) {
                result.missing_keys.push_back(source == name ? name : name + " (mapped to " + source + ")");
                continue;
            }
            used.insert(source);
            const TensorView<T> &from = stateDict.at(source);
            if (from.shape() != weight.shape()) {
                std::ostringstream message;
                message << "loadStateDict: weight '" << source << "' must have shape " << weight.shape() << ", got " << from.shape();
                throw std::invalid_argument(message.str());
            }
            copies.emplace_back(from, weight);
        }
        for (const auto &[name, weight] : stateDict) {
            if (!used.contains(name)) {
                result.unexpected_keys.push_back(name);
            }
        }
        std::ranges::sort(result.missing_keys);
        std::ranges::sort(result.unexpected_keys);
        if (strict && !(result.missing_keys.empty() && result.unexpected_keys.empty())) {
            throw std::invalid_argument("loadStateDict: missing weights: [" + join(result.missing_keys) + "], unexpected weights: [" +
                                        join(result.unexpected_keys) + "]");
        }

        for (auto &[from, to] : copies) {
            if (from.data() == to.data()) {
                continue;
            }
            if (from.isContiguous()) {
                Device::copy(from.data(), to.data(), to.size());
            } else {
                for (size_t i = 0; i < to.size(); ++i) {
                    to[i] = from[i];
                }
            }
        }
        return result;
    }

 private:
    static auto join(const std::vector<std::string> &names) -> std::string {
        std::string result;
        for (const auto &name : names) {
            result += (result.empty() ? "" : ", ") + name;
        }
        return result;
    }
};

} // namespace transformers_lite
