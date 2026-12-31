#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <transformers-lite/hf/hf_loader.hpp>
#include <transformers-lite/hf/json.hpp>
#include <transformers-lite/layers/linear.hpp>
#include <vector>

using namespace transformers_lite;

TEST(Json, ReadsAllTypes) {
    const Json root = parseJson(R"( {"numbers": [1, -2.5e1], "text": "a\n\"b\"", "yes": true, "nothing": null} )");
    EXPECT_EQ(root["numbers"].asArray()[0].asInt(), 1);
    EXPECT_EQ(root["numbers"].asArray()[1].asFloat(), -25);
    EXPECT_EQ(root["text"].asString(), "a\n\"b\"");
    EXPECT_TRUE(root["yes"].isTrue());
    EXPECT_TRUE(root.find("nothing").isNull());
    EXPECT_TRUE(root.find("missing").isNull());
    EXPECT_ANY_THROW(static_cast<void>(parseJson(R"({"numbers": [1, )")));
}

TEST(Checkpoint, LoadsIntoALayer) {
    const auto path = std::filesystem::temp_directory_path() / ("test_" + std::to_string(getpid()) + ".safetensors");
    const std::string header = R"({"proj.weight": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}})";
    const uint64_t header_size = header.size();
    const std::vector<float> values{1, 2, 3, 4, 5, 6};
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(&header_size), sizeof(header_size));
    file << header;
    file.write(reinterpret_cast<const char *>(values.data()), 24);
    file.close();

    const Checkpoint checkpoint(path);
    Linear<CPU, float> layer(3, 2);
    checkpoint.loadInto(layer, {{"weight", "proj.weight"}});
    for (size_t i = 0; i < values.size(); ++i) {
        EXPECT_EQ(layer.weight()[i], values[i]);
    }
    EXPECT_THROW(checkpoint.loadInto(layer), std::runtime_error); // no "weight" in the file
    Linear<CPU, float> transposed(2, 3);
    EXPECT_THROW(checkpoint.loadInto(transposed, {{"weight", "proj.weight"}}), std::runtime_error);
    std::filesystem::remove(path);
}

TEST(AutoModel, ReadsConfig) {
    const std::string sizes = R"("hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 2, "num_attention_heads": 2, "vocab_size": 48)";
    const Json json = parseJson(R"({"model_type": "llama", "rope_theta": 5000.0, )" + sizes + "}");
    EXPECT_NO_THROW(detail::requireSupported(json));
    const TransformerConfig config = detail::readConfig(json, 128);
    EXPECT_EQ(config.embed_dim, 16);
    EXPECT_EQ(config.num_layers, 2);
    EXPECT_EQ(config.seq_len, 128);
    EXPECT_EQ(config.rope.theta, 5000);
    EXPECT_THROW(detail::requireSupported(parseJson(R"({"model_type": "gemma"})")), std::runtime_error);
}

TEST(AutoModel, ReadsQwen3Config) {
    const Json json = parseJson(R"({"model_type": "qwen3", "head_dim": 128, "hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 28,
                                    "num_attention_heads": 16, "num_key_value_heads": 8, "vocab_size": 151936})");
    EXPECT_NO_THROW(detail::requireSupported(json));
    const TransformerConfig config = detail::readConfig(json, 128);
    EXPECT_EQ(config.head_dim, 128);
    EXPECT_TRUE(config.qk_norm);
}

TEST(AutoModel, ReordersRowsForRope) {
    Tensor<CPU, float> weight(Shape(4, 1));
    for (size_t row = 0; row < 4; ++row) {
        weight(row, 0) = static_cast<float>(row);
    }
    detail::reorderForRope<CPU, float>(weight, 4);
    EXPECT_EQ(weight(0, 0), 0);
    EXPECT_EQ(weight(1, 0), 2);
    EXPECT_EQ(weight(2, 0), 1);
    EXPECT_EQ(weight(3, 0), 3);
}
