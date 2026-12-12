#include "../../libs/som/include/som/quantization.h"

#include <gtest/gtest.h>

#include "paillier/paillier.h"
#include "som/coordinator.h"
#include "som/data_host.h"

TEST(InOrderUpdatePackingStrategyTests, CalculatesNumBlocksCorrectly) {
    std::vector<QuantizationInfo> feature_quant_infos;

    feature_quant_infos.push_back(
        SampleSumQuantizationInfoPolicy::calculate_quantization_info(FeatureInfo{1, 2, 15}, 1, 5)
    );

    feature_quant_infos.push_back(
        SampleSumQuantizationInfoPolicy::calculate_quantization_info(FeatureInfo{1, 2, 17}, 1, 5)
    );

    feature_quant_infos.push_back(
        SampleSumQuantizationInfoPolicy::calculate_quantization_info(FeatureInfo{1, 2, 22}, 1, 5)
    );

    feature_quant_infos.push_back(
        SampleSumQuantizationInfoPolicy::calculate_quantization_info(FeatureInfo{1, 2, 29}, 1, 5)
    );

    QuantizationInfo counts_quant_info = SampleSumQuantizationInfoPolicy::calculate_quantization_info(FeatureInfo{1, 2, 20}, 1, 5);

    size_t padding_bits = 20;
    size_t num_centroids = 25;

    size_t num_blocks = InOrderUpdatePackingPolicy::calculate_num_blocks(
        feature_quant_infos, 
        counts_quant_info, 
        padding_bits,
        PAILLIER_PACKING_BITS_PER_BLOCK,
        num_centroids
    );

    EXPECT_EQ(num_blocks, 2);
}

TEST(InOrderUpdatePackingStrategyTests, RoundTrip) {
    ModelUpdate update;
    update.sums = std::vector<float>{ 1.51250, 5.1459, 32.56326, 2.3534, 3.5291, 7.4256 };
    update.counts = std::vector<float>{ 2, 3 };

    std::vector<QuantizationInfo> feature_quant_infos;

    feature_quant_infos.push_back(
        SampleSumQuantizationInfoPolicy::calculate_quantization_info(FeatureInfo{1, 50, 30}, 1, 1)
    );

    feature_quant_infos.push_back(
        SampleSumQuantizationInfoPolicy::calculate_quantization_info(FeatureInfo{1, 50, 30}, 1, 1)
    );

    feature_quant_infos.push_back(
        SampleSumQuantizationInfoPolicy::calculate_quantization_info(FeatureInfo{1, 50, 30}, 1, 1)
    );

    QuantizationInfo counts_quant_info = SampleSumQuantizationInfoPolicy::calculate_quantization_info(FeatureInfo{1, 5, 30}, 1, 1);

    size_t padding_bits = 20;
    size_t num_centroids = update.counts.size();

    size_t num_blocks = InOrderUpdatePackingPolicy::calculate_num_blocks(
        feature_quant_infos, 
        counts_quant_info,
        padding_bits,
        PAILLIER_PACKING_BITS_PER_BLOCK,
        num_centroids
    );

    std::vector<uint8_t> blocks(Paillier::plain_bytes * num_blocks, 0);

    InOrderUpdatePackingPolicy::quantize_and_pack<AffineQuantizationPolicy>(
        update, 
        feature_quant_infos,
        counts_quant_info, 
        padding_bits,
        blocks
    );

    ModelUpdate update_out;
    update_out.sums = std::vector<float>(update.sums.size(), 0);
    update_out.counts = std::vector<float>(update.counts.size(), 0);

    InOrderUpdatePackingPolicy::unpack_and_dequantize<AffineQuantizationPolicy>(
        blocks, 
        feature_quant_infos,
        counts_quant_info, 
        padding_bits, 
        update_out
    );

    for (size_t i = 0; i < update.sums.size(); ++i) 
        EXPECT_FLOAT_EQ(update.sums[i], update_out.sums[i]);

    for (size_t i = 0; i < update.counts.size(); ++i) 
        EXPECT_FLOAT_EQ(update.counts[i], update_out.counts[i]);
}