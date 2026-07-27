#include <gtest/gtest.h>

#include "paillier/paillier.h"
#include "som/encrypted_som.h"


TEST(PaillierBitPackingTests, RoundTripCrossBlock) {
    std::vector<uint64_t> values_to_pack(500, 0x0000000000014077);
    size_t bits_to_pack = 17;

    std::vector<uint8_t> packed(Paillier::plain_bytes * 5, 0);

    PaillierBitPacker packer(packed);

    for (auto&& val : values_to_pack)
        packer.pack_next(val, bits_to_pack);

    std::vector<uint64_t> values_unpacked;
    values_unpacked.reserve(values_to_pack.size());

    PaillierBitUnpacker unpacker(packed);

    for (size_t i = 0; i < values_to_pack.size(); ++i)
        values_unpacked.push_back(unpacker.unpack_next(bits_to_pack));

    EXPECT_EQ(values_to_pack, values_unpacked);
}


TEST(AffineQuantizationStrategy, Quantization) {
    constexpr FeatureInfo f_info_shared = {5, 5, 15};
    constexpr size_t num_hosts_shared = 1;
    
    // offset
    float val_1 = -5;
    QuantizationInfo q_info_1{ 
        .offset = 5,
        .scale = 1,
        .feature_info = f_info_shared,
        .num_hosts = num_hosts_shared
    };

    uint64_t q_1 = AffineQuantizationStrategy::quantize(val_1, q_info_1);
    EXPECT_EQ(q_1, 0);

    // offset to positive val and preserve precision
    float val_2 = -4.2869;
    QuantizationInfo q_info_2{ 
        .offset = 5 / 0.0001,
        .scale = 0.0001,
        .feature_info = f_info_shared,
        .num_hosts = num_hosts_shared
    };

    uint64_t q_2 = AffineQuantizationStrategy::quantize(val_2, q_info_2);
    EXPECT_EQ(q_2, 7131);
    
    // clamp to max
    float val_3 = 2000;
    QuantizationInfo q_info_3{ 
        .offset = 0,
        .scale = 1,
        .feature_info = FeatureInfo{ .min_value = 5, .max_value = 15, .bits_precision = 8 },
        .num_hosts = num_hosts_shared
    };

    uint64_t q_3 = AffineQuantizationStrategy::quantize(val_3, q_info_3);
    EXPECT_EQ(q_3, 255);

    // clamp to min
    float val_4 = -35;
    QuantizationInfo q_info_4{ 
        .offset = 34,
        .scale = 1,
        .feature_info = FeatureInfo{ .min_value = 5, .max_value = 15, .bits_precision = 8 },
        .num_hosts = num_hosts_shared
    };

    uint64_t q_4 = AffineQuantizationStrategy::quantize(val_4, q_info_4);
    EXPECT_EQ(q_4, 0);
}

TEST(AffineQuantizationStrategy, Dequantization) {
    constexpr FeatureInfo f_info_shared = {5, 5, 15};
    constexpr size_t num_hosts_shared = 1;
    
    uint64_t val_1 = 0;
    QuantizationInfo q_info_1{ 
        .offset = 5,
        .scale = 1,
        .feature_info = f_info_shared,
        .num_hosts = num_hosts_shared
    };

    float deq_1 = AffineQuantizationStrategy::dequantize(val_1, q_info_1);
    EXPECT_EQ(deq_1, -5);

    uint64_t val_2 = 7131;
    QuantizationInfo q_info_2{ 
        .offset = 5 / 0.0001,
        .scale = 0.0001,
        .feature_info = f_info_shared,
        .num_hosts = num_hosts_shared
    };

    float deq_2 = AffineQuantizationStrategy::dequantize(val_2, q_info_2);
    EXPECT_FLOAT_EQ(deq_2, -4.2869);
    
    uint64_t val_3 = 255;
    QuantizationInfo q_info_3{ 
        .offset = 0,
        .scale = 1,
        .feature_info = FeatureInfo{ .min_value = 5, .max_value = 15, .bits_precision = 8 },
        .num_hosts = num_hosts_shared
    };

    float deq_3 = AffineQuantizationStrategy::dequantize(val_3, q_info_3);
    EXPECT_EQ(deq_3, 255);

    uint64_t val_4 = 0;
    QuantizationInfo q_info_4{ 
        .offset = 34,
        .scale = 1,
        .feature_info = FeatureInfo{ .min_value = 5, .max_value = 15, .bits_precision = 8 },
        .num_hosts = num_hosts_shared
    };

    float deq_4 = AffineQuantizationStrategy::dequantize(val_4, q_info_4);
    EXPECT_EQ(deq_4, -34);

    // dequantization of value which was added to another quantized val
    
    uint64_t val_5 = 2 * 7131;
    QuantizationInfo q_info_5{ 
        .offset = 5 / 0.0001,
        .scale = 0.0001,
        .feature_info = f_info_shared,
        .num_hosts = 2 
    };

    float deq_5 = AffineQuantizationStrategy::dequantize(val_5, q_info_5);
    EXPECT_FLOAT_EQ(deq_5, 2 * -4.2869);
}


TEST(InOrderUpdatePackingStrategyTests, CalculatesNumBlocksCorrectly) {
    std::vector<QuantizationInfo> feature_quant_infos;

    feature_quant_infos.push_back(
        QuantizationInfo{ 5, 5, FeatureInfo{1, 2, 15}, 5 }
    );

    feature_quant_infos.push_back(
        QuantizationInfo{ 5, 5, FeatureInfo{1, 2, 17}, 5 }
    );

    feature_quant_infos.push_back(
        QuantizationInfo{ 5, 5, FeatureInfo{1, 2, 22}, 5 }
    );

    feature_quant_infos.push_back(
        QuantizationInfo{ 5, 5, FeatureInfo{1, 2, 29}, 5 }
    );

    QuantizationInfo counts_quant_info{ 5, 5, FeatureInfo{1, 2, 20}, 5 };

    size_t padding_bits = 20;
    size_t num_centroids = 25;

    size_t num_blocks = InOrderUpdatePackingStrategy::calculate_num_blocks(
        feature_quant_infos, 
        counts_quant_info, 
        padding_bits,
        num_centroids
    );

    EXPECT_EQ(num_blocks, 2);
}

TEST(InOrderUpdatePackingStrategyTests, RoundTrip) {
    ModelUpdate update;
    update.sums = std::vector<float>{ 1.51250, 5.1459, 32.56326, 2.3534, 3.5291, 7.4256 };
    update.counts = std::vector<float>{ 2, 3 };

    struct MockQuantizationStrategy {
        uint64_t  quantize(float value, const QuantizationInfo& quant_info) {
            float scaled = std::round(value / quant_info.scale + quant_info.offset);

            float max_value = static_cast<float>((static_cast<uint64_t>(1) << quant_info.feature_info.bits_precision) - 1);
            
            if (scaled < 0)
                scaled = 0;

            if (scaled > max_value)
                scaled = max_value;

            return static_cast<uint64_t>(scaled);
        }

        float dequantize(uint64_t value, const QuantizationInfo& quant_info) {
            return quant_info.scale * (static_cast<float>(value) - quant_info.num_hosts * quant_info.offset);
        }
    };
    
    std::vector<QuantizationInfo> feature_quant_infos;

    feature_quant_infos.push_back(
        QuantizationInfo{ 5, 5, FeatureInfo{1, 0.00001, 15}, 1 }
    );

    feature_quant_infos.push_back(
        QuantizationInfo{ 5, 5, FeatureInfo{1, 0.00001, 17}, 1 }
    );

    feature_quant_infos.push_back(
        QuantizationInfo{ 5, 5, FeatureInfo{1, 0.00001, 22}, 1 }
    );

    QuantizationInfo counts_quant_info{ 5, 5, FeatureInfo{1, 0.00001, 20}, 5 };

    size_t padding_bits = 20;
    size_t num_centroids = update.counts.size();

    size_t num_blocks = InOrderUpdatePackingStrategy::calculate_num_blocks(
        feature_quant_infos, 
        counts_quant_info, 
        padding_bits,
        num_centroids
    );

    std::vector<uint8_t> blocks(Paillier::plain_bytes * num_blocks, 0);

    InOrderUpdatePackingStrategy::quantize_and_pack<AffineQuantizationStrategy>(
        update, 
        feature_quant_infos,
        counts_quant_info, 
        padding_bits,
        blocks
    );

    ModelUpdate update_out;
    update_out.sums = std::vector<float>(update.sums.size(), 0);
    update_out.counts = std::vector<float>(update.counts.size(), 0);

    InOrderUpdatePackingStrategy::unpack_and_dequantize<AffineQuantizationStrategy>(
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
