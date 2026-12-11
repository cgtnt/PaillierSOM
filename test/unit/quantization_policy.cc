#include <gtest/gtest.h>

#include "paillier/paillier.h"
#include "som/coordinator.h"
#include "som/data_host.h"

TEST(AffineQuantizationStrategy, Quantization) {
    constexpr FeatureInfo f_info_shared = {5, 5, 15};
    constexpr size_t num_hosts_shared = 1;

    // offset
    float val_1 = -5;
    QuantizationInfo q_info_1{
        .offset = 5,
        .scale = 1,
        .feature_info = f_info_shared,
        .num_hosts = num_hosts_shared,
        .quantized_max = 50000000
    };

    uint64_t q_1 = AffineQuantizationPolicy::quantize(val_1, q_info_1);
    EXPECT_EQ(q_1, 0);

    // offset to positive val and preserve precision
    float val_2 = -4.2869;
    QuantizationInfo q_info_2{
        .offset = 5,
        .scale = 10000,
        .feature_info = f_info_shared,
        .num_hosts = num_hosts_shared,
        .quantized_max = 50000000
    };

    uint64_t q_2 = AffineQuantizationPolicy::quantize(val_2, q_info_2);
    EXPECT_EQ(q_2, 7131);

    // clamp to max
    float val_3 = 2000;
    QuantizationInfo q_info_3{
        .offset = 0,
        .scale = 1,
        .feature_info = FeatureInfo{ .min_value = 5, .max_value = 15, .bits_precision = 8 },
        .num_hosts = num_hosts_shared,
        .quantized_max = 255
    };

    uint64_t q_3 = AffineQuantizationPolicy::quantize(val_3, q_info_3);
    EXPECT_EQ(q_3, 255);

    // clamp to min
    float val_4 = -35;
    QuantizationInfo q_info_4{
        .offset = 34,
        .scale = 1,
        .feature_info = FeatureInfo{ .min_value = 5, .max_value = 15, .bits_precision = 8 },
        .num_hosts = num_hosts_shared,
        .quantized_max = 255
    };

    uint64_t q_4 = AffineQuantizationPolicy::quantize(val_4, q_info_4);
    EXPECT_EQ(q_4, 0);
}

TEST(AffineQuantizationStrategy, Dequantization) {
    constexpr FeatureInfo f_info_shared = {-5, -5, 15};
    constexpr size_t num_hosts_shared = 1;

    uint64_t val_1 = 0;
    QuantizationInfo q_info_1{
        .offset = 5,
        .scale = 1,
        .feature_info = f_info_shared,
        .num_hosts = num_hosts_shared
    };

    float deq_1 = AffineQuantizationPolicy::dequantize(val_1, q_info_1);
    EXPECT_EQ(deq_1, -5);

    uint64_t val_2 = 7131;
    QuantizationInfo q_info_2{
        .offset = 5,
        .scale = 10000,
        .feature_info = f_info_shared,
        .num_hosts = num_hosts_shared
    };

    float deq_2 = AffineQuantizationPolicy::dequantize(val_2, q_info_2);
    EXPECT_FLOAT_EQ(deq_2, -4.2869);

    uint64_t val_3 = 255;
    QuantizationInfo q_info_3{
        .offset = 0,
        .scale = 1,
        .feature_info = FeatureInfo{ .min_value = 5, .max_value = 15, .bits_precision = 8 },
        .num_hosts = num_hosts_shared
    };

    float deq_3 = AffineQuantizationPolicy::dequantize(val_3, q_info_3);
    EXPECT_EQ(deq_3, 255);

    uint64_t val_4 = 0;
    QuantizationInfo q_info_4{
        .offset = 34,
        .scale = 1,
        .feature_info = FeatureInfo{ .min_value = 5, .max_value = 15, .bits_precision = 8 },
        .num_hosts = num_hosts_shared
    };

    float deq_4 = AffineQuantizationPolicy::dequantize(val_4, q_info_4);
    EXPECT_EQ(deq_4, -34);

    // dequantization of value which was added to another quantized val

    uint64_t val_5 = 2 * 7131;
    QuantizationInfo q_info_5{
        .offset = 5,
        .scale = 10000,
        .feature_info = f_info_shared,
        .num_hosts = 2
    };

    float deq_5 = AffineQuantizationPolicy::dequantize(val_5, q_info_5);
    EXPECT_FLOAT_EQ(deq_5, 2 * -4.2869);
}