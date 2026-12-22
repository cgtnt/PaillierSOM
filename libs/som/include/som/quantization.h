#ifndef QUANTIZATION_H_
#define QUANTIZATION_H_

#include <cstddef>
#include <cstdint>

struct FeatureInfo
{
    float min_value;
    float max_value;
    size_t bits_precision;
};

// TODO: validate bits_precision: must hold that: bits_precision + padding_bits
// <= 64

struct QuantizationInfo
{
    double offset;
    double scale;
    FeatureInfo feature_info;
    size_t num_hosts;
    uint64_t quantized_max;
};

struct SampleSumQuantizationInfoPolicy
{
    static QuantizationInfo calculate_quantization_info(FeatureInfo feature_info, size_t num_samples, size_t num_hosts);
};


struct AffineQuantizationPolicy
{
    static uint64_t quantize(float value, const QuantizationInfo &quant_info);
    static float dequantize(uint64_t value, const QuantizationInfo &quant_info);
};

#endif
