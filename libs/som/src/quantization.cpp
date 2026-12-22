#include "../include/som/quantization.h"

#include <cmath>

QuantizationInfo SampleSumQuantizationInfoPolicy::calculate_quantization_info(FeatureInfo feature_info, size_t num_samples, size_t num_hosts)
{
    double min_sum = std::min(0.0, feature_info.min_value * static_cast<double>(num_samples));
    double max_sum = std::max(0.0, feature_info.max_value * static_cast<double>(num_samples));

    double offset = -min_sum;
    uint64_t quantized_max = (static_cast<uint64_t>(1) << feature_info.bits_precision) - 1;
    double scale = static_cast<double>(quantized_max) / (max_sum - min_sum);

    return {
        .offset = offset,
        .scale = scale,
        .feature_info = feature_info,
        .num_hosts = num_hosts,
        .quantized_max = quantized_max
    };
}

uint64_t AffineQuantizationPolicy::quantize(float value, const QuantizationInfo &quant_info)
{
    auto scaled = static_cast<float>(std::round((static_cast<double>(value) + quant_info.offset) * quant_info.scale));
    auto max_scaled = static_cast<float>(quant_info.quantized_max);

    if (scaled < 0)
        scaled = 0;

    if (scaled > max_scaled)
        scaled = max_scaled;

    return static_cast<uint64_t>(scaled);
}

float AffineQuantizationPolicy::dequantize(uint64_t value, const QuantizationInfo &quant_info)
{
    return static_cast<float>((static_cast<double>(value) / quant_info.scale) - (static_cast<double>(quant_info.num_hosts) * quant_info.offset));
}
