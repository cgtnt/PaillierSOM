#include "../include/som/quantization.h"

#include <cmath>

QuantizationInfo NumHostsQuantizationInfoPolicy::calculate_quantization_info(FeatureInfo feature_info, float max_samples, size_t num_hosts)
{
    // TODO: qunatizaiton info impl
    // (max individual value * num datapoints) / scale + offset should be
    //         // between 0 and (2^bits_precision - 1) (including both sides)



    return {
        .offset = 0,
        .scale = 0,
        .feature_info = feature_info,
        .num_hosts = num_hosts
    };
}

uint64_t AffineQuantizationPolicy::quantize(float value, const QuantizationInfo &quant_info)
{
    float scaled = std::round(value / quant_info.scale + quant_info.offset);

    float max_value = static_cast<float>((static_cast<uint64_t>(1) << quant_info.feature_info.bits_precision) - 1);

    if (scaled < 0)
        scaled = 0;

    if (scaled > max_value)
        scaled = max_value;

    return static_cast<uint64_t>(scaled);
}

float AffineQuantizationPolicy::dequantize(uint64_t value, const QuantizationInfo &quant_info)
{
    return quant_info.scale * (static_cast<float>(value) - quant_info.num_hosts * quant_info.offset);
}
