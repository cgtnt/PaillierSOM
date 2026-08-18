#include "../include/som/quantization.h"

#include <cmath>

uint64_t AffineQuantizationStrategy::quantize(float value, const QuantizationInfo& quant_info) {
    float scaled = std::round(value / quant_info.scale + quant_info.offset);

    float max_value = static_cast<float>((static_cast<uint64_t>(1) << quant_info.feature_info.bits_precision) - 1);
    
    if (scaled < 0)
        scaled = 0;

    if (scaled > max_value)
        scaled = max_value;

    return static_cast<uint64_t>(scaled);
}

float AffineQuantizationStrategy::dequantize(uint64_t value, const QuantizationInfo& quant_info) {
    return quant_info.scale * (static_cast<float>(value) - quant_info.num_hosts * quant_info.offset);
}
