#ifndef PAILLIER_UTIL_H_
#define PAILLIER_UTIL_H_

#include <cstdint>
#include <span>

#include "paillier/paillier.h"
#include "quantization.h"
#include "som_math.h"

constexpr size_t PAILLIER_KEY_BITS = 4096;
using Paillier = PaillierAPI<PAILLIER_KEY_BITS>;
constexpr size_t PAILLIER_PACKING_BITS_PER_BLOCK = (Paillier::plain_bytes - 1) * 8;

class PaillierBitPacker
{
  private:
    std::span<uint8_t> out_;

    size_t current_block_idx_ = 0;
    size_t current_byte_idx_ = 0;
    size_t current_bit_offset_ = 0;
    size_t current_block_bits_used_ = 0;

    const size_t bits_per_block_;

  public:
    PaillierBitPacker(std::span<uint8_t> out, size_t bits_per_block) : out_(out), bits_per_block_(bits_per_block){};

    void pack_next(uint64_t value, size_t num_bits);
};

class PaillierBitUnpacker
{
  private:
    std::span<const uint8_t> in_;

    size_t current_block_idx_ = 0;
    size_t current_byte_idx_ = 0;
    size_t current_bit_offset_ = 0;
    size_t current_block_bits_used_ = 0;

    const size_t bits_per_block_;

  public:
    PaillierBitUnpacker(std::span<const uint8_t> in, size_t bits_per_block)
        : in_(in), bits_per_block_(bits_per_block){};

    uint64_t unpack_next(size_t num_bits);
};

struct InOrderUpdatePackingStrategy
{
    static size_t calculate_num_blocks(std::span<const QuantizationInfo> feature_quant_infos,
                                       const QuantizationInfo &counts_quant_info, size_t padding_bits,
                                       size_t bits_per_block, size_t num_centroids = 1);

    template <typename QuantizationStrategy>
    static void quantize_and_pack(const ModelUpdate &update, std::span<const QuantizationInfo> feature_quant_infos,
                                  const QuantizationInfo &counts_quant_info, size_t padding_bits,
                                  std::span<uint8_t> packed_out)
    {
        std::ranges::fill(packed_out, 0);

        PaillierBitPacker packer(packed_out, PAILLIER_PACKING_BITS_PER_BLOCK);

        size_t centroids_count = update.counts.size();
        size_t vec_dim = feature_quant_infos.size();

        for (size_t centroid_idx = 0; centroid_idx < centroids_count; ++centroid_idx)
        {
            // pack all feature then pack count
            for (size_t feature_idx = 0; feature_idx < vec_dim; ++feature_idx)
            {
                const QuantizationInfo &feature_quant_info = feature_quant_infos[feature_idx];

                uint64_t quantized_value = QuantizationStrategy::quantize(
                    update.sums[centroid_idx * vec_dim + feature_idx], feature_quant_info);
                packer.pack_next(quantized_value, feature_quant_info.feature_info.bits_precision + padding_bits);
            }

            uint64_t quantized_count = QuantizationStrategy::quantize(update.counts[centroid_idx], counts_quant_info);
            packer.pack_next(quantized_count, counts_quant_info.feature_info.bits_precision + padding_bits);
        }
    }

    template <typename QuantizationStrategy>
    static void unpack_and_dequantize(std::span<const uint8_t> packed_update,
                                      std::span<const QuantizationInfo> feature_quant_infos,
                                      const QuantizationInfo &counts_quant_info, size_t padding_bits,
                                      ModelUpdate &update_out)
    {
        PaillierBitUnpacker unpacker(packed_update, PAILLIER_PACKING_BITS_PER_BLOCK);

        size_t centroids_count = update_out.counts.size();
        size_t vec_dim = feature_quant_infos.size();

        for (size_t centroid_idx = 0; centroid_idx < centroids_count; ++centroid_idx)
        {
            // unpack all feature then unpack count
            for (size_t feature_idx = 0; feature_idx < vec_dim; ++feature_idx)
            {
                const QuantizationInfo &feature_quant_info = feature_quant_infos[feature_idx];

                uint64_t unpacked_value =
                    unpacker.unpack_next(feature_quant_info.feature_info.bits_precision + padding_bits);
                float dequantized_value = QuantizationStrategy::dequantize(unpacked_value, feature_quant_info);
                update_out.sums[centroid_idx * vec_dim + feature_idx] = dequantized_value;
            }

            uint64_t unpacked_count =
                unpacker.unpack_next(counts_quant_info.feature_info.bits_precision + padding_bits);
            float dequantized_count = QuantizationStrategy::dequantize(unpacked_count, counts_quant_info);
            update_out.counts[centroid_idx] = dequantized_count;
        }
    }
};

class EncryptedUpdateAccumulator
{
  private:
    std::vector<uint8_t> enc_blocks_;
    std::vector<bool> blocks_initialized_;

    std::span<uint8_t, Paillier::cipher_bytes> get_block(size_t block_id);

  public:
    EncryptedUpdateAccumulator(size_t blocks);

    std::span<const uint8_t> get_accumulator() const;

    inline size_t size()
    {
        return blocks_initialized_.size();
    }

    void add_block(size_t block_id, std::span<const uint8_t, Paillier::cipher_bytes> block,
                   const Paillier::HomomorphicEvaluator &evaluator);

    void clear();
};

#endif
