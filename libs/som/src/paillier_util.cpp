#include "../include/som/paillier_util.h"

EncryptedUpdateAccumulator::EncryptedUpdateAccumulator(size_t blocks)
{
    enc_blocks_.resize(blocks * Paillier::cipher_bytes, 0);
    blocks_initialized_.resize(blocks, false);
}

std::span<uint8_t, Paillier::cipher_bytes> EncryptedUpdateAccumulator::get_block(size_t block_id)
{
    return std::span<uint8_t, Paillier::cipher_bytes>(&enc_blocks_[block_id * Paillier::cipher_bytes],
                                                      Paillier::cipher_bytes);
}

std::span<const uint8_t> EncryptedUpdateAccumulator::get_accumulator() const
{
    return std::span<const uint8_t>(enc_blocks_.data(), enc_blocks_.size());
};

void EncryptedUpdateAccumulator::add_block(size_t block_id, std::span<const uint8_t, Paillier::cipher_bytes> block,
                                           const Paillier::HomomorphicEvaluator &evaluator)
{
    auto current = get_block(block_id);

    if (blocks_initialized_[block_id])
    {
        auto result = evaluator.add(current, block);
        std::memcpy(current.data(), result.data(), current.size());
    }
    else
    {
        std::memcpy(current.data(), block.data(), current.size());
        blocks_initialized_[block_id] = true;
    }
}

void EncryptedUpdateAccumulator::clear()
{
    std::fill(blocks_initialized_.begin(), blocks_initialized_.end(), false);
}

size_t InOrderUpdatePackingStrategy::calculate_num_blocks(std::span<const QuantizationInfo> feature_quant_infos,
                                                          const QuantizationInfo &count_quant_info, size_t padding_bits,
                                                          size_t bits_per_block, size_t num_centroids)
{
    size_t blocks_count = 0;
    size_t used_bits_in_block = 0;

    for (size_t c = 0; c < num_centroids; ++c)
    {
        // packing of each feature
        for (auto &&info : feature_quant_infos)
        {
            size_t bits = info.feature_info.bits_precision + padding_bits;

            if (used_bits_in_block + bits > bits_per_block)
            {
                ++blocks_count;
                used_bits_in_block = bits;
            }
            else
            {
                used_bits_in_block += bits;
            }
        }

        // packing of count
        size_t bits = count_quant_info.feature_info.bits_precision + padding_bits;
        if (used_bits_in_block + bits > bits_per_block)
        {
            ++blocks_count;
            used_bits_in_block = bits;
        }
        else
        {
            used_bits_in_block += bits;
        }
    }

    if (used_bits_in_block > 0)
        ++blocks_count;

    return blocks_count;
}

void PaillierBitPacker::pack_next(uint64_t value, size_t num_bits)
{
    // zero the part of value not meant to be packed
    value &= (num_bits == 64) ? ~static_cast<uint64_t>(0) : ((static_cast<uint64_t>(1) << num_bits) - 1);

    if (current_block_bits_used_ + num_bits > bits_per_block_)
    {
        // first byte of next paillier block
        current_byte_idx_ = ++current_block_idx_ * Paillier::plain_bytes;
        current_bit_offset_ = 0;
        current_block_bits_used_ = 0;
    }

    current_block_bits_used_ += num_bits;

    while (num_bits > 0)
    {
        size_t space_in_byte = 8 - current_bit_offset_;
        size_t bits_to_write = std::min(space_in_byte, num_bits);

        // read bits_to_write many LSbits from value
        uint64_t value_to_write = value & ((static_cast<uint64_t>(1) << bits_to_write) - 1);

        // write the bits to lowest unoccupied position in current byte
        out_[current_byte_idx_] |= (value_to_write << current_bit_offset_);

        current_bit_offset_ += bits_to_write;
        if (current_bit_offset_ == 8)
        {
            current_bit_offset_ = 0;
            ++current_byte_idx_;
        }

        value >>= bits_to_write;
        num_bits -= bits_to_write;
    }
}

uint64_t PaillierBitUnpacker::unpack_next(size_t num_bits)
{
    uint64_t value = 0;

    if (current_block_bits_used_ + num_bits > bits_per_block_)
    {
        // first byte of next paillier block
        current_byte_idx_ = ++current_block_idx_ * Paillier::plain_bytes;
        current_bit_offset_ = 0;
        current_block_bits_used_ = 0;
    }

    current_block_bits_used_ += num_bits;

    size_t bits_unpacked = 0;
    size_t bits_remaining = num_bits;

    while (bits_remaining > 0)
    {
        size_t space_in_byte = 8 - current_bit_offset_;
        size_t bits_to_read = std::min(space_in_byte, bits_remaining);

        // read bits_to_read many LSbits from current byte
        uint64_t chunk =
            (in_[current_byte_idx_] >> current_bit_offset_) & ((static_cast<uint64_t>(1) << bits_to_read) - 1);

        // write the bits at lowest unoccupied position inside output value
        value |= (chunk << bits_unpacked);

        current_bit_offset_ += bits_to_read;
        if (current_bit_offset_ == 8)
        {
            current_bit_offset_ = 0;
            ++current_byte_idx_;
        }

        bits_unpacked += bits_to_read;
        bits_remaining -= bits_to_read;
    }

    return value;
}
