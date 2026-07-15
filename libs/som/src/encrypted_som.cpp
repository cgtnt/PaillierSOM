#include "../include/som/encrypted_som.h"

#include <cstring>

Model::Model(size_t x_d, size_t y_d, size_t vec_d) : x_dim_(x_d), y_dim_(y_d), vec_dim_(vec_d) {
    centroids_flat.resize(x_dim_ * y_dim_ * vec_dim_, 0);
};

ModelHandler::ModelHandler(Model& model)
    : global_model_(model) {};

EncryptedUpdateAccumulator::EncryptedUpdateAccumulator(size_t blocks) {
    enc_blocks_.resize(blocks, 0);
}


std::span<uint8_t, Paillier::cipher_bytes> EncryptedUpdateAccumulator::get_block(size_t block_id) {
    return std::span<uint8_t, Paillier::cipher_bytes>(&enc_blocks_[block_id * Paillier::cipher_bytes], Paillier::cipher_bytes);
}

std::span<const uint8_t> EncryptedUpdateAccumulator::get_accumulator() const {
    return std::span<const uint8_t>(enc_blocks_.data(), enc_blocks_.size());
};

void EncryptedUpdateAccumulator::add_block(size_t block_id, std::span<const uint8_t, Paillier::cipher_bytes> block, const Paillier::HomomorphicEvaluator& evaluator) {
    auto current = get_block(block_id);
    auto result = evaluator.add(current, block);
    std::memcpy(current.data(), result.data(), current.size());
}

ModelUpdate::ModelUpdate(size_t total_features) {
    sums.resize(total_features, 0);
    counts.resize(total_features, 0);
}
