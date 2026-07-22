#include "../include/som/encrypted_som.h"

#include <cstring>
#include <limits>

constexpr float ZERO_EPSILON_THRESHOLD = 1e-7f;

inline bool is_zero(float num) {
    return std::fabs(num) < ZERO_EPSILON_THRESHOLD;
}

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


void ModelTrainer::update_model(GridView<float> model, const ModelUpdate& update) {
    size_t vec_dim = model.get_vec_dim();
    size_t x_dim = model.get_x_dim();
    size_t y_dim = model.get_y_dim();

    GridView<const float> sums_view(x_dim, y_dim, vec_dim, update.sums);
    GridView<const float> counts_view(x_dim, y_dim, 1, update.counts);

    for (size_t x = 0; x < x_dim; ++x) {
        for (size_t y = 0; y < y_dim; ++y) {
            auto model_vec = model.get_vec(x, y);
            auto sums_vec = sums_view.get_vec(x, y);
            auto count = counts_view.get_vec(x, y)[0];

            if (is_zero(count))
                continue;

            // TODO: can this be vectorized instead of using for loop?
            for (size_t v_idx = 0; v_idx < vec_dim; ++v_idx) 
                model_vec[v_idx] = sums_vec[v_idx] / count;
        }
    }
}

float EuclideanSquaredDistance::calculate(std::span<const float> a, std::span<const float> b) noexcept {
    float dist = 0;

    for (size_t i = 0; i < a.size(); ++i) {
        float coor_diff = a[i] - b[i];
        dist += coor_diff * coor_diff;
    }   

    return dist;
}

