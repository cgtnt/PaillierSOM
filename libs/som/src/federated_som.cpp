#include "../include/som/federated_som.h"

#include <cstring>
#include <exception>
#include <thread>
#include <random>
#include <iostream>

constexpr float ZERO_EPSILON_THRESHOLD = 1e-7f;

inline bool is_zero(float num) {
    return std::fabs(num) < ZERO_EPSILON_THRESHOLD;
}


EncryptedUpdateAccumulator::EncryptedUpdateAccumulator(size_t blocks) {
    enc_blocks_.resize(blocks * Paillier::cipher_bytes, 0);
    blocks_initialized_.resize(blocks, false);
}

std::span<uint8_t, Paillier::cipher_bytes> EncryptedUpdateAccumulator::get_block(size_t block_id) {
    return std::span<uint8_t, Paillier::cipher_bytes>(&enc_blocks_[block_id * Paillier::cipher_bytes], Paillier::cipher_bytes);
}

std::span<const uint8_t> EncryptedUpdateAccumulator::get_accumulator() const {
    return std::span<const uint8_t>(enc_blocks_.data(), enc_blocks_.size());
};

void EncryptedUpdateAccumulator::add_block(
    size_t block_id,
    std::span<const uint8_t,
    Paillier::cipher_bytes> block,
    const Paillier::HomomorphicEvaluator& evaluator
) {
    auto current = get_block(block_id);

    if (blocks_initialized_[block_id]) {
        auto result = evaluator.add(current, block);
        std::memcpy(current.data(), result.data(), current.size());
    } else {
        std::memcpy(current.data(), block.data(), current.size());
        blocks_initialized_[block_id] = true;
    }
}

void EncryptedUpdateAccumulator::clear() {
    std::fill(blocks_initialized_.begin(), blocks_initialized_.end(), false);
}


ModelUpdate::ModelUpdate(size_t num_centroids, size_t vec_dim) {
    sums.resize(num_centroids * vec_dim, 0);
    counts.resize(num_centroids, 0);
}


void ModelTrainer::update_model(MatrixView<float> model, const ModelUpdate& update) {
    size_t vec_dim = model.get_vec_dim();
    size_t x_dim = model.get_x_dim();
    size_t y_dim = model.get_y_dim();

    MatrixView<const float> sums_view(x_dim, y_dim, vec_dim, update.sums);
    MatrixView<const float> counts_view(x_dim, y_dim, 1, update.counts);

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

float EuclideanDistance::calculate(std::span<const float> a, std::span<const float> b) noexcept {
    float dist_sqr = 0;

    for (size_t i = 0; i < a.size(); ++i) {
        float coor_diff = a[i] - b[i];
        dist_sqr += coor_diff * coor_diff;
    }   

    return std::sqrt(dist_sqr);
}

BinFileDatasetProvider::BinFileDatasetProvider(size_t vec_dim, std::string_view filepath, size_t buffer_size_b) 
: vec_dim_(vec_dim), filepath_(std::string(filepath)), file_(filepath_, std::ios::binary) {
    if (!file_.is_open()) 
        throw std::runtime_error("Failed to open file \"" + filepath_ + "\"");
    
    size_t vecs_per_chunk = buffer_size_b / (vec_dim_ * sizeof(float));
    buffer_.resize(vecs_per_chunk * vec_dim_);

    load_next_chunk();
}

bool BinFileDatasetProvider::load_next_chunk() {
    if (file_.eof()) 
        return false;

    file_.read(reinterpret_cast<char*>(buffer_.data()), buffer_.size() * sizeof(float));
    
    size_t extracted_bytes = file_.gcount();

    if (extracted_bytes == 0)
        return false;

    if (extracted_bytes % sizeof(float) != 0)
        throw std::runtime_error("File \"" + filepath_ + "\" contains an invalid number of bytes (not divisble by size of \"float\")");

    size_t extracted_floats =  extracted_bytes / sizeof(float);
    
    if (extracted_floats % vec_dim_ != 0)
        throw std::runtime_error("File \"" + filepath_ + "\" contains an invalid number of floats (not divisble by dimension of data vectors)");

    size_t extracted_vectors = extracted_floats / vec_dim_;

    current_vec_idx_ = 0;
    current_vec_count_ = extracted_vectors;

    return true;
}

std::optional<std::span<const float>> BinFileDatasetProvider::next_vec() {
    if (current_vec_idx_ >= current_vec_count_)
        if (!load_next_chunk())
            return std::nullopt;

    size_t offset = current_vec_idx_++ * vec_dim_;   
    return std::span<const float>(&buffer_[offset], vec_dim_);
}

void BinFileDatasetProvider::reset() {
    file_.clear();
    file_.seekg(0, std::ios::beg);

    if (!load_next_chunk())
        throw std::runtime_error("Cannot reset. Failed to load data chunk from \"" + filepath_ + "\"");
}


void bounded_random_model_init(std::span<float> model, std::span<FeatureInfo> feature_infos) {
    std::random_device rd;
    std::mt19937 engine(rd());

    std::vector<std::uniform_real_distribution<float>> feature_distributions;
    auto features_count = feature_infos.size();

    for (auto&& info : feature_infos)
        feature_distributions.emplace_back(info.min_value, info.max_value);

    for (size_t i = 0; i < model.size(); ++i)
        model[i] = feature_distributions[i % features_count](engine);
}


RequestStatus request_util::retry(std::function<RequestStatus()> f, std::chrono::milliseconds delay,size_t max_tries, std::function<bool(RequestStatus)> success_condition) {
    RequestStatus res;

    for (size_t tries = 0; tries < max_tries; ++tries) {
        try {
            res = f();
        
            if (success_condition(res))
                break;
        } catch (const std::runtime_error& e) {
            if (tries == max_tries - 1)
                throw;
        }

        std::this_thread::sleep_for(delay);
    }   

    return res;
}

RequestStatus request_util::translate_http_code(size_t code) {
    switch (code) {
        case 409:
            return RequestStatus::FAILED_IN_PROGRESS;
        case 200:
            return RequestStatus::SUCCESS;
        default:
            throw std::runtime_error(std::format("Request failed with unexpected HTTP code: {}", code));
    }
}

uint64_t AffineQuantizationStrategy::quantize(float value, const QuantizationInfo& quant_info) {
    float scaled = std::round(value / quant_info.scale + quant_info.offset);

    float max_value = static_cast<float>((static_cast<uint64_t>(1) << quant_info.feature_info.bits_precision) - 1);
    
    // FIXME: validate this based on min,max values provided in FeatureInfo at the beginning when parsed !! here the clamping causes issues lateer when dequantizign
    if (scaled < 0)
        scaled = 0;

    if (scaled > max_value)
        scaled = max_value;

    return static_cast<uint64_t>(scaled);
}

float AffineQuantizationStrategy::dequantize(uint64_t value, const QuantizationInfo& quant_info) {
    return quant_info.scale * (static_cast<float>(value) - quant_info.num_hosts * quant_info.offset);
}


size_t InOrderUpdatePackingStrategy::calculate_num_blocks(
    std::span<const QuantizationInfo> feature_quant_infos,
    const QuantizationInfo& count_quant_info,
    size_t padding_bits,
    size_t bits_per_block,
    size_t num_centroids
) {
    size_t blocks_count = 0;
    size_t used_bits_in_block = 0;

    for (size_t c = 0; c < num_centroids; ++c) {
        // packing of each feature
        for (auto&& info : feature_quant_infos) {
            size_t bits = info.feature_info.bits_precision + padding_bits;
            
            if (used_bits_in_block + bits > bits_per_block) {
                ++blocks_count;
                used_bits_in_block = bits;
            } else {
                used_bits_in_block += bits;
            }
        }

        // packing of count
        size_t bits = count_quant_info.feature_info.bits_precision + padding_bits;
        if (used_bits_in_block + bits > bits_per_block) {
            ++blocks_count;
            used_bits_in_block = bits;
        } else {
            used_bits_in_block += bits;
        }
    }

    if (used_bits_in_block > 0)
        ++blocks_count;

    return blocks_count;
}


void PaillierBitPacker::pack_next(uint64_t value, size_t num_bits) {
    // zero the part of value not meant to be packed 
    value &= (num_bits == 64) ? ~static_cast<uint64_t>(0) : ((static_cast<uint64_t>(1) << num_bits) - 1);

    if (current_block_bits_used_ + num_bits > bits_per_block_) {
        // first byte of next paillier block
        current_byte_idx_ = ++current_block_idx_ * Paillier::plain_bytes;
        current_bit_offset_ = 0;
        current_block_bits_used_ = 0;
    }
    
    current_block_bits_used_ += num_bits;

    while (num_bits > 0) {
        size_t space_in_byte = 8 - current_bit_offset_;
        size_t bits_to_write = std::min(space_in_byte, num_bits);

        // read bits_to_write many LSbits from value 
        uint64_t value_to_write = value & ((static_cast<uint64_t>(1) << bits_to_write) - 1);

        // write the bits to lowest unoccupied position in current byte
        out_[current_byte_idx_] |= (value_to_write << current_bit_offset_);

        current_bit_offset_ += bits_to_write; 
        if (current_bit_offset_ == 8) {
            current_bit_offset_ = 0;
            ++current_byte_idx_;
        }
        
        value >>= bits_to_write;
        num_bits -= bits_to_write;
    }
}

uint64_t PaillierBitUnpacker::unpack_next(size_t num_bits) {
    uint64_t value = 0;

    if (current_block_bits_used_ + num_bits > bits_per_block_) {
        // first byte of next paillier block
        current_byte_idx_ = ++current_block_idx_ * Paillier::plain_bytes;
        current_bit_offset_ = 0;
        current_block_bits_used_ = 0;
    }
    
    current_block_bits_used_ += num_bits;

    size_t bits_unpacked = 0;
    size_t bits_remaining = num_bits;

    while (bits_remaining > 0) {
        size_t space_in_byte = 8 - current_bit_offset_;
        size_t bits_to_read = std::min(space_in_byte, bits_remaining);

        // read bits_to_read many LSbits from current byte 
        uint64_t chunk = (in_[current_byte_idx_] >> current_bit_offset_) & ((static_cast<uint64_t>(1) << bits_to_read) - 1);

        // write the bits at lowest unoccupied position inside output value
        value |= (chunk << bits_unpacked);

        current_bit_offset_ += bits_to_read; 
        if (current_bit_offset_ == 8) {
            current_bit_offset_ = 0;
            ++current_byte_idx_;
        }

        bits_unpacked += bits_to_read;       
        bits_remaining -= bits_to_read;
    }

    return value;
}


// MOCKING
//
RequestStatus DataHostLocalEmulator::initialize_job(
    size_t x_dim, size_t y_dim, size_t vec_dim,
    size_t num_aggregations, 
    const std::vector<QuantizationInfo>& feature_quant_infos,
    const QuantizationInfo& counts_quant_info
) {
    host_manager_->initialize_job(
        x_dim, y_dim, vec_dim,
        num_aggregations,
        feature_quant_infos,
        counts_quant_info, 
        std::make_unique<BinFileDatasetProvider>(vec_dim, data_filepath_)
    );

    return RequestStatus::SUCCESS;
}

RequestStatus DataHostLocalEmulator::start_epoch(std::span<const float> model, float nbhd_radius) {
   // in a real datahost impl here the mdoel would be serialized and sent over network
    // the receiving network handler would then deserialie it into std::span<const float> and pass to DataHostManager 
    host_manager_->start_epoch<EuclideanSquaredDistance>(model, nbhd_radius);   
    return RequestStatus::SUCCESS;
}

RequestStatus DataHostLocalEmulator::fetch_and_accumulate_updates(EncryptedUpdateAccumulator& accumulator, const Paillier::HomomorphicEvaluator& evaluator) {
    auto updates = *(host_manager_->get_enc_updates());

    for (size_t block_idx = 0; block_idx < accumulator.size(); ++block_idx) {
        std::span<uint8_t, Paillier::cipher_bytes> block(
            &updates[block_idx * Paillier::cipher_bytes],
            Paillier::cipher_bytes
        );
        accumulator.add_block(block_idx, block, evaluator);
    }

    return RequestStatus::SUCCESS;
}

RequestStatus DataHostLocalEmulator::start_decryption(std::span<const uint8_t> ciphertext) {
    host_manager_->start_decryption(ciphertext);
    return RequestStatus::SUCCESS;
}

RequestStatus DataHostLocalEmulator::fetch_decrypted(std::span<uint8_t> out) {
    auto plain = *(host_manager_->get_decrypted());
    std::memcpy(out.data(), plain.data(), plain.size());
    return RequestStatus::SUCCESS;
}
