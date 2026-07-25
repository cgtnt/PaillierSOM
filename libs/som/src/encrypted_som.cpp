#include "../include/som/encrypted_som.h"

#include <cstring>
#include <exception>
#include <random>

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

void EncryptedUpdateAccumulator::add_block(
    size_t block_id,
    std::span<const uint8_t,
    Paillier::cipher_bytes> block,
    const Paillier::HomomorphicEvaluator& evaluator
) {
    auto current = get_block(block_id);
    auto result = evaluator.add(current, block);
    std::memcpy(current.data(), result.data(), current.size());
}

ModelUpdate::ModelUpdate(size_t total_features) {
    sums.resize(total_features, 0);
    counts.resize(total_features, 0);
}

void EncryptedUpdateAccumulator::clear() {
    std::ranges::fill(enc_blocks_, 0);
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

    if (extracted_bytes % sizeof(float) != 0)
        throw std::runtime_error("File \"" + filepath_ + "\" contains an invalid number of bytes (not divisble by size of \"float\")");

    size_t extracted_floats =  extracted_bytes / sizeof(float);
    
    if (extracted_bytes % vec_dim_ != 0)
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
    load_next_chunk();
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


size_t InOrderUpdatePackingStrategy::calculate_num_blocks(
    std::span<const QuantizationInfo> feature_quant_infos,
    const QuantizationInfo& count_quant_info,
    size_t padding_bits,
    size_t num_centroids
) {
    constexpr size_t bits_per_block = Paillier::plain_bytes * 8;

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

void InOrderUpdatePackingStrategy::unpack_and_dequantize(
    std::span<const uint8_t> packed_update,
    std::span<const QuantizationInfo> feature_quant_infos,
    const QuantizationInfo& counts_quant_info,
    size_t padding_bits,
    ModelUpdate& unpacked_out
) {

}

class PaillierBitPacker {
private:
    std::span<uint8_t> out_;
    size_t used_bits_in_block_ = 0; 
    
    size_t current_block_idx_ = 0;
    size_t current_byte_idx_ = 0;
    size_t current_bit_offset_ = 0;
    size_t current_block_bits_used_ = 0;

    const size_t bits_per_block_ = Paillier::plain_bytes * 8;
    
public:
    PaillierBitPacker(std::span<uint8_t> out) : out_(out) {};

    void pack_next(uint64_t value, size_t num_bits) {
        value &= (num_bits == 64) ? ~static_cast<uint64_t>(0) : ((static_cast<uint64_t>(1) << num_bits) - 1);

        if (used_bits_in_block_ + num_bits > bits_per_block_) {
            // first byte of next paillier block
            current_byte_idx_ = ++current_block_idx_ * Paillier::plain_bytes;
            current_bit_offset_ = 0;
            current_block_bits_used_ = 0;
        }
        
        used_bits_in_block_ += num_bits;

        while (num_bits > 0) {
            size_t space_in_byte = 8 - current_bit_offset_;
            size_t bits_to_write = std::min(space_in_byte, num_bits);
    
            size_t shift_read = num_bits - bits_to_write;
            uint64_t value_to_write = (value >> shift_read) & ((static_cast<uint64_t>(1) << bits_to_write) - 1);

            size_t shift_write = 8 - current_bit_offset_ - bits_to_write;
            out_[current_byte_idx_] |= (value_to_write << shift_write);

            current_bit_offset_ += bits_to_write; 
            if (current_bit_offset_ == 8) {
                current_bit_offset_ = 0;
                ++current_byte_idx_;
            }

            num_bits -= bits_to_write;
        }
    };
};

class PaillierBitUnpacker {
private:
    std::span<uint8_t> in_;
    size_t used_bits_in_block_ = 0; 
    
    size_t current_block_idx_ = 0;
    size_t current_byte_idx_ = 0;
    size_t current_bit_offset_ = 0;
    size_t current_block_bits_used_ = 0;

    const size_t bits_per_block_ = Paillier::plain_bytes * 8;
    
public:
    PaillierBitUnpacker(std::span<uint8_t> in) : in_(in) {};

    uint64_t unpack_next(size_t num_bits) {
        uint64_t value = 0;

        if (used_bits_in_block_ + num_bits > bits_per_block_) {
            // first byte of next paillier block
            current_byte_idx_ = ++current_block_idx_ * Paillier::plain_bytes;
            current_bit_offset_ = 0;
            current_block_bits_used_ = 0;
        }
        
        used_bits_in_block_ += num_bits;

        while (num_bits > 0) {
            size_t space_in_byte = 8 - current_bit_offset_;
            size_t bits_to_read = std::min(space_in_byte, num_bits);
    
            size_t shift_read = 8 - current_bit_offset_ - bits_to_read;
            uint64_t chunk = (in_[current_byte_idx_] >> shift_read) & ((static_cast<uint64_t>(1) << bits_to_read) - 1);

            size_t shift_write = num_bits - bits_to_read;
            value |= (chunk << shift_write);

            current_bit_offset_ += bits_to_read; 
            if (current_bit_offset_ == 8) {
                current_bit_offset_ = 0;
                ++current_byte_idx_;
            }

            num_bits -= bits_to_read;
        }

        return value;
    };
};

void InOrderUpdatePackingStrategy::quantize_and_pack(
    const ModelUpdate& update,
    std::span<const QuantizationInfo> feature_quant_infos,
    const QuantizationInfo& counts_quant_info,
    size_t padding_bits,
    std::span<uint8_t> packed_out
) {
    std::ranges::fill(packed_out, 0);

    size_t centroids_count = update.counts.size();
    size_t vec_dim = feature_quant_infos.size();


    for (size_t centroid_idx = 0; centroid_idx < centroids_count; ++centroid_idx) {
        // pack all feature then pack count   
        for (size_t feature_idx = 0; feature_idx < vec_dim; ++feature_idx) {

        }


    }
}



void DataHostLocalEmulator::initialize_job(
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
}

void DataHostLocalEmulator::start_epoch(std::span<const float> model, float nbhd_radius) {
   // in a real datahost impl here the mdoel would be serialized and sent over network
    // the receiving network handler would then deserialie it into std::span<const float> and pass to DataHostManager 
    host_manager_->start_epoch(model, nbhd_radius);   
}

void DataHostLocalEmulator::fetch_and_accumulate_updates(EncryptedUpdateAccumulator& accumulator, const Paillier::HomomorphicEvaluator& evaluator) {
    auto updates = host_manager_->get_enc_updates();

    for (size_t block_idx = 0; block_idx < updates.size(); ++block_idx) {
        std::span<uint8_t, Paillier::cipher_bytes> block(
            &updates[block_idx * Paillier::cipher_bytes],
            Paillier::cipher_bytes
        );
        accumulator.add_block(block_idx, block, evaluator);
    }
}

void DataHostLocalEmulator::start_decryption(std::span<const uint8_t> ciphertext) {
    host_manager_->start_decryption(ciphertext);
}

void DataHostLocalEmulator::fetch_decrypted(std::span<uint8_t> out) {
    auto plain = host_manager_->get_decrypted();
    std::memcpy(out.data(), plain.data(), plain.size());
}
