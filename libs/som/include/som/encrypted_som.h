#include "paillier/paillier.h"

#include <vector>
#include <span>
#include <memory>
#include <cmath>
#include <cstring>
#include <array>
#include <cstdint>

constexpr size_t PAILLIER_KEY_BITS = 4096;
using Paillier = PaillierAPI<PAILLIER_KEY_BITS>;

class Model {
private:
    size_t x_dim_, y_dim_, vec_dim_;
    std::vector<float> centroids_flat;

    inline size_t get_idx_(size_t x, size_t y) const {
        return x * y_dim_ * vec_dim_ + y * vec_dim_;
    }

public:
    Model(size_t x_d, size_t y_d, size_t vec_d);

    inline size_t get_x_dim() const { return x_dim_; }
    inline size_t get_y_dim() const { return y_dim_; }
    inline size_t get_vec_dim() const { return vec_dim_; }

    inline std::span<const float> get_centroid_vec(size_t x, size_t y) const {
        return std::span<const float>(&centroids_flat[get_idx_(x, y)], vec_dim_);
    }

    inline std::span<float> get_centroid_vec(size_t x, size_t y) {
        return std::span<float>(&centroids_flat[get_idx_(x, y)], vec_dim_);
    }

    inline std::span<const float> get_flat_centroids() const {
        return std::span<const float>(centroids_flat.data(), centroids_flat.size());
    }
};

struct QuantizationInfo {
    float offset; 
    float scale; // should this be calculated from bits_precision? probably yes.
    size_t bits_precision;
};

struct ModelUpdate {
    std::vector<float> sums;
    std::vector<float> counts;

    ModelUpdate(size_t total_features);
};

class EncryptedUpdateAccumulator { // TODO: make thread safe if the main coordinator loop will be async
private:
    std::vector<uint8_t> enc_blocks_; 

    std::span<uint8_t, Paillier::cipher_bytes> get_block(size_t block_id);

public:
    EncryptedUpdateAccumulator(size_t blocks);

    std::span<const uint8_t> get_accumulator() const;

    // these blocks should be alligned and treated in such a way to match paillier encrryption blocks that will be received 
    // actual interpretation of blocks (extracting features, access to specific bytes) to be done by packer/unpacker according to the QuantizationInfo array
    void add_block(size_t block_id, std::span<const uint8_t, Paillier::cipher_bytes> block, const Paillier::HomomorphicEvaluator& evaluator);
};

class DataHost {
private:
    std::array<uint8_t, Paillier::cipher_bytes> enc_block_buffer_;   
    std::array<uint8_t, Paillier::plain_bytes> plain_block_buffer_;   

public: //FIXME: this API will need to change, right now all this is synchronous and sending one block per function call, but multiple blocks need to be packaged in one network packet
    void begin_epoch(std::span<const uint8_t> serialized_model, float nbhd_radius);   
    std::span<const uint8_t, Paillier::cipher_bytes> read_enc_buffer(); // blcoks until next block is received (buffer is full)

    void request_decryption(std::span<const uint8_t> ciphertext);
    std::span<const uint8_t, Paillier::plain_bytes> read_plain_buffer(); // blcoks until next block is received (buffer is full)
};

struct InOrderUpdatePackingStrategy {
    static size_t calculate_num_blocks(std::span<QuantizationInfo> feature_quantization_infos, size_t padding_bits);

    static void unpack_and_dequantize(std::span<uint8_t> update, std::span<QuantizationInfo> feature_quantization_infos, size_t padding_bits, ModelUpdate& out);

    static void quantize_and_pack(); // TODO: implement
};

struct DefaultModelSerializationStrategy {
    static std::span<const uint8_t> serialize(std::span<float> flat_model); // use reinterpret cast or soemthign for this instead of allocating new stuff
};

// have some PackingStrategy injected, that should calculate how many paillier blocks are needed (and allocate QUANTIZEDMODELACCUMUlator accroding to that, and also have the packing functionality?)
class ModelHandler {
private:
    Model& global_model_;

public:
    explicit ModelHandler(Model& model);

    void update_model(const ModelUpdate& update, float nbhd_radius);

};

template<typename UpdatePackingStrategy, typename ModelSerializationStrategy>
class CoordinatorManager {
public:
    void begin() { //TODO: args
        size_t x_dim = 10;
        size_t y_dim = 10;
        size_t vec_dim = 5;

        size_t num_aggregations = 200;

        std::vector<float> nbhd_radii = {10, 5, 2, 0.5};

        Paillier::PublicKey key; // TODO initialize parse from somewhere
        auto evaluator = Paillier::HomomorphicEvaluator(key);

        std::vector<DataHost> data_hosts;

        // above this line should be injected / taken as args
        std::vector<QuantizationInfo> feature_quantization_infos; // this one should be calculated from parsed configuration (minval, maxval and bit precision) for each feature - that ocnfig should be inejcted
        size_t padding_bits = std::ceil(std::log2(num_aggregations));
        size_t num_blocks = UpdatePackingStrategy::calculate_num_blocks(feature_quantization_infos, padding_bits);

        Model model(x_dim, y_dim, vec_dim);
        ModelHandler model_handler(model);
        ModelUpdate update_buffer(model.get_flat_centroids().size());

        // training epochs
        for (auto&& nbhd_radius : nbhd_radii) {
            EncryptedUpdateAccumulator accumulator(
                num_blocks
            );

            auto serialized_model = ModelSerializationStrategy::serialize(model.get_flat_centroids());

            // signal to begin training
            for (auto&& data_host : data_hosts)
                data_host.begin_epoch(serialized_model, nbhd_radius);

            // receiveing trainign updates
            for (size_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
                for (auto&& data_host : data_hosts) {
                    auto received_block = data_host.read_enc_buffer();
                    accumulator.add_block(block_idx, received_block, evaluator);
                }
            }

            // decryption of updates
            auto& decryption_host = data_hosts[0];
            decryption_host.request_decryption(accumulator.get_accumulator());       
            
            std::vector<uint8_t> decrypted_updates;
            decrypted_updates.resize(num_blocks * Paillier::plain_bytes, 0);
            
            for (size_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
                auto received_block = decryption_host.read_plain_buffer();
                std::memcpy(&decrypted_updates[block_idx * Paillier::plain_bytes], received_block.data(), Paillier::plain_bytes);
            }

            // unpacking and dequantization
            UpdatePackingStrategy::unpack_and_dequantize(decrypted_updates, feature_quantization_infos, padding_bits, update_buffer);
            
            // model update
            model_handler.update_model(update_buffer, nbhd_radius);
        }
    }
};
