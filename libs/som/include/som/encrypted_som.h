#include "paillier/paillier.h"

#include <vector>
#include <span>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <optional>
#include <memory>
#include <algorithm>

constexpr size_t PAILLIER_KEY_BITS = 4096;
using Paillier = PaillierAPI<PAILLIER_KEY_BITS>;

// SHARED

template<typename T>
class GridView {
private:
    size_t x_dim_, y_dim_, vec_dim_;
    std::span<T> data_;

    inline size_t get_idx_(size_t x, size_t y) const {
        return x * y_dim_ * vec_dim_ + y * vec_dim_;
    }

public:
    GridView(size_t x_d, size_t y_d, size_t vec_d, std::span<T> data) 
        : x_dim_(x_d), y_dim_(y_d), vec_dim_(vec_d), data_(data) {};

    inline size_t get_x_dim() const { return x_dim_; }
    inline size_t get_y_dim() const { return y_dim_; }
    inline size_t get_vec_dim() const { return vec_dim_; }

    inline std::span<T> get_vec(size_t x, size_t y) const {
        return data_.subspan(get_idx_(x,y ), vec_dim_);
    }
};

struct ModelUpdate {
    std::vector<float> sums;
    std::vector<float> counts;

    ModelUpdate(size_t total_features);
};

class ModelTrainer {
public:
    static void update_model(GridView<float> model, const ModelUpdate& update);

    template<typename DataProvider>
    static void train_update(GridView<const float> model, DataProvider& training_data_provider, float nbhd_radius, ModelUpdate& out); // TODO: what else args this needs
};


struct QuantizationInfo {
    float offset; 
    float scale; // should this be calculated from bits_precision? probably yes.
    size_t bits_precision;
};


struct InOrderUpdatePackingStrategy {
    static size_t calculate_num_blocks(std::span<const QuantizationInfo> feature_quantization_infos, size_t padding_bits);

    static void unpack_and_dequantize(std::span<const uint8_t> packed_update, std::span<const QuantizationInfo> feature_quantization_infos, size_t padding_bits, ModelUpdate& unpacked_out);

    static void quantize_and_pack(const ModelUpdate& update, std::span<const QuantizationInfo> feature_quantization_infos, size_t padding_bits, std::span<uint8_t> packed_out); // TODO: implement
};

struct DefaultModelSerializationStrategy {
    static std::span<const uint8_t> serialize(std::span<const float> flat_model); // use reinterpret cast or soemthign for this instead of allocating new stuff

    static void deserialize(std::span<const uint8_t> serialzied_model, GridView<float> out);
};


// COORDINATOR EXECUTABLE
//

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
public: //FIXME: this API will need to change, right now all this is synchronous and sending one block per function call, but multiple blocks need to be packaged in one network packet
// this should use streaming too 

    void begin_epoch(std::span<const uint8_t> serialized_model, float nbhd_radius);   
    void fetch_and_accumulate_updates(EncryptedUpdateAccumulator& accumulator, const Paillier::HomomorphicEvaluator& evaluator); // maybe just fetch here and accumualte in main loop?

    void request_decryption(std::span<const uint8_t> ciphertext);
    void fetch_decrypted(std::span<uint8_t> out);
};

// this class to be instantiated after parsing config from CLI
template<typename UpdatePackingStrategy, typename ModelSerializationStrategy, typename ModelTrainingStrategy>
class CoordinatorManager {
private:
    std::vector<DataHost> data_hosts_;
    Paillier::HomomorphicEvaluator evaluator_;

public:
    CoordinatorManager(
        std::vector<DataHost>&& data_hosts,
        const Paillier::PublicKey& pub_key
    ) : data_hosts_(std::move(data_hosts)), evaluator_(pub_key) {}

    void train(
        size_t x_dim, size_t y_dim, size_t vec_dim,
        size_t num_aggregations,
        const std::vector<float>& nbhd_radii,
        const std::vector<QuantizationInfo>& feature_quantization_infos
    ) {
        std::vector<float> model_data(x_dim * y_dim * vec_dim, 0);
        GridView<float> model_view(x_dim, y_dim, vec_dim, model_data);

        size_t padding_bits = std::ceil(std::log2(num_aggregations));
        size_t num_blocks = UpdatePackingStrategy::calculate_num_blocks(feature_quantization_infos, padding_bits);

        std::vector<uint8_t> decrypted_blocks(num_blocks * Paillier::plain_bytes, 0);
        ModelUpdate update_buffer(model_data.size());

        // training epochs
        for (auto&& nbhd_radius : nbhd_radii) {
            EncryptedUpdateAccumulator accumulator(num_blocks);

            auto serialized_model = ModelSerializationStrategy::serialize(model_data);

            // signal to begin training
            for (auto&& data_host : data_hosts_)
                data_host.begin_epoch(serialized_model, nbhd_radius);

            // receiveing trainign updates
            for (auto&& data_host : data_hosts_) {
                data_host.fetch_and_accumulate_updates(accumulator, evaluator_);
                //accumulator.add_block(block_idx, received_block, evaluator);
            }

            // decryption of updates
            auto& decryption_host = data_hosts_[0];
            decryption_host.request_decryption(accumulator.get_accumulator());       
            
            decryption_host.fetch_decrypted(decrypted_blocks);

            // unpacking and dequantization
            UpdatePackingStrategy::unpack_and_dequantize(decrypted_blocks, feature_quantization_infos, padding_bits, update_buffer);
            
            // model update
            ModelTrainingStrategy::update_model(model_view, update_buffer);
        }

        // TODO: save model here 
    }
};


// DATA HOST EXECUTABLE
//

class BinFileDatasetProvider { 
    // should load data vectors from source in chunks (the actual file reader impl)
    // manage ^ that with internal state
    // 
public:
    std::optional<std::span<const float>> next_vector();

};

// networking manager calls functions on this object when receiving orders from coordinator remote - that whole thing will be DataHostManager
// api of this will also need to change - stream enc blocks instead of storing whole
// need thread safety if this will be used by async network controller
template<typename UpdatePackingStrategy, typename ModelSerializationStrategy, typename ModelTrainingStrategy, typename DataProvider>
class DataHostManager {
private:
    Paillier::Encryptor encryptor_;
    Paillier::Decryptor decryptor_;

    std::unique_ptr<DataProvider> data_provider_;
    size_t padding_bits_;
    size_t x_dim_, y_dim_, vec_dim_;
    std::vector<QuantizationInfo> feature_quantization_infos_;

    std::vector<float> model_weights_;
    std::vector<uint8_t> local_enc_buffer_;
    std::vector<uint8_t> local_plain_buffer_;
    ModelUpdate local_update_buffer_;

public:
    DataHostManager(const Paillier::KeyPair& keypair)
    : encryptor_(keypair.pub_key), decryptor_(keypair) {};

    void initialize_job( // TOOD: some kind of success/fail flag on return + state machine 
        size_t x_dim, size_t y_dim, size_t vec_dim,
        size_t num_aggregations, 
        const std::vector<QuantizationInfo>& feature_quantization_infos,
        std::unique_ptr<DataProvider>&& data_provider
    ) {
        padding_bits_ = std::ceil(std::log2(num_aggregations));
        x_dim_ = x_dim;
        y_dim_ = y_dim;
        vec_dim_ = vec_dim;

        data_provider_ = std::move(data_provider);
        feature_quantization_infos_ = feature_quantization_infos;

        size_t total_features = x_dim * y_dim * vec_dim;
        size_t num_blocks = UpdatePackingStrategy::calculate_num_blocks(feature_quantization_infos, padding_bits_);

        model_weights_.resize(total_features, 0);
        local_enc_buffer_.resize(num_blocks * Paillier::cipher_bytes, 0);
        local_plain_buffer_.resize(num_blocks * Paillier::plain_bytes, 0);
        local_update_buffer_ = ModelUpdate(total_features);
    }

    void start_epoch(std::span<const float> model_weights, float nbhd_radius) {
        // train on local data, quantize and pack updates with PackingStrategy, encrypt packed updates into a local buffer
        // TODO: check that trainign isnt alredy in progress if this will be async
        model_weights_.assign(model_weights.begin(), model_weights.end());

        GridView<const float> model_view(x_dim_, y_dim_, vec_dim_, model_weights_);

        // this actual training, encryption should be ran in another thread?  -- stuff below this line
        ModelTrainingStrategy::train_update(model_view, *data_provider_, nbhd_radius, local_update_buffer_);
        UpdatePackingStrategy::quantize_and_pack(local_update_buffer_, feature_quantization_infos_, padding_bits_, local_plain_buffer_);

        size_t num_blocks = UpdatePackingStrategy::calculate_num_blocks(feature_quantization_infos_, padding_bits_);

        for (size_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            auto block = std::span<uint8_t, Paillier::plain_bytes>(local_plain_buffer_[block_idx * Paillier::plain_bytes]);
            auto enc_block = encryptor_.encrypt(block);
            std::memcpy(&local_enc_buffer_[block_idx * Paillier::cipher_bytes], enc_block.data(), enc_block.size());
        }
    }

    // TODO: need check of state if trianign is done
    std::vector<uint8_t> get_enc_updates() {
        return local_enc_buffer_;
    }

    void start_decryption(std::span<const uint8_t> ciphertext, const Paillier::Decryptor& decryptor) {
        // TODO: implement
    }

    // TODO: need check of state if decryption is done
    std::vector<uint8_t> get_decrypted() {
        return local_plain_buffer_;
    }
};
