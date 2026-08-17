#ifndef FEDERATED_SOM_H_ 
#define FEDERATED_SOM_H_

#include "paillier/paillier.h"

#include <chrono>
#include <vector>
#include <span>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <optional>
#include <memory>
#include <algorithm>
#include <fstream>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <iostream>
#include <variant>

constexpr size_t PAILLIER_KEY_BITS = 4096;
using Paillier = PaillierAPI<PAILLIER_KEY_BITS>;

// SHARED

template<typename T>
class MatrixView {
private:
    size_t x_dim_, y_dim_, vec_dim_;
    std::span<T> data_;

    inline size_t get_idx_(size_t x, size_t y) const {
        return (x * y_dim_ + y) * vec_dim_;
    }

public:
    MatrixView(size_t x_d, size_t y_d, size_t vec_d, std::span<T> data) 
        : x_dim_(x_d), y_dim_(y_d), vec_dim_(vec_d), data_(data) {};

    template<typename U>
    MatrixView(const MatrixView<U>& other)
        : x_dim_(other.get_x_dim()), y_dim_(other.get_y_dim()), vec_dim_(other.get_vec_dim()), data_(other.data()) {};

    inline size_t get_x_dim() const { return x_dim_; }
    inline size_t get_y_dim() const { return y_dim_; }
    inline size_t get_vec_dim() const { return vec_dim_; }

    inline size_t size() const { return x_dim_ * y_dim_; }
    inline std::span<T> data() const { return data_; }

    inline std::span<T> get_vec(size_t x, size_t y) const {
        return data_.subspan(get_idx_(x, y), vec_dim_);
    }
};


struct EuclideanSquaredDistance {
    static float calculate(std::span<const float> a, std::span<const float> b) noexcept;
};

struct EuclideanDistance {
    static float calculate(std::span<const float> a, std::span<const float> b) noexcept;
};

struct ModelUpdate {
    std::vector<float> sums;
    std::vector<float> counts;

    ModelUpdate() = default;
    ModelUpdate(size_t num_centroids, size_t vec_dim);
};


class ModelTrainer {
public:
    static void update_model(MatrixView<float> model, const ModelUpdate& update);

    template<typename DataProvider, typename DataDistanceMetric>
    static void train_update(
        MatrixView<const float> model,
        MatrixView<const float> neuron_dists,
        DataProvider& training_data_provider,
        float nbhd_radius,
        ModelUpdate& update_scratch,
        ModelUpdate& out,
        std::function<float (float, float)> nbhd_func = 
            [](float dist, float inv_sq_sigma) { return std::exp(dist * inv_sq_sigma); }
    ) {
        auto x_dim = model.get_x_dim();
        auto y_dim = model.get_y_dim();
        auto vec_dim = model.get_vec_dim();

        MatrixView<float> temp_sums_view(x_dim, y_dim, vec_dim, update_scratch.sums);
        MatrixView<float> temp_counts_view(x_dim, y_dim, 1, update_scratch.counts);

        std::ranges::fill(update_scratch.sums, 0);
        std::ranges::fill(update_scratch.counts, 0);

        MatrixView<float> out_sums_view(x_dim, y_dim, vec_dim, out.sums);
        MatrixView<float> out_counts_view(x_dim, y_dim, 1, out.counts);

        std::ranges::fill(out.sums, 0);
        std::ranges::fill(out.counts, 0);

        auto data_point = training_data_provider.next_vec();
        while (data_point) {
            float min_dist = std::numeric_limits<float>::infinity();
            size_t bmu_x_idx = 0, bmu_y_idx = 0;

            // find BMU
            for (size_t x = 0; x < x_dim; ++x) {
                for (size_t y = 0; y < y_dim; ++y) {
                    auto centroid = model.get_vec(x, y);

                    auto dist = DataDistanceMetric::calculate(centroid, *data_point);
                    if (dist < min_dist) {
                        min_dist = dist;
                        bmu_x_idx = x, bmu_y_idx = y;
                    }
                }
            }
            
            // add vec to bmu without applying nbhd function

            // TODO: can this be vectorized instead of using for loop?
            auto sum_to_update = temp_sums_view.get_vec(bmu_x_idx, bmu_y_idx);
            for (size_t v_idx = 0; v_idx < vec_dim; ++v_idx) 
                sum_to_update[v_idx] += (*data_point)[v_idx];

            temp_counts_view.get_vec(bmu_x_idx, bmu_y_idx)[0] += 1;
            
            // read next data point 
            data_point = training_data_provider.next_vec();
        }

        float inv_sq_sigma = -1 / (nbhd_radius * nbhd_radius);

        std::vector<float> thetas(neuron_dists.data().size(), 0);
        MatrixView<float> thetas_matrix(neuron_dists.get_x_dim(), neuron_dists.get_y_dim(), neuron_dists.get_vec_dim(), thetas);
    
        // calculating theta matrix
        for (size_t row_x = 0; row_x < x_dim; ++row_x)
        for (size_t row_y = 0; row_y < y_dim; ++row_y) 
        {
            size_t neuron_idx_1 = row_x * y_dim + row_y;

            for (size_t col_x = 0; col_x < x_dim; ++col_x)
            for (size_t col_y = 0; col_y < y_dim; ++col_y) 
            {
                size_t neuron_idx_2 = col_x * y_dim + col_y;
                thetas_matrix.get_vec(neuron_idx_1, neuron_idx_2)[0] = nbhd_func(neuron_dists.get_vec(neuron_idx_1, neuron_idx_2)[0], inv_sq_sigma);
            }
        }

        // normalizing rows of theta matrix
        for (size_t row_x = 0; row_x < x_dim; ++row_x)
        for (size_t row_y = 0; row_y < y_dim; ++row_y) 
        {
            size_t neuron_idx_1 = row_x * y_dim + row_y;

            float row_sum = 0;

            // sum all values in row
            for (size_t col_x = 0; col_x < x_dim; ++col_x)
            for (size_t col_y = 0; col_y < y_dim; ++col_y) 
            {
                size_t neuron_idx_2 = col_x * y_dim + col_y;
                row_sum += thetas_matrix.get_vec(neuron_idx_1, neuron_idx_2)[0];
            }

            // normalize each value in row
            for (size_t col_x = 0; col_x < x_dim; ++col_x)
            for (size_t col_y = 0; col_y < y_dim; ++col_y) 
            {
                size_t neuron_idx_2 = col_x * y_dim + col_y;
                thetas_matrix.get_vec(neuron_idx_1, neuron_idx_2)[0] /= row_sum;
            }
    
        }
        

        // applying nbhd function
        for (size_t src_x = 0; src_x < x_dim; ++src_x)
        for (size_t src_y = 0; src_y < y_dim; ++src_y) 
        {
            float src_count = temp_counts_view.get_vec(src_x, src_y)[0];

            if (src_count == 0)
                continue;

            auto src_sums = temp_sums_view.get_vec(src_x, src_y);

            for (size_t dest_x = 0; dest_x < x_dim; ++dest_x) 
            for (size_t dest_y = 0; dest_y < y_dim; ++dest_y) 
            {
                    size_t dist_idx_1 = src_x * y_dim + src_y;
                    size_t dist_idx_2 = dest_x * y_dim + dest_y;
                    float theta = thetas_matrix.get_vec(dist_idx_1, dist_idx_2)[0];

                    auto dest_sums = out_sums_view.get_vec(dest_x, dest_y);
                    auto dest_counts = out_counts_view.get_vec(dest_x, dest_y);
                    
                    dest_counts[0] += src_count * theta;
                    for (size_t v_idx = 0; v_idx < vec_dim; ++v_idx) 
                        dest_sums[v_idx] += src_sums[v_idx] * theta;
            }
        }
    }
};


struct FeatureInfo {
    float min_value;
    float max_value;
    size_t bits_precision;
};

// TODO: validate bits_precision: must hold that: bits_precision + padding_bits <= 64

struct QuantizationInfo { // TODO: this should be calcualte from FeatureInfo, which is parsed from a config file 
    float offset; 
    float scale; 
    FeatureInfo feature_info;
    size_t num_hosts;
};

class QuantizationInfoCalculator {
    // TODO: implement
};

constexpr size_t PAILLIER_PACKING_BITS_PER_BLOCK = (Paillier::plain_bytes - 1) * 8;

class PaillierBitPacker {
private:
    std::span<uint8_t> out_;
    
    size_t current_block_idx_ = 0;
    size_t current_byte_idx_ = 0;
    size_t current_bit_offset_ = 0;
    size_t current_block_bits_used_ = 0;

    const size_t bits_per_block_;
    
public:
    PaillierBitPacker(std::span<uint8_t> out, size_t bits_per_block) : out_(out), bits_per_block_(bits_per_block) {};

    void pack_next(uint64_t value, size_t num_bits);
};

class PaillierBitUnpacker {
private:
    std::span<const uint8_t> in_;
    
    size_t current_block_idx_ = 0;
    size_t current_byte_idx_ = 0;
    size_t current_bit_offset_ = 0;
    size_t current_block_bits_used_ = 0;

    const size_t bits_per_block_;
    
public:
    PaillierBitUnpacker(std::span<const uint8_t> in, size_t bits_per_block) : in_(in), bits_per_block_(bits_per_block) {};

    uint64_t unpack_next(size_t num_bits);
};


struct AffineQuantizationStrategy {
    static uint64_t quantize(float value, const QuantizationInfo& quant_info);
    static float dequantize(uint64_t value, const QuantizationInfo& quant_info);
};


struct InOrderUpdatePackingStrategy {
    static size_t calculate_num_blocks(
        std::span<const QuantizationInfo> feature_quant_infos,
        const QuantizationInfo& counts_quant_info,
        size_t padding_bits,
        size_t bits_per_block,
        size_t num_centroids = 1
    );

    template<typename QuantizationStrategy>
    static void quantize_and_pack(
        const ModelUpdate& update,
        std::span<const QuantizationInfo> feature_quant_infos,
        const QuantizationInfo& counts_quant_info,
        size_t padding_bits,
        std::span<uint8_t> packed_out
    ) {
        std::ranges::fill(packed_out, 0);

        PaillierBitPacker packer(packed_out, PAILLIER_PACKING_BITS_PER_BLOCK);

        size_t centroids_count = update.counts.size();
        size_t vec_dim = feature_quant_infos.size();

        for (size_t centroid_idx = 0; centroid_idx < centroids_count; ++centroid_idx) {
            // pack all feature then pack count   
            for (size_t feature_idx = 0; feature_idx < vec_dim; ++feature_idx) {
                const QuantizationInfo& feature_quant_info = feature_quant_infos[feature_idx];

                uint64_t quantized_value = QuantizationStrategy::quantize(
                    update.sums[centroid_idx * vec_dim + feature_idx],
                    feature_quant_info
                );
                packer.pack_next(quantized_value, feature_quant_info.feature_info.bits_precision + padding_bits);
            }

            uint64_t quantized_count = QuantizationStrategy::quantize(
                update.counts[centroid_idx],
                counts_quant_info
            );
            packer.pack_next(quantized_count, counts_quant_info.feature_info.bits_precision + padding_bits);
        }
    }

    template<typename QuantizationStrategy>
    static void unpack_and_dequantize(
        std::span<const uint8_t> packed_update,
        std::span<const QuantizationInfo> feature_quant_infos,
        const QuantizationInfo& counts_quant_info,
        size_t padding_bits,
        ModelUpdate& update_out
    ) {
        PaillierBitUnpacker unpacker(packed_update, PAILLIER_PACKING_BITS_PER_BLOCK);

        size_t centroids_count = update_out.counts.size();
        size_t vec_dim = feature_quant_infos.size();

        for (size_t centroid_idx = 0; centroid_idx < centroids_count; ++centroid_idx) {
            // unpack all feature then unpack count   
            for (size_t feature_idx = 0; feature_idx < vec_dim; ++feature_idx) {
                const QuantizationInfo& feature_quant_info = feature_quant_infos[feature_idx];

                uint64_t unpacked_value = unpacker.unpack_next(feature_quant_info.feature_info.bits_precision + padding_bits);
                float dequantized_value = QuantizationStrategy::dequantize(
                    unpacked_value,
                    feature_quant_info
                );
                update_out.sums[centroid_idx * vec_dim + feature_idx] = dequantized_value;
            }

            uint64_t unpacked_count = unpacker.unpack_next(counts_quant_info.feature_info.bits_precision + padding_bits);
            float dequantized_count = QuantizationStrategy::dequantize(
                unpacked_count,
                counts_quant_info
            );
            update_out.counts[centroid_idx] = dequantized_count;
        }
    }
};



// COORDINATOR EXECUTABLE
//

class EncryptedUpdateAccumulator { // TODO: make thread safe if the main coordinator loop will be async
private:
    std::vector<uint8_t> enc_blocks_; 
    std::vector<bool> blocks_initialized_;

    std::span<uint8_t, Paillier::cipher_bytes> get_block(size_t block_id);

public:
    EncryptedUpdateAccumulator(size_t blocks);

    std::span<const uint8_t> get_accumulator() const;

    inline size_t size() { return blocks_initialized_.size(); }

    void add_block(size_t block_id, std::span<const uint8_t, Paillier::cipher_bytes> block, const Paillier::HomomorphicEvaluator& evaluator);

    void clear();
};


// LOGICAL request status, NOT NETWORK REQUEST!
enum class RequestStatus {
    SUCCESS,
    FAILED_IN_PROGRESS,
    FAILED_NOT_RUNNING
};


class DataHostProxy {
public: //FIXME: this API will need to change, right now all this is synchronous and sending one block per function call, but multiple blocks need to be packaged in one network packet
// this should use streaming too 
    virtual RequestStatus initialize_job(
        size_t x_dim, size_t y_dim, size_t vec_dim,
        size_t num_aggregations, 
        const std::vector<QuantizationInfo>& feature_quant_infos,
        const QuantizationInfo& counts_quant_info
    ) = 0;

    virtual RequestStatus start_epoch(std::span<const float> model, float nbhd_radius) = 0;   
    virtual RequestStatus fetch_and_accumulate_updates(EncryptedUpdateAccumulator& accumulator, const Paillier::HomomorphicEvaluator& evaluator) = 0;

    virtual RequestStatus start_decryption(std::span<const uint8_t> ciphertext) = 0;
    virtual RequestStatus fetch_decrypted(std::span<uint8_t> out) = 0;

    virtual ~DataHostProxy() = default;
};


void bounded_random_model_init(std::span<float> model, std::span<FeatureInfo> feature_infos);


namespace request_util {
    RequestStatus retry(
        std::function<RequestStatus()> f,
        std::chrono::milliseconds delay,
        size_t max_tries = std::numeric_limits<size_t>::max(),
        std::function<bool(RequestStatus)> success_condition = [](RequestStatus rs) { return rs == RequestStatus::SUCCESS; }
    );
};


constexpr size_t POLL_UPDATES_DELAY_MS = 5000;
constexpr size_t POLL_UPDATES_MAX_TRIES = 20;

constexpr size_t POLL_DECRYPTION_DELAY_MS = 5000;
constexpr size_t POLL_DECRYPTION_MAX_TRIES = 10;

// this class to be instantiated after parsing config from CLI
template<typename UpdatePackingStrategy, typename QuantizationStrategy, typename ModelTrainingStrategy>
class CoordinatorManager {
private:
    std::vector<std::unique_ptr<DataHostProxy>> data_hosts_;
    Paillier::HomomorphicEvaluator evaluator_;

public:
    CoordinatorManager(
        std::vector<std::unique_ptr<DataHostProxy>>&& data_hosts,
        const Paillier::PublicKey& pub_key
    ) : data_hosts_(std::move(data_hosts)), evaluator_(pub_key) {}

    std::vector<float> train(
        size_t x_dim, size_t y_dim, size_t vec_dim,
        const std::vector<float>& nbhd_radii,
        const std::vector<QuantizationInfo>& feature_quant_infos,
        const QuantizationInfo& counts_quant_info,
        std::function<void (std::span<float>, std::span<FeatureInfo>)> model_init_strategy = 
            [](std::span<float> model, std::span<FeatureInfo> feature_infos) { bounded_random_model_init(model, feature_infos); }
    ) {
        std::vector<FeatureInfo> feature_infos;
        std::transform(
            feature_quant_infos.begin(), 
            feature_quant_infos.end(),
            std::back_inserter(feature_infos),
            [](const QuantizationInfo& q_info) { return q_info.feature_info; }
        );

        size_t num_aggregations = data_hosts_.size();

        std::vector<float> model_data(x_dim * y_dim * vec_dim, 0);
        model_init_strategy(model_data, feature_infos);
        MatrixView<float> model_view(x_dim, y_dim, vec_dim, model_data);

        size_t padding_bits = std::ceil(std::log2(num_aggregations));
        size_t num_blocks = UpdatePackingStrategy::calculate_num_blocks(feature_quant_infos, counts_quant_info, padding_bits, PAILLIER_PACKING_BITS_PER_BLOCK, model_view.size());

        std::vector<uint8_t> decrypted_blocks(num_blocks * Paillier::plain_bytes, 0);
        EncryptedUpdateAccumulator accumulator(num_blocks);
        ModelUpdate update_buffer(
            model_view.get_x_dim() * model_view.get_y_dim(), 
            model_view.get_vec_dim()
        );

        for (auto&& data_host : data_hosts_)
            data_host->initialize_job(
                x_dim, y_dim, vec_dim,
                num_aggregations,
                feature_quant_infos,
                counts_quant_info
            );

        // training epochs
        for (auto&& nbhd_radius : nbhd_radii) {
            // signal to begin training
            for (auto&& data_host : data_hosts_)
                data_host->start_epoch(model_data, nbhd_radius);

            std::vector<bool> accumulated(false, data_hosts_.size());

            // receiveing trainign updates
            RequestStatus poll_updates_status = request_util::retry(
                [&](){
                    RequestStatus all_done = RequestStatus::SUCCESS;

                    for (size_t dh_idx = 0; dh_idx < data_hosts_.size(); ++dh_idx) {
                        if (accumulated[dh_idx])
                            continue;

                        auto&& data_host = data_hosts_[dh_idx];

                        switch (data_host->fetch_and_accumulate_updates(accumulator, evaluator_)) {
                            case RequestStatus::SUCCESS:
                                accumulated[dh_idx] = true;
                                break;
                            case RequestStatus::FAILED_IN_PROGRESS:
                                all_done = RequestStatus::FAILED_IN_PROGRESS;       
                                break;
                            case RequestStatus::FAILED_NOT_RUNNING:
                                throw std::runtime_error("Failed to fetch updates, epoch training is not running on at least one host!");
                            default:
                                throw std::invalid_argument("Unhandled RequestStatus");
                        }
                    }

                    return all_done;
                },
                std::chrono::milliseconds(POLL_UPDATES_DELAY_MS),
                POLL_UPDATES_MAX_TRIES
            );

            if (poll_updates_status == RequestStatus::FAILED_IN_PROGRESS)
                throw std::runtime_error("Failed to retrieve model updates from all hosts in time, not all done processing"); //FIXME: better message, handling
    
            // decryption of updates
            auto& decryption_host = data_hosts_[0];

            decryption_host->start_decryption(accumulator.get_accumulator());       

            RequestStatus poll_decryption_status = request_util::retry(
                [&](){
                   return decryption_host->fetch_decrypted(decrypted_blocks);
                },
                std::chrono::milliseconds(POLL_DECRYPTION_DELAY_MS),
                POLL_DECRYPTION_MAX_TRIES 
            );

            if (poll_decryption_status == RequestStatus::FAILED_IN_PROGRESS)
                throw std::runtime_error("Failed to retrieve decrypted model updates from host in time, not done processing"); //FIXME: better message, handling
            
            // unpacking and dequantization
            UpdatePackingStrategy::template unpack_and_dequantize<QuantizationStrategy>(
                decrypted_blocks,
                feature_quant_infos,
                counts_quant_info,
                padding_bits,
                update_buffer
            );
            
            // model update
            ModelTrainingStrategy::update_model(model_view, update_buffer);

            accumulator.clear();
        }

        return model_data;    
    }
};



// DATA HOST EXECUTABLE
//
constexpr size_t DEFAULT_BIN_READER_BUFFER_SIZE = 64 * 1024 * 1024; // desired size of buffer in num of bytes 


class BinFileDatasetProvider { 
private:
    size_t vec_dim_;

    std::string filepath_;
    std::ifstream file_;
    std::vector<float> buffer_;

    size_t current_vec_idx_ = 0;
    size_t current_vec_count_ = 0;
    
    bool load_next_chunk();

public:
    BinFileDatasetProvider(size_t vec_dim, std::string_view filepath, size_t buffer_size_b = DEFAULT_BIN_READER_BUFFER_SIZE);

    std::optional<std::span<const float>> next_vec();

    void reset();
};


enum class WorkerStatus {
    READY,
    BUSY,
    DONE
};
// networking manager calls functions on this object when receiving orders from coordinator remote - that whole thing will be DataHostManager
// api of this will also need to change - stream enc blocks instead of storing whole
// need thread safety if this will be used by async network controller
template<typename UpdatePackingStrategy, typename QuantizationStrategy, typename ModelTrainingStrategy, typename DataProvider>
class DataHostManager {
private:
    Paillier::Encryptor encryptor_;
    Paillier::Decryptor decryptor_;

    // worker thread
    std::jthread worker_;
    std::mutex mtx_; // protects scheduled_task_ and task_status_
    std::condition_variable schedule_cv_;
    std::optional<std::function<void()>> scheduled_task_;
    WorkerStatus task_status_;

    std::unique_ptr<DataProvider> data_provider_;

    size_t padding_bits_;
    size_t num_blocks_;

    std::vector<QuantizationInfo> feature_quant_infos_;
    QuantizationInfo counts_quant_info_;

    size_t x_dim_, y_dim_, vec_dim_;

    std::vector<float> model_weights_;
    std::vector<float> neuron_dists_;

    std::vector<uint8_t> local_enc_buffer_;
    std::vector<uint8_t> local_plain_buffer_;
    ModelUpdate local_update_buffer_;
    ModelUpdate local_update_scratch_;

    void worker_thread() {  
        while (true) {
            std::unique_lock<std::mutex> lk1(mtx_);               
            std::function<void()> f;
            schedule_cv_.wait(lk1, [&]{ return scheduled_task_; });
            f = std::move(scheduled_task_.value());
            lk1.unlock();

            // do task 
            try {
                f();   // FIXME: better exception handling 
            } catch (const std::exception& e) {
                std::cout << e.what() << std::endl;
            }
            
            std::lock_guard<std::mutex> lk2(mtx_);
            scheduled_task_ = std::nullopt;
            task_status_ = WorkerStatus::DONE;
        }
    }

public:
    DataHostManager(const Paillier::KeyPair& keypair)
    : encryptor_(keypair.pub_key), decryptor_(keypair), worker_([&] { worker_thread(); }) {};

    void initialize_job(
        size_t x_dim, size_t y_dim, size_t vec_dim,
        size_t num_aggregations, 
        const std::vector<QuantizationInfo>& feature_quant_infos,
        const QuantizationInfo& counts_quant_info,
        std::unique_ptr<DataProvider>&& data_provider,
        std::function<float (std::span<const float>, std::span<const float>)> neuron_distance_metric = 
            [](std::span<const float> vec_1, std::span<const float> vec_2) { return EuclideanSquaredDistance::calculate(vec_1, vec_2); }
    ) {
        std::lock_guard<std::mutex> lk(mtx_);

        scheduled_task_ = std::nullopt;
        task_status_ = WorkerStatus::READY;

        padding_bits_ = std::ceil(std::log2(num_aggregations));
        x_dim_ = x_dim;
        y_dim_ = y_dim;
        vec_dim_ = vec_dim;

        data_provider_ = std::move(data_provider);
        feature_quant_infos_ = feature_quant_infos;
        counts_quant_info_ = counts_quant_info;

        size_t total_neurons = x_dim_ * y_dim_;
        size_t total_features = x_dim * y_dim * vec_dim;
        num_blocks_ = UpdatePackingStrategy::calculate_num_blocks(feature_quant_infos, counts_quant_info, padding_bits_, PAILLIER_PACKING_BITS_PER_BLOCK, x_dim_ * y_dim_);

        model_weights_.resize(total_features, 0);
        neuron_dists_.resize(total_neurons * total_neurons, 0);

        local_enc_buffer_.resize(num_blocks_ * Paillier::cipher_bytes, 0);
        local_plain_buffer_.resize(num_blocks_ * Paillier::plain_bytes, 0);
        local_update_buffer_ = ModelUpdate(x_dim_ * y_dim_, vec_dim_);
        local_update_scratch_ = ModelUpdate(x_dim_ * y_dim_, vec_dim_);

        // calculate neuron dist matrix
        MatrixView<float> neuron_dist_matrix(total_neurons, total_neurons, 1, neuron_dists_);
        std::array<float, 2> pt_1;
        std::array<float, 2> pt_2;
               
        for (size_t x_1 = 0; x_1 < x_dim_; ++x_1)
        for (size_t y_1 = 0; y_1 < y_dim_; ++y_1)
            for (size_t x_2 = 0; x_2 < x_dim_; ++x_2)
            for (size_t y_2 = 0; y_2 < y_dim_; ++y_2) 
            {
                size_t dist_idx_1 = x_1 * y_dim_ + y_1;
                size_t dist_idx_2 = x_2 * y_dim_ + y_2;

                pt_1[0] = x_1, pt_1[1] = y_1;   
                pt_2[0] = x_2, pt_2[1] = y_2;   

                float dist = neuron_distance_metric(pt_1, pt_2);
                neuron_dist_matrix.get_vec(dist_idx_1, dist_idx_2)[0] = dist;
            }
    }

    template<typename DataDistanceMetric>
    WorkerStatus start_epoch(std::span<const float> model_weights, float nbhd_radius) {
        {
            std::lock_guard<std::mutex> lk(mtx_);

            if (task_status_ != WorkerStatus::READY)
                return task_status_;
            
            scheduled_task_ = [&]() {
                data_provider_->reset();
                model_weights_.assign(model_weights.begin(), model_weights.end());

                MatrixView<const float> model_view(x_dim_, y_dim_, vec_dim_, model_weights_);
                MatrixView<const float> neuron_dists_view(x_dim_ * y_dim_, x_dim_ * y_dim_, 1, neuron_dists_);

                ModelTrainingStrategy::template train_update<DataProvider, DataDistanceMetric>(
                    model_view,
                    neuron_dists_view,
                    *data_provider_,
                    nbhd_radius,
                    local_update_scratch_,
                    local_update_buffer_
                );
                UpdatePackingStrategy::template quantize_and_pack<QuantizationStrategy>(
                    local_update_buffer_,
                    feature_quant_infos_,
                    counts_quant_info_,
                    padding_bits_,
                    local_plain_buffer_
                );

                for (size_t block_idx = 0; block_idx < num_blocks_; ++block_idx) {
                    std::span<const uint8_t, Paillier::plain_bytes> block(
                        &local_plain_buffer_[block_idx * Paillier::plain_bytes],
                        Paillier::plain_bytes
                    );
                    auto enc_block = encryptor_.encrypt(block);
                    std::memcpy(&local_enc_buffer_[block_idx * Paillier::cipher_bytes], enc_block.data(), enc_block.size());
                }
            };
        }
        schedule_cv_.notify_one();
        
        return WorkerStatus::READY;
    }

    // FIXME: need to keep track of which job is done - decryption or epoch? even though only one can be running at a time and user should keep track
    std::variant<WorkerStatus, std::vector<uint8_t>> get_enc_updates() {
        std::lock_guard<std::mutex> lk(mtx_);

        if (task_status_ != WorkerStatus::DONE)
            return std::variant<WorkerStatus, std::vector<uint8_t>>(task_status_);

        task_status_ = WorkerStatus::READY;
        return std::variant<WorkerStatus, std::vector<uint8_t>>(local_enc_buffer_);
    }

    WorkerStatus start_decryption(std::span<const uint8_t> ciphertext) {
        {
            std::lock_guard<std::mutex> lk(mtx_);

            if (task_status_ != WorkerStatus::READY)
                return task_status_;
            
            scheduled_task_ = [&]() {
                for (size_t block_idx = 0; block_idx < num_blocks_; ++block_idx) {
                    std::span<const uint8_t, Paillier::cipher_bytes> block(
                        &ciphertext[block_idx * Paillier::cipher_bytes],
                        Paillier::cipher_bytes
                    );
                    auto plain_block = decryptor_.decrypt(block);
                    std::memcpy(&local_plain_buffer_[block_idx * Paillier::plain_bytes], plain_block.data(), plain_block.size());
                }
            };
        }
        schedule_cv_.notify_one();
        
        return WorkerStatus::READY;
    }

    // FIXME: need to keep track of which job is done - decryption or epoch? even though only one can be running at a time and user should keep track
    std::variant<WorkerStatus, std::vector<uint8_t>> get_decrypted() {
        std::lock_guard<std::mutex> lk(mtx_);

        if (task_status_ != WorkerStatus::DONE)
            return std::variant<WorkerStatus, std::vector<uint8_t>>(task_status_);

        task_status_ = WorkerStatus::READY;
        return std::variant<WorkerStatus, std::vector<uint8_t>>(local_plain_buffer_);
    }
};



// MOCKING
//
class DataHostLocalEmulator : public DataHostProxy {
private:
    using Manager = DataHostManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer, BinFileDatasetProvider>;

    std::unique_ptr<Manager> host_manager_;
    std::string data_filepath_;

public:
    DataHostLocalEmulator(
        std::unique_ptr<Manager>&& host_manager,
        std::string_view data_filepath
    ) 
    : host_manager_(std::move(host_manager)), data_filepath_(data_filepath) {};

    RequestStatus initialize_job(
        size_t x_dim, size_t y_dim, size_t vec_dim,
        size_t num_aggregations, 
        const std::vector<QuantizationInfo>& feature_quant_infos,
        const QuantizationInfo& counts_quant_inf
    ) override;

    RequestStatus start_epoch(std::span<const float> model, float nbhd_radius) override;   
    RequestStatus fetch_and_accumulate_updates(EncryptedUpdateAccumulator& accumulator, const Paillier::HomomorphicEvaluator& evaluator) override;

    RequestStatus start_decryption(std::span<const uint8_t> ciphertext) override;
    RequestStatus fetch_decrypted(std::span<uint8_t> out) override;
};

#endif
