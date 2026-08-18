#ifndef DATA_HOST_H_
#define DATA_HOST_H_

#include "paillier_util.h"
#include "som_math.h"

#include <vector>
#include <span>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <variant>
#include <exception>
#include <optional>

enum class WorkerStatus {
    READY,
    BUSY,
    DONE
};

template<typename UpdatePackingStrategy, typename QuantizationStrategy, typename ModelTrainingStrategy, typename DataProvider>
class DataHostManager {
private:
    Paillier::Encryptor encryptor_;
    Paillier::Decryptor decryptor_;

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

    // worker thread
    std::mutex mtx_; // protects scheduled_task_ and task_status_
    std::condition_variable schedule_cv_;
    bool stop_ = false;
    WorkerStatus task_status_;
    std::optional<std::function<void()>> scheduled_task_;
    std::exception_ptr worker_exception_ = nullptr;
    std::jthread worker_;

    void worker_thread() {  
        while (true) {
            std::unique_lock<std::mutex> lk1(mtx_);               
            std::function<void()> f;
            schedule_cv_.wait(lk1, [&]{ return scheduled_task_ || stop_; });
            if (stop_)
                break;
            f = std::move(scheduled_task_.value());
            scheduled_task_ = std::nullopt;
            lk1.unlock();

            // do task 
            try {
                f();   
            } catch (...) {
                std::lock_guard<std::mutex> lk(mtx_);
                worker_exception_ = std::current_exception();
            }
            
            std::lock_guard<std::mutex> lk2(mtx_);
            task_status_ = WorkerStatus::DONE;
        }
    }
    
    void throw_if_worker_exception_lock() {
        if (worker_exception_) {
            std::exception_ptr e = std::move(worker_exception_);           
            worker_exception_ = nullptr;
            task_status_ = WorkerStatus::READY;
            std::rethrow_exception(e);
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
        worker_exception_ = nullptr;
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
        num_blocks_ = UpdatePackingStrategy::calculate_num_blocks(
            feature_quant_infos,
            counts_quant_info,
            padding_bits_,
            PAILLIER_PACKING_BITS_PER_BLOCK,
            x_dim_ * y_dim_
        );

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
            
            task_status_ = WorkerStatus::BUSY;
            data_provider_->reset();
            model_weights_.assign(model_weights.begin(), model_weights.end());

            scheduled_task_ = [&, nbhd_radius]() {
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

        throw_if_worker_exception_lock();

        task_status_ = WorkerStatus::READY;
        return std::variant<WorkerStatus, std::vector<uint8_t>>(local_enc_buffer_);
    }

    WorkerStatus start_decryption(std::span<const uint8_t> ciphertext) {
        {
            std::lock_guard<std::mutex> lk(mtx_);

            if (task_status_ != WorkerStatus::READY)
                return task_status_;

            task_status_ = WorkerStatus::BUSY;
            local_enc_buffer_.assign(ciphertext.begin(), ciphertext.end());
            
            scheduled_task_ = [&]() {
                for (size_t block_idx = 0; block_idx < num_blocks_; ++block_idx) {
                    std::span<const uint8_t, Paillier::cipher_bytes> block(
                        &local_enc_buffer_[block_idx * Paillier::cipher_bytes],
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

        throw_if_worker_exception_lock();

        task_status_ = WorkerStatus::READY;
        return std::variant<WorkerStatus, std::vector<uint8_t>>(local_plain_buffer_);
    }

    ~DataHostManager() {
        {
            std::lock_guard lk(mtx_);
            stop_ = true;
        }
        schedule_cv_.notify_one();
    }
};

#endif
