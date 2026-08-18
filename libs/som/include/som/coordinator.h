#ifndef COORDINATOR_H_
#define COORDINATOR_H_

#include "paillier_util.h"
#include "som_math.h"

#include <vector>
#include <memory>
#include <chrono>

constexpr size_t POLL_UPDATES_DELAY_MS = 5000;
constexpr size_t POLL_UPDATES_MAX_TRIES = 20;

constexpr size_t POLL_DECRYPTION_DELAY_MS = 5000;
constexpr size_t POLL_DECRYPTION_MAX_TRIES = 10;

// LOGICAL request status, NOT NETWORK REQUEST!
enum class RequestStatus {
    SUCCESS,
    FAILED_IN_PROGRESS,
    FAILED_NOT_RUNNING
};


class DataHostProxy {
public: 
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


namespace request_util {
    RequestStatus retry(
        std::function<RequestStatus()> f,
        std::chrono::milliseconds delay,
        size_t max_tries = std::numeric_limits<size_t>::max(),
        std::function<bool(RequestStatus)> success_condition = [](RequestStatus rs) { return rs == RequestStatus::SUCCESS; }
    );
};


template<typename UpdatePackingStrategy, typename QuantizationStrategy, typename ModelTrainingStrategy>
class CoordinatorManager {
private:
    std::vector<std::unique_ptr<DataHostProxy>> data_hosts_;
    Paillier::HomomorphicEvaluator evaluator_;

    RequestStatus poll_all_host_updates(std::vector<bool>& accumulated, EncryptedUpdateAccumulator& accumulator) {
        return request_util::retry(
            [&](){
                RequestStatus all_done = RequestStatus::SUCCESS;

                for (size_t dh_idx = 0; dh_idx < data_hosts_.size(); ++dh_idx) {
                    if (accumulated[dh_idx])
                        continue;

                    const auto& data_host = data_hosts_[dh_idx];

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
    }

    RequestStatus poll_host_decryption(DataHostProxy& host, std::span<uint8_t> decrypted_blocks) {
        return request_util::retry(
            [&](){
               return host.fetch_decrypted(decrypted_blocks);
            },
            std::chrono::milliseconds(POLL_DECRYPTION_DELAY_MS),
            POLL_DECRYPTION_MAX_TRIES 
        );
    }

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
        size_t num_blocks = UpdatePackingStrategy::calculate_num_blocks(
            feature_quant_infos,
            counts_quant_info,
            padding_bits,
            PAILLIER_PACKING_BITS_PER_BLOCK,
            model_view.size()
        );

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

            std::vector<bool> accumulated(data_hosts_.size(), false);

            // receiveing trainign updates
            RequestStatus poll_updates_status = poll_all_host_updates(accumulated, accumulator);
            if (poll_updates_status == RequestStatus::FAILED_IN_PROGRESS)
                throw std::runtime_error("Failed to retrieve model updates from all hosts in time, not all done processing"); //FIXME: better message, handling
    
            // decryption of updates
            const auto& decryption_host = data_hosts_[0];
            decryption_host->start_decryption(accumulator.get_accumulator());       

            // receiveing decrypted updates
            RequestStatus poll_decryption_status = poll_host_decryption(*decryption_host, decrypted_blocks);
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

#endif
