#include <gtest/gtest.h>

#include "paillier/paillier.h"
#include "som/coordinator.h"
#include "som/data_host.h"


// MOCKING
//
class LocalEmulatorDataHostGateway : public DataHostGateway {
private:
    using Manager = DataHostManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy, BinFileDatasetProvider>;

    std::unique_ptr<Manager> host_manager_;
    std::string data_filepath_;

public:
    LocalEmulatorDataHostGateway(
        std::unique_ptr<Manager>&& host_manager,
        std::string_view data_filepath
    ) 
    : host_manager_(std::move(host_manager)), data_filepath_(data_filepath) {};

    RequestStatus initialize_job(
        size_t x_dim, size_t y_dim, size_t vec_dim,
        size_t num_aggregations, 
        const std::vector<QuantizationInfo>& feature_quant_infos,
        const QuantizationInfo& counts_quant_info
    ) override {
    host_manager_->initialize_job(
        x_dim, y_dim, vec_dim,
        num_aggregations,
        feature_quant_infos,
        counts_quant_info, 
        std::make_unique<BinFileDatasetProvider>(vec_dim, data_filepath_)
    );

    return RequestStatus::SUCCESS;
}

    RequestStatus start_epoch(std::span<const float> model, float nbhd_radius) override {
        host_manager_->start_epoch<EuclideanSquaredDistance>(model, nbhd_radius);   
        return RequestStatus::SUCCESS;
    }
    RequestStatus fetch_and_accumulate_updates(EncryptedUpdateAccumulator& accumulator, const Paillier::HomomorphicEvaluator& evaluator) override {
        auto res = host_manager_->get_enc_updates();

        if (std::holds_alternative<WorkerStatus>(res)) {
            return RequestStatus::FAILED_IN_PROGRESS;
        }

        auto updates = std::get<std::vector<uint8_t>>(res);

        for (size_t block_idx = 0; block_idx < accumulator.size(); ++block_idx) {
            std::span<uint8_t, Paillier::cipher_bytes> block(
                &updates[block_idx * Paillier::cipher_bytes],
                Paillier::cipher_bytes
            );
            accumulator.add_block(block_idx, block, evaluator);
        }

        return RequestStatus::SUCCESS;
    }

    RequestStatus start_decryption(std::span<const uint8_t> ciphertext) override {
        host_manager_->start_decryption(ciphertext);
        return RequestStatus::SUCCESS;
    }
    RequestStatus fetch_decrypted(std::span<uint8_t> out) override {
        auto res = host_manager_->get_decrypted();

        if (std::holds_alternative<WorkerStatus>(res)) {
            return RequestStatus::FAILED_IN_PROGRESS;
        }

        auto plain = std::get<std::vector<uint8_t>>(res);
        std::memcpy(out.data(), plain.data(), plain.size());
        return RequestStatus::SUCCESS;
    }
};


TEST (FederatedTrainingMockNetwork, OneCentroidSOMOneHost) {
    auto keypair = Paillier::generate_keypair();

    size_t som_dim = 1;
    size_t vec_dim = 3;

    size_t num_hosts = 1;

    std::string data_path = "data/rgb_10k.bin";

    std::vector<QuantizationInfo> feature_quant_infos;
    for (size_t i = 0; i < vec_dim; ++i)
        feature_quant_infos.push_back({
            .offset = 0,
            .scale = 10000,
            .feature_info = { .min_value = 0, .max_value = 255, .bits_precision = 35 },
            .num_hosts = num_hosts
        });

    QuantizationInfo counts_quant_info {
        .offset = 0,
        .scale = 1,
        .feature_info = { .min_value = 0, .max_value = 10000, .bits_precision = 32 },
        .num_hosts = num_hosts
    };

    std::vector<std::unique_ptr<DataHostGateway>> data_hosts;
    for (size_t i = 0; i < num_hosts; ++i)
        data_hosts.push_back(std::make_unique<LocalEmulatorDataHostGateway>(
            std::make_unique<DataHostManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy, BinFileDatasetProvider>>(keypair),
            data_path
        ));

    CoordinatorManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy> coordinator(
        std::move(data_hosts),
        keypair.pub_key
    );

    std::vector<float> nbhd_radii = { 5, 4, 3, 2, 1 };

    std::vector<float> model_result = coordinator.train(
        som_dim, som_dim, vec_dim,
        nbhd_radii,
        feature_quant_infos,
        counts_quant_info
    );

    // mean of dataset
    EXPECT_NEAR(model_result[0], 128.118, 2);
    EXPECT_NEAR(model_result[1], 127.4605, 2);
    EXPECT_NEAR(model_result[2], 126.2885, 2);
}

TEST (FederatedTrainingMockNetwork, OneCentroidSOMThreeHosts) {
    auto keypair = Paillier::generate_keypair();

    size_t som_dim = 1;
    size_t vec_dim = 3;

    size_t num_hosts = 3;

    std::string data_path_1 = "data/rgb_5k_1.bin";
    std::string data_path_2 = "data/rgb_5k_2.bin";
    std::string data_path_3 = "data/rgb_5k_3.bin";

    std::vector<QuantizationInfo> feature_quant_infos;
    for (size_t i = 0; i < vec_dim; ++i)
        feature_quant_infos.push_back({
            .offset = 0,
            .scale = 10000,
            .feature_info = { .min_value = 0, .max_value = 255, .bits_precision = 40 },
            .num_hosts = num_hosts
        });

    QuantizationInfo counts_quant_info {
        .offset = 0,
        .scale = 1,
        .feature_info = { .min_value = 0, .max_value = 15000, .bits_precision = 32 },
        .num_hosts = num_hosts
    };

    std::vector<std::unique_ptr<DataHostGateway>> data_hosts;

    data_hosts.push_back(std::make_unique<LocalEmulatorDataHostGateway>(
        std::make_unique<DataHostManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy, BinFileDatasetProvider>>(keypair),
        data_path_1
    ));
    data_hosts.push_back(std::make_unique<LocalEmulatorDataHostGateway>(
        std::make_unique<DataHostManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy, BinFileDatasetProvider>>(keypair),
        data_path_2
    ));
    data_hosts.push_back(std::make_unique<LocalEmulatorDataHostGateway>(
        std::make_unique<DataHostManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy, BinFileDatasetProvider>>(keypair),
        data_path_3
    ));

    CoordinatorManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy> coordinator(
        std::move(data_hosts),
        keypair.pub_key
    );

    std::vector<float> nbhd_radii = { 5, 4, 3, 2, 1 };

    std::vector<float> model_result = coordinator.train(
        som_dim, som_dim, vec_dim,
        nbhd_radii,
        feature_quant_infos,
        counts_quant_info
    );

    // mean of dataset
    EXPECT_NEAR(model_result[0], 127, 2);
    EXPECT_NEAR(model_result[1], 127, 2);
    EXPECT_NEAR(model_result[2], 128, 2);
}

TEST (FederatedTrainingMockNetwork, OneCentroidSOMIntegerOneHost) {
    auto keypair = Paillier::generate_keypair();

    size_t som_dim = 1;
    size_t vec_dim = 3;

    size_t num_hosts = 1;

    std::string data_path = "data/rgb_10k.bin";

    std::vector<QuantizationInfo> feature_quant_infos;
    for (size_t i = 0; i < vec_dim; ++i)
        feature_quant_infos.push_back({
            .offset = 0,
            .scale = 1,
            .feature_info = { .min_value = 0, .max_value = 255, .bits_precision = 32 },
            .num_hosts = num_hosts
        });

    QuantizationInfo counts_quant_info {
        .offset = 0,
        .scale = 1,
        .feature_info = { .min_value = 0, .max_value = 10000, .bits_precision = 32 },
        .num_hosts = num_hosts
    };

    std::vector<std::unique_ptr<DataHostGateway>> data_hosts;
    for (size_t i = 0; i < num_hosts; ++i)
        data_hosts.push_back(std::make_unique<LocalEmulatorDataHostGateway>(
            std::make_unique<DataHostManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy, BinFileDatasetProvider>>(keypair),
            data_path
        ));

    CoordinatorManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy> coordinator(
        std::move(data_hosts),
        keypair.pub_key
    );

    std::vector<float> nbhd_radii = { 5, 4, 3, 2, 1 };

    std::vector<float> model_result = coordinator.train(
        som_dim, som_dim, vec_dim,
        nbhd_radii,
        feature_quant_infos,
        counts_quant_info
    );

    // mean of dataset
    EXPECT_FLOAT_EQ(model_result[0], 128.118);
    EXPECT_FLOAT_EQ(model_result[1], 127.4605);
    EXPECT_FLOAT_EQ(model_result[2], 126.2885);
}
