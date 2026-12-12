#include <gtest/gtest.h>

#include <fstream>

#include "paillier/paillier.h"
#include "som/coordinator.h"
#include "som/data_host.h"

constexpr size_t DEFAULT_BIN_READER_BUFFER_SIZE = 64 * 1024 * 1024; // desired size of buffer in num of bytes

class BinFileDatasetProvider
{
private:
    size_t vec_dim_;

    std::string filepath_;
    std::ifstream file_;
    std::vector<float> buffer_;

    size_t current_vec_idx_ = 0;
    size_t current_vec_count_ = 0;

    bool load_next_chunk();

public:
    BinFileDatasetProvider(size_t vec_dim, std::string_view filepath,
                           size_t buffer_size_b = DEFAULT_BIN_READER_BUFFER_SIZE);

    std::optional<std::span<const float>> next_vec();

    void reset();
};

BinFileDatasetProvider::BinFileDatasetProvider(size_t vec_dim, std::string_view filepath, size_t buffer_size_b)
    : vec_dim_(vec_dim), filepath_(std::string(filepath)), file_(filepath_, std::ios::binary)
{
    if (!file_.is_open())
        throw std::runtime_error("Failed to open file \"" + filepath_ + "\"");

    size_t vecs_per_chunk = buffer_size_b / (vec_dim_ * sizeof(float));
    buffer_.resize(vecs_per_chunk * vec_dim_);

    load_next_chunk();
}

bool BinFileDatasetProvider::load_next_chunk()
{
    if (file_.eof())
        return false;

    file_.read(reinterpret_cast<char *>(buffer_.data()), buffer_.size() * sizeof(float));

    size_t extracted_bytes = file_.gcount();

    if (extracted_bytes == 0)
        return false;

    if (extracted_bytes % sizeof(float) != 0)
        throw std::runtime_error("File \"" + filepath_ +
                                 "\" contains an invalid number of bytes (not "
                                 "divisble by size of \"float\")");

    size_t extracted_floats = extracted_bytes / sizeof(float);

    if (extracted_floats % vec_dim_ != 0)
        throw std::runtime_error("File \"" + filepath_ +
                                 "\" contains an invalid number of floats (not "
                                 "divisble by dimension of data vectors)");

    size_t extracted_vectors = extracted_floats / vec_dim_;

    current_vec_idx_ = 0;
    current_vec_count_ = extracted_vectors;

    return true;
}

std::optional<std::span<const float>> BinFileDatasetProvider::next_vec()
{
    if (current_vec_idx_ >= current_vec_count_)
        if (!load_next_chunk())
            return std::nullopt;

    size_t offset = current_vec_idx_++ * vec_dim_;
    return std::span<const float>(&buffer_[offset], vec_dim_);
}

void BinFileDatasetProvider::reset()
{
    file_.clear();
    file_.seekg(0, std::ios::beg);

    if (!load_next_chunk())
        throw std::runtime_error("Cannot reset. Failed to load data chunk from \"" + filepath_ + "\"");
}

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
        feature_quant_infos.push_back(
            SampleSumQuantizationInfoPolicy::calculate_quantization_info({ .min_value = 0, .max_value = 255, .bits_precision = 35 }, 10000, num_hosts)
        );

    QuantizationInfo counts_quant_info = SampleSumQuantizationInfoPolicy::calculate_quantization_info({ .min_value = 0, .max_value = 10000, .bits_precision = 32 }, 10000, num_hosts);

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
        feature_quant_infos.push_back(
            SampleSumQuantizationInfoPolicy::calculate_quantization_info({ .min_value = 0, .max_value = 255, .bits_precision = 35 }, 15000, num_hosts)
        );

    QuantizationInfo counts_quant_info = SampleSumQuantizationInfoPolicy::calculate_quantization_info({ .min_value = 0, .max_value = 5000, .bits_precision = 32 }, 15000, num_hosts);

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
            .feature_info = { .min_value = 0, .max_value = 255 * 10000, .bits_precision = 32 },
            .num_hosts = num_hosts,
            .quantized_max = 500000000
        });

    QuantizationInfo counts_quant_info {
        .offset = 0,
        .scale = 1,
        .feature_info = { .min_value = 0, .max_value = 10000, .bits_precision = 32 },
        .num_hosts = num_hosts,
        .quantized_max = 500000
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
