#include <gtest/gtest.h>

#include "paillier/paillier.h"
#include "som/coordinator.h"
#include "som/data_host.h"
#include "io/io_utils.h"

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

TEST (PaillierCryptosystemTests, EncRoundTrip) {
    auto keypair = Paillier::generate_keypair();

    Paillier::Encryptor encryptor(keypair.pub_key);
    Paillier::Decryptor decryptor(keypair);

    std::array<uint8_t, Paillier::plain_bytes> block_1{};
    block_1[0] = 1;
    block_1[1] = 255;
    auto enc_block_1 = encryptor.encrypt(block_1);

    auto dec_block_1 = decryptor.decrypt(enc_block_1);

    EXPECT_EQ(dec_block_1, block_1);
}

TEST (PaillierCryptosystemTests, AdditionOfEncs) {
    auto keypair = Paillier::generate_keypair();

    Paillier::Encryptor encryptor(keypair.pub_key);
    Paillier::HomomorphicEvaluator evaluator(keypair.pub_key);
    Paillier::Decryptor decryptor(keypair);

    std::array<uint8_t, Paillier::plain_bytes> block_1{};
    block_1[0] = 1;
    block_1[1] = 255;
    auto enc_block_1 = encryptor.encrypt(block_1);

    std::array<uint8_t, Paillier::plain_bytes> block_2{};
    block_2[1] = 1;
    auto enc_block_2 = encryptor.encrypt(block_2);
    
    auto enc_res = evaluator.add(enc_block_1, enc_block_2);

    std::array<uint8_t, Paillier::plain_bytes> expected_res{};
    expected_res[0] = 1;
    expected_res[2] = 1;

    auto dec_res = decryptor.decrypt(enc_res);

    EXPECT_EQ(dec_res, expected_res);
}

TEST (PaillierCryptosystemTests, AdditionToPlain) {
    auto keypair = Paillier::generate_keypair();

    Paillier::Encryptor encryptor(keypair.pub_key);
    Paillier::HomomorphicEvaluator evaluator(keypair.pub_key);
    Paillier::Decryptor decryptor(keypair);

    std::array<uint8_t, Paillier::plain_bytes> block_1{};
    block_1[0] = 1;
    block_1[1] = 255;

    std::array<uint8_t, Paillier::plain_bytes> block_2{};
    block_2[1] = 1;
    auto enc_block_2 = encryptor.encrypt(block_2);
    
    auto enc_res = evaluator.add_plain(enc_block_2, block_1);

    std::array<uint8_t, Paillier::plain_bytes> expected_res{};
    expected_res[0] = 1;
    expected_res[2] = 1;

    auto dec_res = decryptor.decrypt(enc_res);

    EXPECT_EQ(dec_res, expected_res);
}


TEST(PaillierBitPackingTests, RoundTripCrossBlock) {
    std::vector<uint64_t> values_to_pack(500, 0x0000000000014077);
    size_t bits_to_pack = 17;

    std::vector<uint8_t> packed(Paillier::plain_bytes * 5, 0);

    PaillierBitPacker packer(packed, PAILLIER_PACKING_BITS_PER_BLOCK);

    for (auto&& val : values_to_pack)
        packer.pack_next(val, bits_to_pack);

    std::vector<uint64_t> values_unpacked;
    values_unpacked.reserve(values_to_pack.size());

    PaillierBitUnpacker unpacker(packed, PAILLIER_PACKING_BITS_PER_BLOCK);

    for (size_t i = 0; i < values_to_pack.size(); ++i)
        values_unpacked.push_back(unpacker.unpack_next(bits_to_pack));

    EXPECT_EQ(values_to_pack, values_unpacked);
}


TEST(AffineQuantizationStrategy, Quantization) {
    constexpr FeatureInfo f_info_shared = {5, 5, 15};
    constexpr size_t num_hosts_shared = 1;
    
    // offset
    float val_1 = -5;
    QuantizationInfo q_info_1{ 
        .offset = 5,
        .scale = 1,
        .feature_info = f_info_shared,
        .num_hosts = num_hosts_shared
    };

    uint64_t q_1 = AffineQuantizationStrategy::quantize(val_1, q_info_1);
    EXPECT_EQ(q_1, 0);

    // offset to positive val and preserve precision
    float val_2 = -4.2869;
    QuantizationInfo q_info_2{ 
        .offset = 5 / 0.0001,
        .scale = 0.0001,
        .feature_info = f_info_shared,
        .num_hosts = num_hosts_shared
    };

    uint64_t q_2 = AffineQuantizationStrategy::quantize(val_2, q_info_2);
    EXPECT_EQ(q_2, 7131);
    
    // clamp to max
    float val_3 = 2000;
    QuantizationInfo q_info_3{ 
        .offset = 0,
        .scale = 1,
        .feature_info = FeatureInfo{ .min_value = 5, .max_value = 15, .bits_precision = 8 },
        .num_hosts = num_hosts_shared
    };

    uint64_t q_3 = AffineQuantizationStrategy::quantize(val_3, q_info_3);
    EXPECT_EQ(q_3, 255);

    // clamp to min
    float val_4 = -35;
    QuantizationInfo q_info_4{ 
        .offset = 34,
        .scale = 1,
        .feature_info = FeatureInfo{ .min_value = 5, .max_value = 15, .bits_precision = 8 },
        .num_hosts = num_hosts_shared
    };

    uint64_t q_4 = AffineQuantizationStrategy::quantize(val_4, q_info_4);
    EXPECT_EQ(q_4, 0);
}

TEST(AffineQuantizationStrategy, Dequantization) {
    constexpr FeatureInfo f_info_shared = {5, 5, 15};
    constexpr size_t num_hosts_shared = 1;
    
    uint64_t val_1 = 0;
    QuantizationInfo q_info_1{ 
        .offset = 5,
        .scale = 1,
        .feature_info = f_info_shared,
        .num_hosts = num_hosts_shared
    };

    float deq_1 = AffineQuantizationStrategy::dequantize(val_1, q_info_1);
    EXPECT_EQ(deq_1, -5);

    uint64_t val_2 = 7131;
    QuantizationInfo q_info_2{ 
        .offset = 5 / 0.0001,
        .scale = 0.0001,
        .feature_info = f_info_shared,
        .num_hosts = num_hosts_shared
    };

    float deq_2 = AffineQuantizationStrategy::dequantize(val_2, q_info_2);
    EXPECT_FLOAT_EQ(deq_2, -4.2869);
    
    uint64_t val_3 = 255;
    QuantizationInfo q_info_3{ 
        .offset = 0,
        .scale = 1,
        .feature_info = FeatureInfo{ .min_value = 5, .max_value = 15, .bits_precision = 8 },
        .num_hosts = num_hosts_shared
    };

    float deq_3 = AffineQuantizationStrategy::dequantize(val_3, q_info_3);
    EXPECT_EQ(deq_3, 255);

    uint64_t val_4 = 0;
    QuantizationInfo q_info_4{ 
        .offset = 34,
        .scale = 1,
        .feature_info = FeatureInfo{ .min_value = 5, .max_value = 15, .bits_precision = 8 },
        .num_hosts = num_hosts_shared
    };

    float deq_4 = AffineQuantizationStrategy::dequantize(val_4, q_info_4);
    EXPECT_EQ(deq_4, -34);

    // dequantization of value which was added to another quantized val
    
    uint64_t val_5 = 2 * 7131;
    QuantizationInfo q_info_5{ 
        .offset = 5 / 0.0001,
        .scale = 0.0001,
        .feature_info = f_info_shared,
        .num_hosts = 2 
    };

    float deq_5 = AffineQuantizationStrategy::dequantize(val_5, q_info_5);
    EXPECT_FLOAT_EQ(deq_5, 2 * -4.2869);
}


TEST(InOrderUpdatePackingStrategyTests, CalculatesNumBlocksCorrectly) {
    std::vector<QuantizationInfo> feature_quant_infos;

    feature_quant_infos.push_back(
        QuantizationInfo{ 5, 5, FeatureInfo{1, 2, 15}, 5 }
    );

    feature_quant_infos.push_back(
        QuantizationInfo{ 5, 5, FeatureInfo{1, 2, 17}, 5 }
    );

    feature_quant_infos.push_back(
        QuantizationInfo{ 5, 5, FeatureInfo{1, 2, 22}, 5 }
    );

    feature_quant_infos.push_back(
        QuantizationInfo{ 5, 5, FeatureInfo{1, 2, 29}, 5 }
    );

    QuantizationInfo counts_quant_info{ 5, 5, FeatureInfo{1, 2, 20}, 5 };

    size_t padding_bits = 20;
    size_t num_centroids = 25;

    size_t num_blocks = InOrderUpdatePackingStrategy::calculate_num_blocks(
        feature_quant_infos, 
        counts_quant_info, 
        padding_bits,
        PAILLIER_PACKING_BITS_PER_BLOCK,
        num_centroids
    );

    EXPECT_EQ(num_blocks, 2);
}

TEST(InOrderUpdatePackingStrategyTests, RoundTrip) {
    ModelUpdate update;
    update.sums = std::vector<float>{ 1.51250, 5.1459, 32.56326, 2.3534, 3.5291, 7.4256 };
    update.counts = std::vector<float>{ 2, 3 };

    std::vector<QuantizationInfo> feature_quant_infos;

    feature_quant_infos.push_back(
        QuantizationInfo{ 
            .offset = 5 / 0.0001,
            .scale = 0.0001,
            .feature_info = FeatureInfo{1, 1, 17},
            .num_hosts = 1 
        }
    );

    feature_quant_infos.push_back(
        QuantizationInfo{ 
            .offset = 5 / 0.0001,
            .scale = 0.0001,
            .feature_info = FeatureInfo{1, 1, 17},
            .num_hosts = 1 
        }
    );

    feature_quant_infos.push_back(
        QuantizationInfo{ 
            .offset = 5 / 0.00001,
            .scale = 0.00001,
            .feature_info = FeatureInfo{1, 1, 22},
            .num_hosts = 1 
        }
    );

    QuantizationInfo counts_quant_info{ 
        .offset = 5 / 0.0001,
        .scale = 0.0001,
        .feature_info = FeatureInfo{1, 1, 20},
        .num_hosts = 1 
    };

    size_t padding_bits = 20;
    size_t num_centroids = update.counts.size();

    size_t num_blocks = InOrderUpdatePackingStrategy::calculate_num_blocks(
        feature_quant_infos, 
        counts_quant_info, 
        padding_bits,
        PAILLIER_PACKING_BITS_PER_BLOCK,
        num_centroids
    );

    std::vector<uint8_t> blocks(Paillier::plain_bytes * num_blocks, 0);

    InOrderUpdatePackingStrategy::quantize_and_pack<AffineQuantizationStrategy>(
        update, 
        feature_quant_infos,
        counts_quant_info, 
        padding_bits,
        blocks
    );

    ModelUpdate update_out;
    update_out.sums = std::vector<float>(update.sums.size(), 0);
    update_out.counts = std::vector<float>(update.counts.size(), 0);

    InOrderUpdatePackingStrategy::unpack_and_dequantize<AffineQuantizationStrategy>(
        blocks, 
        feature_quant_infos,
        counts_quant_info, 
        padding_bits, 
        update_out
    );

    for (size_t i = 0; i < update.sums.size(); ++i) 
        EXPECT_FLOAT_EQ(update.sums[i], update_out.sums[i]);

    for (size_t i = 0; i < update.counts.size(); ++i) 
        EXPECT_FLOAT_EQ(update.counts[i], update_out.counts[i]);
}

TEST(EncryptedUpdateAccumulatorTests, Trivial) {
    auto keypair = Paillier::generate_keypair();
    Paillier::HomomorphicEvaluator evaluator(keypair.pub_key);
    Paillier::Encryptor encryptor(keypair.pub_key);
    Paillier::Decryptor decryptor(keypair);

    EncryptedUpdateAccumulator accumulator(2);

    std::array<uint8_t, Paillier::plain_bytes> block_1_1{};
    std::array<uint8_t, Paillier::plain_bytes> block_2_1{};

    block_1_1[0] = 1;
    block_2_1[0] = 255;

    std::array<uint8_t, Paillier::plain_bytes> block_1_2{};
    std::array<uint8_t, Paillier::plain_bytes> block_2_2{};

    block_1_2[0] = 1;
    block_2_2[0] = 1;

    auto enc_block_1_1 = encryptor.encrypt(block_1_1);
    auto enc_block_2_1 = encryptor.encrypt(block_2_1);
    auto enc_block_1_2 = encryptor.encrypt(block_1_2);
    auto enc_block_2_2 = encryptor.encrypt(block_2_2);

    accumulator.add_block(0, enc_block_1_1, evaluator);
    accumulator.add_block(0, enc_block_1_2, evaluator);
    accumulator.add_block(1, enc_block_2_1, evaluator);
    accumulator.add_block(1, enc_block_2_2, evaluator);

    auto res = accumulator.get_accumulator(); 
    
    std::array<uint8_t, Paillier::cipher_bytes> res_block_1_enc{};
    std::array<uint8_t, Paillier::cipher_bytes> res_block_2_enc{};

    std::memcpy(res_block_1_enc.data(), res.data(), Paillier::cipher_bytes);
    std::memcpy(res_block_2_enc.data(), res.data() + Paillier::cipher_bytes, Paillier::cipher_bytes);

    auto res_block_1 = decryptor.decrypt(res_block_1_enc);
    auto res_block_2 = decryptor.decrypt(res_block_2_enc);

    EXPECT_EQ(res_block_1[0], 2);

    EXPECT_EQ(res_block_2[0], 0);
    EXPECT_EQ(res_block_2[1], 1);
}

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
            .scale = 0.0001,
            .feature_info = { .min_value = 0, .max_value = 255, .bits_precision = 35 },
            .num_hosts = num_hosts
        });

    QuantizationInfo counts_quant_info {
        .offset = 0,
        .scale = 1,
        .feature_info = { .min_value = 0, .max_value = 10000, .bits_precision = 32 },
        .num_hosts = num_hosts
    };

    std::vector<std::unique_ptr<DataHostProxy>> data_hosts;
    for (size_t i = 0; i < num_hosts; ++i)
        data_hosts.push_back(std::make_unique<DataHostLocalEmulator>(
            std::make_unique<DataHostManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer, BinFileDatasetProvider>>(keypair),
            data_path
        ));

    CoordinatorManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer> coordinator(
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
            .scale = 0.0001,
            .feature_info = { .min_value = 0, .max_value = 255, .bits_precision = 40 },
            .num_hosts = num_hosts
        });

    QuantizationInfo counts_quant_info {
        .offset = 0,
        .scale = 1,
        .feature_info = { .min_value = 0, .max_value = 15000, .bits_precision = 32 },
        .num_hosts = num_hosts
    };

    std::vector<std::unique_ptr<DataHostProxy>> data_hosts;

    data_hosts.push_back(std::make_unique<DataHostLocalEmulator>(
        std::make_unique<DataHostManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer, BinFileDatasetProvider>>(keypair),
        data_path_1
    ));
    data_hosts.push_back(std::make_unique<DataHostLocalEmulator>(
        std::make_unique<DataHostManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer, BinFileDatasetProvider>>(keypair),
        data_path_2
    ));
    data_hosts.push_back(std::make_unique<DataHostLocalEmulator>(
        std::make_unique<DataHostManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer, BinFileDatasetProvider>>(keypair),
        data_path_3
    ));

    CoordinatorManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer> coordinator(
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

    std::vector<std::unique_ptr<DataHostProxy>> data_hosts;
    for (size_t i = 0; i < num_hosts; ++i)
        data_hosts.push_back(std::make_unique<DataHostLocalEmulator>(
            std::make_unique<DataHostManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer, BinFileDatasetProvider>>(keypair),
            data_path
        ));

    CoordinatorManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer> coordinator(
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
