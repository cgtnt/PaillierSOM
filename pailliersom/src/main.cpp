#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "https_networking.h"
#include "io.h"
#include "som/coordinator.h"

// MOCKING
//

class DataHostLocalEmulator : public DataHostProxy
{
  private:
    using Manager =
        DataHostManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer, BinFileDatasetProvider>;

    std::unique_ptr<Manager> host_manager_;
    std::string data_filepath_;

  public:
    DataHostLocalEmulator(std::unique_ptr<Manager> &&host_manager, std::string_view data_filepath)
        : host_manager_(std::move(host_manager)), data_filepath_(data_filepath){};

    RequestStatus initialize_job(size_t x_dim, size_t y_dim, size_t vec_dim, size_t num_aggregations,
                                 const std::vector<QuantizationInfo> &feature_quant_infos,
                                 const QuantizationInfo &counts_quant_info) override
    {
        host_manager_->initialize_job(x_dim, y_dim, vec_dim, num_aggregations, feature_quant_infos, counts_quant_info,
                                      std::make_unique<BinFileDatasetProvider>(vec_dim, data_filepath_));

        return RequestStatus::SUCCESS;
    }

    RequestStatus start_epoch(std::span<const float> model, float nbhd_radius) override
    {
        host_manager_->start_epoch<EuclideanSquaredDistance>(model, nbhd_radius);
        return RequestStatus::SUCCESS;
    }
    RequestStatus fetch_and_accumulate_updates(EncryptedUpdateAccumulator &accumulator,
                                               const Paillier::HomomorphicEvaluator &evaluator) override
    {
        auto res = host_manager_->get_enc_updates();

        if (std::holds_alternative<WorkerStatus>(res))
        {
            std::cout << "Update not ready yet" << std::endl;
            return RequestStatus::FAILED_IN_PROGRESS;
        }

        auto updates = std::get<std::vector<uint8_t>>(res);

        for (size_t block_idx = 0; block_idx < accumulator.size(); ++block_idx)
        {
            std::span<uint8_t, Paillier::cipher_bytes> block(&updates[block_idx * Paillier::cipher_bytes],
                                                             Paillier::cipher_bytes);
            accumulator.add_block(block_idx, block, evaluator);
        }

        return RequestStatus::SUCCESS;
    }

    RequestStatus start_decryption(std::span<const uint8_t> ciphertext) override
    {
        host_manager_->start_decryption(ciphertext);
        return RequestStatus::SUCCESS;
    }
    RequestStatus fetch_decrypted(std::span<uint8_t> out) override
    {
        auto res = host_manager_->get_decrypted();

        if (std::holds_alternative<WorkerStatus>(res))
        {
            std::cout << "Decryption not ready yet" << std::endl;
            return RequestStatus::FAILED_IN_PROGRESS;
        }

        auto plain = std::get<std::vector<uint8_t>>(res);
        std::memcpy(out.data(), plain.data(), plain.size());
        return RequestStatus::SUCCESS;
    }
};

void temp_export_csv(const std::string &filepath, MatrixView<float> model)
{
    std::ofstream output(filepath);
    for (size_t x = 0; x < model.get_x_dim(); ++x)
    {
        for (size_t y = 0; y < model.get_y_dim(); ++y)
        {
            auto vec = model.get_vec(x, y);
            for (size_t i = 0; i < vec.size(); ++i)
                output << vec[i] << ((i + 1) % vec.size() == 0 ? "\n" : ",");
        }
    }
}

int main()
{
    // auto keypair = Paillier::generate_keypair();
    // file::store_paillier_priv_key("aux/priv_key.txt", keypair.priv_key);
    // file::store_paillier_pub_key("aux/pub_key.txt", keypair.pub_key);

    auto pub_key = file::load_paillier_pub_key("aux/pub_key.txt");
    auto priv_key = file::load_paillier_priv_key("aux/priv_key.txt");

    Paillier::KeyPair keypair{.pub_key = std::move(pub_key), .priv_key = std::move(priv_key)};

    size_t x_dim = 10;
    size_t y_dim = 10;
    size_t vec_dim = 3;

    size_t num_hosts = 1;

    std::string data_path = "test/data/rgb_10k.bin";
    std::string out_path = "model.csv";

    std::vector<QuantizationInfo> feature_quant_infos;
    for (size_t i = 0; i < vec_dim; ++i)
        // (max individual value * num datapoints) / scale + offset should be
        // between 0 and (2^bits_precision - 1) (including both sides)
        feature_quant_infos.push_back({.offset = 0,
                                       .scale = 0.01,
                                       .feature_info = {.min_value = 0, .max_value = 255, .bits_precision = 40},
                                       .num_hosts = num_hosts});

    QuantizationInfo counts_quant_info{.offset = 0,
                                       .scale = 1,
                                       .feature_info = {.min_value = 0, .max_value = 10000, .bits_precision = 40},
                                       .num_hosts = num_hosts};

    std::vector<std::unique_ptr<DataHostProxy>> data_hosts;
    for (size_t i = 0; i < num_hosts; ++i)
        data_hosts.push_back(std::make_unique<DataHostLocalEmulator>(
            std::make_unique<DataHostManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer,
                                             BinFileDatasetProvider>>(keypair),
            data_path));

    // std::vector<std::unique_ptr<DataHostProxy>> data_hosts;
    // for (size_t i = 0; i < num_hosts; ++i)
    //     data_hosts.push_back(std::make_unique<HTTPSDataHostProxy>(
    //         "https://localhost:8443", "aux/client-cert.pem",
    //         "aux/client-key.pem", "aux/server-cert.pem"
    //     ));

    CoordinatorManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer> coordinator(
        std::move(data_hosts), keypair.pub_key);

    std::vector<float> nbhd_radii = {5, 4, 3, 2, 1};

    std::vector<float> model_result =
        coordinator.train(x_dim, y_dim, vec_dim, nbhd_radii, feature_quant_infos, counts_quant_info);

    temp_export_csv(out_path, MatrixView<float>(x_dim, y_dim, vec_dim, model_result));

    return 0;
}
