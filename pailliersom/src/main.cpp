#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "https_networking.h"
#include "io.h"
#include "logging.h"
#include "som/coordinator.h"

#include <format>

constexpr int ERROR_EXIT_CODE = 1;

constexpr char USAGE_MSG[] = "[app_mode] [options...]";

constexpr char HOST_MODE_OPT[] = "host";
constexpr char COORDINATOR_MODE_OPT[] = "coordinator";

void run_host_mode(std::span<const std::string> opts)
{
    // TODO: validate config

    // TODO: implement actual option parsing here instead of assuming first thing is config file path
    auto config = file::load_data_host_config(opts[0]);

    // TODO: replace the hardcoded key loading by the distributed key generation once implemented
    auto pub_key = file::load_paillier_pub_key("aux/pub_key.txt");
    auto priv_key = file::load_paillier_priv_key("aux/priv_key.txt");
    Paillier::KeyPair keypair{ .pub_key = std::move(pub_key), .priv_key = std::move(priv_key) };

    HTTPSDataHost host(
        config.mutual_coordinator_config,
        keypair,
        config.data_path
    );

    logging::info(std::format("Listening on port <{}>", config.listening_port));
    host.listen(config.listening_port);
}

void run_coordinator_mode(std::span<const std::string> opts)
{
    // TODO: validate config
    // TODO: validate bits_precision: must hold that: bits_precision + padding_bits
    // <= 64

    // TODO: implement actual option parsing here instead of assuming first thing is config file path
    auto config = file::load_coordinator_config(opts[0]);

    const auto& som_config = config.training_config.som_config;

    // TODO: delete and replace with distributed key generation when implemented
    auto pub_key = file::load_paillier_pub_key("aux/pub_key.txt");

    size_t num_hosts = config.data_host_gateway_configs.size();
    logging::debug(std::format("Loaded <{}> data host gateway configurations", num_hosts));

    std::vector<QuantizationInfo> feature_quant_infos;
    logging::debug(std::format("Loaded <{}> feature configurations", config.feature_configs.size()));
    for (auto&& feature_config : config.feature_configs)
    {
        FeatureInfo feature_info = {
            .min_value = feature_config.min_value,
            .max_value = feature_config.max_value,
            .bits_precision = feature_config.bits_precision
        };

        feature_quant_infos.emplace_back(SampleSumQuantizationInfoPolicy::calculate_quantization_info(feature_info, config.training_config.max_training_samples, num_hosts));
    }

    logging::debug(std::format("Training with max <{}> samples", config.training_config.max_training_samples));
    QuantizationInfo counts_quant_info {
        .offset = 0,
        .scale = 1,
        .feature_info = { .min_value = 0, .max_value = config.training_config.max_training_samples, .bits_precision = 40 }, //TODO: do something about hardcoded bit precision>
        .num_hosts = num_hosts
    };

    std::vector<std::unique_ptr<DataHostGateway>> data_hosts;
    for (auto&& gateway_config : config.data_host_gateway_configs)
    {
        data_hosts.push_back(std::make_unique<HTTPSDataHostGateway>(
            gateway_config.address,
            config.identity_config,
            gateway_config.peer_certificate_path
            ));
    }

    CoordinatorManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy> coordinator(
        std::move(data_hosts),
        pub_key
    );

    logging::info(std::format("Starting <{}x{}> SOM training with <{}> epochs, datasets have vector dimension <{}>", som_config.x_dim, som_config.y_dim, config.training_config.nbhd_radii.size(), som_config.vec_dim));
    std::vector<float> model_result = coordinator.train(
        som_config.x_dim,
        som_config.y_dim,
        som_config.vec_dim,
        config.training_config.nbhd_radii,
        feature_quant_infos,
        counts_quant_info
    );

    file::store_model(config.output_path, MatrixView<float>(som_config.x_dim, som_config.y_dim, som_config.vec_dim, model_result));
}

int main(int argc, char *argv[])
{
    const std::vector<std::string> args(argv, argv + argc);

    if (argc < 2)
    {
        logging::error(std::format("Application mode not specified. Usage: ./{} {} \n "
                                   "Valid modes are: \n"
                                   "{} \n"
                                   "{} \n"
                                   "",
                                   args[0], USAGE_MSG, HOST_MODE_OPT, COORDINATOR_MODE_OPT));
        return ERROR_EXIT_CODE;
    }

    const auto& mode = args[1];
    auto options = std::span(args).subspan(2);

    try
    {
        if (mode == HOST_MODE_OPT)
            run_host_mode(options);
        else if (mode == COORDINATOR_MODE_OPT)
            run_coordinator_mode(options);
        else
            throw std::runtime_error(std::format("Invalid application mode: {}", mode));
    }
    catch (const std::runtime_error& err)
    {
        logging::error(err.what());
        return ERROR_EXIT_CODE;
    }
}

// class LocalEmulatorDataHostGateway : public DataHostGateway
// {
//   private:
//     using Manager =
//         DataHostManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy, BinFileDatasetProvider>;
//
//     std::unique_ptr<Manager> host_manager_;
//     std::string data_filepath_;
//
//   public:
//     LocalEmulatorDataHostGateway(std::unique_ptr<Manager> &&host_manager, std::string_view data_filepath)
//         : host_manager_(std::move(host_manager)), data_filepath_(data_filepath){};
//
//     RequestStatus initialize_job(size_t x_dim, size_t y_dim, size_t vec_dim, size_t num_aggregations,
//                                  const std::vector<QuantizationInfo> &feature_quant_infos,
//                                  const QuantizationInfo &counts_quant_info) override
//     {
//         host_manager_->initialize_job(x_dim, y_dim, vec_dim, num_aggregations, feature_quant_infos, counts_quant_info,
//                                       std::make_unique<BinFileDatasetProvider>(vec_dim, data_filepath_));
//
//         return RequestStatus::SUCCESS;
//     }
//
//     RequestStatus start_epoch(std::span<const float> model, float nbhd_radius) override
//     {
//         host_manager_->start_epoch<EuclideanSquaredDistance>(model, nbhd_radius);
//         return RequestStatus::SUCCESS;
//     }
//     RequestStatus fetch_and_accumulate_updates(EncryptedUpdateAccumulator &accumulator,
//                                                const Paillier::HomomorphicEvaluator &evaluator) override
//     {
//         auto res = host_manager_->get_enc_updates();
//
//         if (std::holds_alternative<WorkerStatus>(res))
//         {
//             std::cout << "Update not ready yet" << std::endl;
//             return RequestStatus::FAILED_IN_PROGRESS;
//         }
//
//         auto updates = std::get<std::vector<uint8_t>>(res);
//
//         for (size_t block_idx = 0; block_idx < accumulator.size(); ++block_idx)
//         {
//             std::span<uint8_t, Paillier::cipher_bytes> block(&updates[block_idx * Paillier::cipher_bytes],
//                                                              Paillier::cipher_bytes);
//             accumulator.add_block(block_idx, block, evaluator);
//         }
//
//         return RequestStatus::SUCCESS;
//     }
//
//     RequestStatus start_decryption(std::span<const uint8_t> ciphertext) override
//     {
//         host_manager_->start_decryption(ciphertext);
//         return RequestStatus::SUCCESS;
//     }
//     RequestStatus fetch_decrypted(std::span<uint8_t> out) override
//     {
//         auto res = host_manager_->get_decrypted();
//
//         if (std::holds_alternative<WorkerStatus>(res))
//         {
//             std::cout << "Decryption not ready yet" << std::endl;
//             return RequestStatus::FAILED_IN_PROGRESS;
//         }
//
//         auto plain = std::get<std::vector<uint8_t>>(res);
//         std::memcpy(out.data(), plain.data(), plain.size());
//         return RequestStatus::SUCCESS;
//     }
// };

// int main()
// {
//     // auto keypair = Paillier::generate_keypair();
//     // file::store_paillier_priv_key("aux/priv_key.txt", keypair.priv_key);
//     // file::store_paillier_pub_key("aux/pub_key.txt", keypair.pub_key);
//
//     auto pub_key = file::load_paillier_pub_key("aux/pub_key.txt");
//     auto priv_key = file::load_paillier_priv_key("aux/priv_key.txt");
//
//     Paillier::KeyPair keypair{.pub_key = std::move(pub_key), .priv_key = std::move(priv_key)};
//
//     size_t x_dim = 10;
//     size_t y_dim = 10;
//     size_t vec_dim = 3;
//
//     size_t num_hosts = 1;
//
//     std::string data_path = "test/data/rgb_10k.bin";
//     std::string out_path = "model.csv";
//
//     std::vector<QuantizationInfo> feature_quant_infos;
//     for (size_t i = 0; i < vec_dim; ++i)
//         // (max individual value * num datapoints) / scale + offset should be
//         // between 0 and (2^bits_precision - 1) (including both sides)
//         feature_quant_infos.push_back({.offset = 0,
//                                        .scale = 0.01,
//                                        .feature_info = {.min_value = 0, .max_value = 255, .bits_precision = 40},
//                                        .num_hosts = num_hosts});
//
//     QuantizationInfo counts_quant_info{.offset = 0,
//                                        .scale = 1,
//                                        .feature_info = {.min_value = 0, .max_value = 10000, .bits_precision = 40},
//                                        .num_hosts = num_hosts};
//
//     std::vector<std::unique_ptr<DataHostGateway>> data_hosts;
//     for (size_t i = 0; i < num_hosts; ++i)
//         data_hosts.push_back(std::make_unique<LocalEmulatorDataHostGateway>(
//             std::make_unique<DataHostManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy,
//                                              BinFileDatasetProvider>>(keypair),
//             data_path));
//
//     // std::vector<std::unique_ptr<DataHostProxy>> data_hosts;
//     // for (size_t i = 0; i < num_hosts; ++i)
//     //     data_hosts.push_back(std::make_unique<HTTPSDataHostProxy>(
//     //         "https://localhost:8443", "aux/client-cert.pem",
//     //         "aux/client-key.pem", "aux/server-cert.pem"
//     //     ));
//
//     CoordinatorManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy> coordinator(
//         std::move(data_hosts), keypair.pub_key);
//
//     std::vector<float> nbhd_radii = {5, 4, 3, 2, 1};
//
//     std::vector<float> model_result =
//         coordinator.train(x_dim, y_dim, vec_dim, nbhd_radii, feature_quant_infos, counts_quant_info);
//
//     file::store_model(out_path, MatrixView<float>(x_dim, y_dim, vec_dim, model_result));
//
//     return 0;
// }