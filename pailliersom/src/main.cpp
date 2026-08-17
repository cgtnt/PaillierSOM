#include "som/federated_som.h"

#include "https_networking.h"
#include "io.h"

#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <memory>

void temp_export_csv(const std::string& filepath, MatrixView<float> model) {
    std::ofstream output(filepath);
    for (size_t x = 0; x < model.get_x_dim(); ++x) {
        for (size_t y = 0; y < model.get_y_dim(); ++y) {
            auto vec = model.get_vec(x, y);
            for (size_t i = 0; i < vec.size(); ++i)
                output << vec[i] << ((i + 1) % vec.size() == 0 ? "\n" : ",");
        }
    }
}

int main() {
    // auto keypair = Paillier::generate_keypair();
    // file::store_paillier_priv_key("aux/priv_key.txt", keypair.priv_key);
    // file::store_paillier_pub_key("aux/pub_key.txt", keypair.pub_key);

    auto pub_key = file::load_paillier_pub_key("aux/pub_key.txt");
    auto priv_key = file::load_paillier_priv_key("aux/priv_key.txt");

    Paillier::KeyPair keypair{ .pub_key = std::move(pub_key), .priv_key = std::move(priv_key) };

    size_t x_dim = 10;
    size_t y_dim = 10;
    size_t vec_dim = 3;

    size_t num_hosts = 1;

    std::string data_path = "data/rgb_10k.bin";
    std::string out_path = "model.csv";

    std::vector<QuantizationInfo> feature_quant_infos;
    for (size_t i = 0; i < vec_dim; ++i)
        feature_quant_infos.push_back({
            .offset = 0,
            .scale = 0.01,
            .feature_info = { .min_value = 0, .max_value = 255, .bits_precision = 40 },
            .num_hosts = num_hosts
        });

    QuantizationInfo counts_quant_info {
        .offset = 0,
        .scale = 1,
        .feature_info = { .min_value = 0, .max_value = 10000, .bits_precision = 40 },
        .num_hosts = num_hosts
    };

    // HTTPSDataHostProxy host("https://localhost:8443", "aux/client_cert.pem", "aux/client_key.pem");
    // host.initialize_job(x_dim, y_dim, vec_dim, num_hosts, feature_quant_infos, counts_quant_info);

    // std::vector<std::unique_ptr<DataHostProxy>> data_hosts;
    // for (size_t i = 0; i < num_hosts; ++i)
    //     data_hosts.push_back(std::make_unique<DataHostLocalEmulator>(
    //         std::make_unique<DataHostManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer, BinFileDatasetProvider>>(keypair),
    //         data_path
    //     ));

    std::vector<std::unique_ptr<DataHostProxy>> data_hosts;
    for (size_t i = 0; i < num_hosts; ++i)
        data_hosts.push_back(std::make_unique<HTTPSDataHostProxy>(
            "https://localhost:8443", "aux/client-cert.pem", "aux/client-key.pem", "aux/server-cert.pem"
        ));

    CoordinatorManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer> coordinator(
        std::move(data_hosts),
        keypair.pub_key
    );

    std::vector<float> nbhd_radii = { 5, 4, 3, 2, 1 };

    std::vector<float> model_result = coordinator.train(
        x_dim, y_dim, vec_dim,
        nbhd_radii,
        feature_quant_infos,
        counts_quant_info
    );

    temp_export_csv(out_path, MatrixView<float>(x_dim, y_dim, vec_dim, model_result));

    return 0;
}
