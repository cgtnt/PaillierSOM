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
    auto pub_key = file::load_paillier_pub_key("aux/pub_key.txt");

    size_t x_dim = 10;
    size_t y_dim = 10;
    size_t vec_dim = 3;

    size_t num_hosts = 1;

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

    std::vector<std::unique_ptr<DataHostProxy>> data_hosts;
    for (size_t i = 0; i < num_hosts; ++i)
        data_hosts.push_back(std::make_unique<HTTPSDataHostProxy>(
            "https://localhost:8443",
            "/home/cgtnt/src/cuni/pailliersom/aux/client-cert.pem",
            "/home/cgtnt/src/cuni/pailliersom/aux/client-key.pem",
            "/home/cgtnt/src/cuni/pailliersom/aux/server-cert.pem"
        ));

    CoordinatorManager<InOrderUpdatePackingStrategy, AffineQuantizationStrategy, ModelTrainer> coordinator(
        std::move(data_hosts),
        pub_key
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
