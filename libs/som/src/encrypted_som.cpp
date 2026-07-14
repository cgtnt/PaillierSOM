#include "../include/som/encrypted_som.h"

Model::Model(size_t x_d, size_t y_d, size_t vec_d) : x_dim_(x_d), y_dim_(y_d), vec_dim_(vec_d) {
    centroids_flat.resize(x_dim_ * y_dim_ * vec_dim_, 0);
};

ModelHandler::ModelHandler(std::unique_ptr<Model> model, std::unique_ptr<std::vector<QuantizationInfo>> features_quantization_info)
    : global_model_(std::move(model)), features_quantization_info_(std::move(features_quantization_info)) {};


