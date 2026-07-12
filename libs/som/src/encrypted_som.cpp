#include "../include/som/encrypted_som.h"

Model::Model(size_t x_d, size_t y_d, size_t vec_d) : x_dim_(x_d), y_dim_(y_d), vec_dim_(vec_d) {
    centroids_flat.resize(x_dim_ * y_dim_ * vec_dim_, 0);
};

const Model& ModelHandler::initialize_model() {
    // TODO: use strategy pattern here either with template parameter or std::function? then we can swap out initialization methods easily (see wiki)
    return get_model();
};
