#include "paillier/paillier.h"

#include <vector>
#include <span>
#include <memory>

constexpr size_t PAILLIER_KEY_BITS = 4096;
using Paillier = PaillierAPI<PAILLIER_KEY_BITS>;

class Model {
private:
    size_t x_dim_, y_dim_, vec_dim_;
    std::vector<float> centroids_flat;

    inline size_t get_idx_(size_t x, size_t y) const {
        return x * y_dim_ * vec_dim_ + y * vec_dim_;
    }

public:
    Model(size_t x_d, size_t y_d, size_t vec_d);

    inline size_t get_x_dim() { return x_dim_; };
    inline size_t get_y_dim() { return y_dim_; };
    inline size_t get_vec_dim() { return vec_dim_; };

    inline std::span<const float> get_centroid_vec(size_t x, size_t y) const {
        return std::span<const float>(&centroids_flat[get_idx_(x, y)], vec_dim_);
    };

    inline std::span<float> get_centroid_vec(size_t x, size_t y) {
        return std::span<float>(&centroids_flat[get_idx_(x, y)], vec_dim_);
    }
};


class ModelHandler {
private:
    std::unique_ptr<Model> global_model_;

public:
    explicit ModelHandler(std::unique_ptr<Model> model);

    inline const Model& get_model() const {
        return *global_model_;
    }

    const Model& update_model(); // should take as arg decryped sums, counts
};

class CoordinatorManager {

};
