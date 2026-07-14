#include "paillier/paillier.h"

#include <vector>
#include <span>
#include <memory>
#include <cstdint>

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

    inline size_t get_x_dim() { return x_dim_; }
    inline size_t get_y_dim() { return y_dim_; }
    inline size_t get_vec_dim() { return vec_dim_; }

    inline std::span<const float> get_centroid_vec(size_t x, size_t y) const {
        return std::span<const float>(&centroids_flat[get_idx_(x, y)], vec_dim_);
    }

    inline std::span<float> get_centroid_vec(size_t x, size_t y) {
        return std::span<float>(&centroids_flat[get_idx_(x, y)], vec_dim_);
    }
};

class QuantizationInfo {
    float offset; 
    float scale;
};

class QuantizedModelAccumulator { // this is the intermediary object holding S_is and C_is 
    std::vector<uint8_t> sums_; 
    std::vector<uint8_t> counts_;
    // TODO: this should remain quantized, only convert hte model accmulator to floats at the end of the epoch before the global model update
    // sums, counts quantization info, bit length differs -> to be handled by handler -> treat these vecs as raw memory

    // these blocks should be alligned and treated in such a way to match paillier encrryption blocks that will be received 
    // actual interpretation of blocks (extracting features, access to specific bytes) to be done by packer/unpacker according to the QuantizationInfo array
    // this object is just a memory container
};

class ModelHandler {
private:
    std::unique_ptr<Model> global_model_;
    std::unique_ptr<std::vector<QuantizationInfo>> features_quantization_info_; // inject via constructor, maybe check that len matches num of cols in model
    // instad of injecting that ^ maybe just inject preconfigured packer/unpacker

public:
    explicit ModelHandler(std::unique_ptr<Model> model, std::unique_ptr<std::vector<QuantizationInfo>> features_quantization_info);

    inline Model& get_model() {
        return *global_model_;
    }

    inline const Model& get_model() const {
        return *global_model_;
    }

    Model& update_model(); // should take as arg decryped sums, counts ? maybe as two streams?
};

class CoordinatorManager {

};
