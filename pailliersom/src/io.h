#ifndef IO_H_
#define IO_H_

#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "yaml-cpp/yaml.h"

#include "som/paillier_util.h"

#include "configs.h"

using json = nlohmann::json;

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Paillier::PublicKey, modulus, modulus_squared, generator);
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Paillier::PrivateKey, lcm, mul_inv);

#define YAML_FIELD(out, field) out.field = node[#field].as<decltype(out.field)>()

namespace YAML
{
template<>
struct convert<CoordinatorConfig> {
    static bool decode(const Node& node, CoordinatorConfig& out) {
        YAML_FIELD(out, identity_config);
        YAML_FIELD(out, feature_configs);
        YAML_FIELD(out, training_config);
        YAML_FIELD(out, output_path);
        YAML_FIELD(out, data_host_gateway_configs);

        return true;
    }
};

template<>
struct convert<DataHostConfig> {
    static bool decode(const Node& node, DataHostConfig& out) {
        YAML_FIELD(out, data_path);
        YAML_FIELD(out, listening_port);
        YAML_FIELD(out, mutual_coordinator_config);

        return true;
    }
};

template<>
struct convert<MutualTLSConfig> {
    static bool decode(const Node& node, MutualTLSConfig& out) {
        YAML_FIELD(out, identity_config);
        YAML_FIELD(out, peer_certificate_path);

        return true;
    }
};

template<>
struct convert<TLSIdentityConfig> {
    static bool decode(const Node& node, TLSIdentityConfig& out) {
        YAML_FIELD(out, certificate_path);
        YAML_FIELD(out, key_path);

        return true;
    }
};

// TODO: validate bits_precision: must hold that: bits_precision + padding_bits
// <= 64

template<>
struct convert<FeatureConfig> {
    static bool decode(const Node& node, FeatureConfig& out) {
        YAML_FIELD(out, max_value);
        YAML_FIELD(out, min_value);
        YAML_FIELD(out, bits_precision);

        return true;
    }
};

template<>
struct convert<TrainingConfig> {
    static bool decode(const Node& node, TrainingConfig& out) {
        YAML_FIELD(out, som_config);
        YAML_FIELD(out, nbhd_radii);
        YAML_FIELD(out, max_training_samples);

        return true;
    }
};

template<>
struct convert<SOMConfig> {
    static bool decode(const Node& node, SOMConfig& out) {
        YAML_FIELD(out, x_dim);
        YAML_FIELD(out, y_dim);
        YAML_FIELD(out, vec_dim);

        return true;
    }
};

template<>
struct convert<DataHostGatewayConfig> {
    static bool decode(const Node& node, DataHostGatewayConfig& out) {
        YAML_FIELD(out, peer_certificate_path);
        YAML_FIELD(out, address);

        return true;
    }
};

}

namespace file
{
std::ifstream open_read(std::string_view filepath);
std::ofstream open_write(std::string_view filepath);

Paillier::PublicKey load_paillier_pub_key(std::string_view filename);
Paillier::PrivateKey load_paillier_priv_key(std::string_view filename);

void store_paillier_pub_key(std::string_view filename, const Paillier::PublicKey &key);
void store_paillier_priv_key(std::string_view filename, const Paillier::PrivateKey &key);

CoordinatorConfig load_coordinator_config(std::string_view filename);
DataHostConfig load_data_host_config(std::string_view filename);

void store_model(std::string_view filename, MatrixView<float> model);

}; // namespace file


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

#endif
