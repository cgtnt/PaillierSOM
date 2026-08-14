#include "https_data_host.h"

#include "nlohmann/json.hpp"


using json = nlohmann::json;

// for serialization/deserialization
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(QuantizationInfo, offset, scale, feature_info, num_hosts);
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(FeatureInfo, min_value, max_value, bits_precision);


HTTPSDataHost::HTTPSDataHost(std::string_view host_port, std::string_view client_cert_path, std::string_view client_key_path)
: http_client_(std::string(host_port), std::string(client_cert_path), std::string(client_key_path)) {
     // TODO: any client settings here
};

void HTTPSDataHost::initialize_job(
    size_t x_dim, size_t y_dim, size_t vec_dim,
    size_t num_aggregations, 
    const std::vector<QuantizationInfo>& feature_quant_infos,
    const QuantizationInfo& counts_quant_info
) {
    // construct json payload
    json obj;

    obj["x_dim"] = x_dim;
    obj["y_dim"] = y_dim;
    obj["vec_dim"] = vec_dim;
    obj["num_aggregations"] = num_aggregations;

    obj["feature_quant_infos"] = feature_quant_infos;

    obj["counts_quant_info"] = counts_quant_info;

    // send over network

}

void HTTPSDataHost::start_epoch(std::span<const float> model, float nbhd_radius) {

}

void HTTPSDataHost::fetch_and_accumulate_updates(EncryptedUpdateAccumulator& accumulator, const Paillier::HomomorphicEvaluator& evaluator) {

}

void HTTPSDataHost::start_decryption(std::span<const uint8_t> ciphertext) {

}

void HTTPSDataHost::fetch_decrypted(std::span<uint8_t> out) {

}
