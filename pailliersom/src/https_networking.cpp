#include "https_networking.h"

#include "nlohmann/json.hpp"


using json = nlohmann::json;

// for serialization/deserialization
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(QuantizationInfo, offset, scale, feature_info, num_hosts);
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(FeatureInfo, min_value, max_value, bits_precision);


HTTPSDataHost::HTTPSDataHost(std::string_view host_port, std::string_view client_cert_path, std::string_view client_key_path)
: http_client_(std::string(host_port), std::string(client_cert_path), std::string(client_key_path)) {
     // TODO: any client settings here
    http_client_.set_keep_alive(true);
};

std::pair<RequestStatus, std::string> HTTPSDataHost::post_cbor_with_retry(const std::string& route, std::span<uint8_t> body, const httplib::Headers& headers) {
    std::string res_body;

    RequestStatus status = request_util::retry(
        [&](){
            auto res = http_client_.Post(
                route,
                headers,
                reinterpret_cast<char*>(body.data()),
                body.size(),
                BINARY_JSON_CONTENT_TYPE
            );

            if (res) {
                res_body = res->body;
                return request_util::translate_http_code(res->status);
            } else 
                throw std::runtime_error(std::format("POST {} - Network error: {}", route, httplib::to_string(res.error())));
        },
        std::chrono::milliseconds(RETRY_NET_ERR_DELAY_MS),
        RETRY_NET_ERR_MAX_TRIES
    );

    return std::pair<RequestStatus, std::string>(status, std::move(res_body));
}

RequestStatus HTTPSDataHost::initialize_job(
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

    // serialize
    std::vector<std::uint8_t> serialized = json::to_cbor(obj);

    // send over network
    std::string route = std::string("/") + JOB_ROUTE;
    auto&& [status, _] = post_cbor_with_retry(route, serialized, httplib::Headers{});
    return status;
}

RequestStatus HTTPSDataHost::start_epoch(std::span<const float> model, float nbhd_radius) {
    json obj;

    obj["model"] = model;
    obj["nbhd_radius"] = nbhd_radius;

    // serialize
    std::vector<std::uint8_t> serialized = json::to_cbor(obj);

    // send over network
    std::string route = std::string("/") + EPOCH_ROUTE;
    auto&& [status, _] = post_cbor_with_retry(route, serialized, httplib::Headers{});
    return status;
}

RequestStatus HTTPSDataHost::fetch_and_accumulate_updates(EncryptedUpdateAccumulator& accumulator, const Paillier::HomomorphicEvaluator& evaluator) {
 
}

RequestStatus HTTPSDataHost::start_decryption(std::span<const uint8_t> ciphertext) {
    json obj;

    obj["ciphertext"] = ciphertext;

    // serialize
    std::vector<std::uint8_t> serialized = json::to_cbor(obj);

    // send over network
    std::string route = std::string("/") + DECRYPTION_ROUTE;
    auto&& [status, _] = post_cbor_with_retry(route, serialized, httplib::Headers{});
    return status;
}

RequestStatus HTTPSDataHost::fetch_decrypted(std::span<uint8_t> out) {

}
