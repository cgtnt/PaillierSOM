#ifndef HTTPS_NETWORKING_H_
#define HTTPS_NETWORKING_H_

#include "som/federated_som.h"
#include "httplib.h"

constexpr char JOB_ROUTE[] = "job";
constexpr char EPOCH_ROUTE[] = "epoch";
constexpr char DECRYPTION_ROUTE[] = "decrypt";

constexpr size_t RETRY_NET_ERR_DELAY_MS = 500;
constexpr size_t RETRY_NET_ERR_MAX_TRIES = 3;

constexpr char BINARY_JSON_CONTENT_TYPE[] = "application/cbor";


class HTTPSDataHost : public DataHost {
private:
    httplib::Client http_client_;

    std::pair<RequestStatus, std::string> post_cbor_with_retry(const std::string& route, std::span<uint8_t> body, const httplib::Headers& headers);

public:
    HTTPSDataHost(std::string_view scheme_host_port, std::string_view client_cert_path, std::string_view client_key_path);

    RequestStatus initialize_job(
        size_t x_dim, size_t y_dim, size_t vec_dim,
        size_t num_aggregations, 
        const std::vector<QuantizationInfo>& feature_quant_infos,
        const QuantizationInfo& counts_quant_info
    ) override;

    RequestStatus start_epoch(std::span<const float> model, float nbhd_radius) override;   
    RequestStatus fetch_and_accumulate_updates(EncryptedUpdateAccumulator& accumulator, const Paillier::HomomorphicEvaluator& evaluator) override;

    RequestStatus start_decryption(std::span<const uint8_t> ciphertext) override;
    RequestStatus fetch_decrypted(std::span<uint8_t> out) override;
};




#endif
