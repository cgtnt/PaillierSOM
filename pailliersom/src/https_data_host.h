#ifndef HTTPS_DATA_HOST_H_
#define HTTPS_DATA_HOST_H_

#include "som/encrypted_som.h"
#include "httplib.h"

constexpr char JOB_ROUTE[] = "job";
constexpr char EPOCH_ROUTE[] = "epoch";
constexpr char DECRYPTION_ROUTE[] = "decrypt";

constexpr char BINARY_JSON_CONTENT_TYPE[] = "application/cbor";

class HTTPSDataHost : public DataHost {
private:
    httplib::Client http_client_;

public:
    HTTPSDataHost(std::string_view scheme_host_port, std::string_view client_cert_path, std::string_view client_key_path);

    void initialize_job(
        size_t x_dim, size_t y_dim, size_t vec_dim,
        size_t num_aggregations, 
        const std::vector<QuantizationInfo>& feature_quant_infos,
        const QuantizationInfo& counts_quant_info
    ) override;

    void start_epoch(std::span<const float> model, float nbhd_radius) override;   
    void fetch_and_accumulate_updates(EncryptedUpdateAccumulator& accumulator, const Paillier::HomomorphicEvaluator& evaluator) override;

    void start_decryption(std::span<const uint8_t> ciphertext) override;
    void fetch_decrypted(std::span<uint8_t> out) override;
};

#endif
