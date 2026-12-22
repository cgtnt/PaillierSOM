#ifndef HTTPS_NETWORKING_H_
#define HTTPS_NETWORKING_H_

#include "configs.h"

#include "io.h"

#include "httplib.h"
#include "nlohmann/json.hpp"

#include "som/coordinator.h"
#include "som/data_host.h"

constexpr char JOB_ROUTE[] = "/job";
constexpr char EPOCH_ROUTE[] = "/epoch";
constexpr char DECRYPTION_ROUTE[] = "/decrypt";

constexpr size_t RETRY_NET_ERR_DELAY_MS = 500;
constexpr size_t RETRY_NET_ERR_MAX_TRIES = 3;

constexpr char BINARY_JSON_CONTENT_TYPE[] = "application/cbor";

constexpr char DATAHOST_DEFAULT_HOST[] = "0.0.0.0";
constexpr int DATAHOST_DEFAULT_PORT = 8443;

constexpr size_t DATAHOST_KEEP_ALIVE_CONNECTIONS = 5000; // FIXME: requests per connection, check if ok
constexpr time_t DATAHOST_KEEP_ALIVE_TIMEOUT_S = 60;

using json = nlohmann::json;

// for serialization/deserialization
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(QuantizationInfo, offset, scale, feature_info, num_hosts);
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(FeatureInfo, min_value, max_value, bits_precision);
NLOHMANN_JSON_SERIALIZE_ENUM(WorkerStatus, {
                                               {WorkerStatus::BUSY, "busy"},
                                               {WorkerStatus::DONE, "done"},
                                               {WorkerStatus::READY, "ready"},
                                           })

class HTTPSDataHostGateway : public DataHostGateway
{
  private:
    httplib::Client client_;

    std::pair<RequestStatus, json> get_cbor_with_retry(const std::string &route, const httplib::Headers &headers);
    std::pair<RequestStatus, json> post_cbor_with_retry(const std::string &route, std::span<uint8_t> body,
                                                        const httplib::Headers &headers);

  public:
    HTTPSDataHostGateway(std::string_view scheme_host_port, const TLSIdentityConfig& identity_config, std::string_view server_cert_path);

    RequestStatus initialize_job(size_t x_dim, size_t y_dim, size_t vec_dim, size_t num_aggregations,
                                 const std::vector<QuantizationInfo> &feature_quant_infos,
                                 const QuantizationInfo &counts_quant_info) override;

    RequestStatus start_epoch(std::span<const float> model, float nbhd_radius) override;
    RequestStatus fetch_and_accumulate_updates(EncryptedUpdateAccumulator &accumulator,
                                               const Paillier::HomomorphicEvaluator &evaluator) override;

    RequestStatus start_decryption(std::span<const uint8_t> ciphertext) override;
    RequestStatus fetch_decrypted(std::span<uint8_t> out) override;
};

class HTTPSDataHost
{
  private:
    using Manager =
        DataHostManager<InOrderUpdatePackingPolicy, AffineQuantizationPolicy, BatchTrainingPolicy, BinFileDatasetProvider>;

    httplib::SSLServer server_;
    Manager manager_;
    std::string data_filepath_;

    void register_get_routes();
    void register_post_routes();

    void post_routes_respond(WorkerStatus prev_status, httplib::Response &res);
    void get_routes_respond(std::variant<WorkerStatus, std::vector<uint8_t>> variant, std::string_view success_key,
                            httplib::Response &res);

  public:
    HTTPSDataHost(const MutualTLSConfig& mutual_tls_config, const Paillier::KeyPair &paillier_keypair,
                  std::string_view data_filepath);

    void listen(std::string_view host, int port = DATAHOST_DEFAULT_PORT);
    void listen(int port);
};

#endif
