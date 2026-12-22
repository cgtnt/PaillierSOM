#include "https_networking.h"

#include "logging.h"

// HTTPSDataHostProxy
//
HTTPSDataHostGateway::HTTPSDataHostGateway(std::string_view host_port, const TLSIdentityConfig& identity_config, std::string_view server_cert_path)
    : client_(std::string(host_port), std::string(identity_config.certificate_path), std::string(identity_config.key_path))
{
    if (!client_.is_valid())
        throw std::runtime_error("HTTPSDataHostGateway HTTPS client is not valid!");

    client_.set_ca_cert_path(std::string(server_cert_path)); // trust the server's self signed cert as a CA cert
    client_.set_keep_alive(true);
    client_.set_logger([](const auto &req, const auto &res) {
        logging::debug(std::format("{} {} {}", req.method, req.path, res.status));
    });
};

std::pair<RequestStatus, json> HTTPSDataHostGateway::get_cbor_with_retry(const std::string &route,
                                                                       const httplib::Headers &headers)
{
    json res_json;

    RequestStatus status = request_util::retry(
        [&]() {
            auto res = client_.Get(route, headers);

            if (res)
            {
                res_json = json::from_cbor(res->body);

                if (res->status == 200)
                {
                    return RequestStatus::SUCCESS;
                }
                else if (res->status == 202)
                {
                    switch (res_json["worker_status"].get<WorkerStatus>())
                    {
                    case WorkerStatus::READY:
                        return RequestStatus::FAILED_NOT_RUNNING;
                    case WorkerStatus::BUSY:
                        return RequestStatus::FAILED_IN_PROGRESS;
                    default:
                        throw std::runtime_error(std::format("POST {} - Unahandled worker_status: {}", route,
                                                             res_json["worker_status"].get<std::string>()));
                    };
                }
                else
                {
                    throw std::runtime_error(std::format("POST {} - Unahandled status code: {}", route, res->status));
                }
            }
            else
                throw std::runtime_error(
                    std::format("POST {} - Network error: {}", route, httplib::to_string(res.error())));
        },
        std::chrono::milliseconds(RETRY_NET_ERR_DELAY_MS), RETRY_NET_ERR_MAX_TRIES);

    return std::pair<RequestStatus, json>(status, std::move(res_json));
}

std::pair<RequestStatus, json> HTTPSDataHostGateway::post_cbor_with_retry(const std::string &route,
                                                                        std::span<uint8_t> body,
                                                                        const httplib::Headers &headers)
{
    json res_json;

    RequestStatus status = request_util::retry(
        [&]() {
            auto res = client_.Post(route, headers, reinterpret_cast<char *>(body.data()), body.size(),
                                    BINARY_JSON_CONTENT_TYPE);

            if (res)
            {
                if (res->status == 200)
                {
                    return RequestStatus::SUCCESS;
                }
                else if (res->status == 202)
                {
                    res_json = json::from_cbor(res->body);

                    switch (res_json["worker_status"].get<WorkerStatus>())
                    {
                    case WorkerStatus::DONE:
                    case WorkerStatus::BUSY:
                        return RequestStatus::FAILED_IN_PROGRESS;
                    default:
                        throw std::runtime_error(std::format("POST {} - Unahandled worker_status: {}", route,
                                                             res_json["worker_status"].get<std::string>()));
                    };
                }
                else
                {
                    throw std::runtime_error(std::format("POST {} - Unahandled status code: {}", route, res->status));
                }
            }
            else
                throw std::runtime_error(
                    std::format("POST {} - Network error: {}", route, httplib::to_string(res.error())));
        },
        std::chrono::milliseconds(RETRY_NET_ERR_DELAY_MS), RETRY_NET_ERR_MAX_TRIES);

    return std::pair<RequestStatus, json>(status, std::move(res_json));
}

RequestStatus HTTPSDataHostGateway::initialize_job(size_t x_dim, size_t y_dim, size_t vec_dim, size_t num_aggregations,
                                                 const std::vector<QuantizationInfo> &feature_quant_infos,
                                                 const QuantizationInfo &counts_quant_info)
{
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
    auto &&[status, _] = post_cbor_with_retry(JOB_ROUTE, serialized, httplib::Headers{});
    return status;
}

RequestStatus HTTPSDataHostGateway::start_epoch(std::span<const float> model, float nbhd_radius)
{
    json obj;

    obj["model"] = model;
    obj["nbhd_radius"] = nbhd_radius;

    // serialize
    std::vector<std::uint8_t> serialized = json::to_cbor(obj);

    // send over network
    auto &&[status, _] = post_cbor_with_retry(EPOCH_ROUTE, serialized, httplib::Headers{});
    return status;
}

RequestStatus HTTPSDataHostGateway::fetch_and_accumulate_updates(EncryptedUpdateAccumulator &accumulator,
                                                               const Paillier::HomomorphicEvaluator &evaluator)
{
    auto &&[status, res] = get_cbor_with_retry(EPOCH_ROUTE, httplib::Headers{});

    if (status != RequestStatus::SUCCESS)
        return status;

    auto updates = res["enc_blocks"].get<std::vector<uint8_t>>();

    for (size_t block_idx = 0; block_idx < accumulator.size(); ++block_idx)
    {
        std::span<const uint8_t, Paillier::cipher_bytes> block(&updates[block_idx * Paillier::cipher_bytes],
                                                               Paillier::cipher_bytes);
        accumulator.add_block(block_idx, block, evaluator);
    }

    return RequestStatus::SUCCESS;
}

RequestStatus HTTPSDataHostGateway::start_decryption(std::span<const uint8_t> ciphertext)
{
    json obj;

    obj["ciphertext"] = ciphertext;

    // serialize
    std::vector<std::uint8_t> serialized = json::to_cbor(obj);

    // send over network
    auto &&[status, _] = post_cbor_with_retry(DECRYPTION_ROUTE, serialized, httplib::Headers{});
    return status;
}

RequestStatus HTTPSDataHostGateway::fetch_decrypted(std::span<uint8_t> out)
{
    auto &&[status, res] = get_cbor_with_retry(DECRYPTION_ROUTE, httplib::Headers{});

    if (status != RequestStatus::SUCCESS)
        return status;

    auto plain = res["plain_blocks"].get<std::vector<uint8_t>>();
    std::memcpy(out.data(), plain.data(), plain.size());

    return RequestStatus::SUCCESS;
}

// HTTPSDataHost
//

HTTPSDataHost::HTTPSDataHost(const MutualTLSConfig& mutual_tls_config, const Paillier::KeyPair &paillier_keypair,
                             std::string_view data_filepath)
    : server_(mutual_tls_config.identity_config.certificate_path.data(),
        mutual_tls_config.identity_config.key_path.data(),
        mutual_tls_config.peer_certificate_path.data()),
        manager_(paillier_keypair),
        data_filepath_(data_filepath)
{
    if (!server_.is_valid())
        throw std::runtime_error("HTTPSDataHost HTTPS server is not valid!");

    server_.set_logger([](const auto &req, const auto &res) {
        logging::debug(std::format("{} {} {}", req.method, req.path, res.status));
    });

    server_.set_keep_alive_max_count(DATAHOST_KEEP_ALIVE_CONNECTIONS);
    server_.set_keep_alive_timeout(DATAHOST_KEEP_ALIVE_TIMEOUT_S);

    server_.set_exception_handler([](const auto &req, auto &res, std::exception_ptr ep) {
        res.status = 500;

        try
        {
            if (ep)
                std::rethrow_exception(ep);
        }
        catch (const std::exception &e)
        {
            logging::error(std::format("[CRITICAL] Route handler threw exception: {}", e.what()));
        }
    });
};

void HTTPSDataHost::post_routes_respond(WorkerStatus prev_status, httplib::Response &res)
{
    if (prev_status == WorkerStatus::READY)
    {
        res.status = 200;
    }
    else
    {
        res.status = 202;

        json res_body;
        res_body["worker_status"] = prev_status;
        auto serialized = json::to_cbor(res_body);

        res.set_content(reinterpret_cast<char *>(serialized.data()), serialized.size(), BINARY_JSON_CONTENT_TYPE);
    }
}

void HTTPSDataHost::get_routes_respond(std::variant<WorkerStatus, std::vector<uint8_t>> variant,
                                       std::string_view success_key, httplib::Response &res)
{
    json res_body;

    if (std::holds_alternative<WorkerStatus>(variant))
    {
        res.status = 202;
        res_body["worker_status"] = std::get<WorkerStatus>(variant);
    }
    else
    {
        res.status = 200;
        res_body[std::string(success_key)] = std::get<std::vector<uint8_t>>(variant);
    }

    auto serialized = json::to_cbor(res_body);
    res.set_content(reinterpret_cast<char *>(serialized.data()), serialized.size(), BINARY_JSON_CONTENT_TYPE);
}

void HTTPSDataHost::register_get_routes()
{
    server_.Get(EPOCH_ROUTE, [&](const auto &_, auto &res) {
        auto result = manager_.get_enc_updates();
        get_routes_respond(result, "enc_blocks", res);
    });

    server_.Get(DECRYPTION_ROUTE, [&](const auto &_, auto &res) {
        auto result = manager_.get_decrypted();
        get_routes_respond(result, "plain_blocks", res);
    });
}

void HTTPSDataHost::register_post_routes()
{
    server_.Post(JOB_ROUTE, [&](const auto &req, auto &res) {
        json req_body = json::from_cbor(req.body);

        auto x_dim = req_body["x_dim"].get<size_t>();
        auto y_dim = req_body["y_dim"].get<size_t>();
        auto vec_dim = req_body["vec_dim"].get<size_t>();
        auto num_aggregations = req_body["num_aggregations"].get<size_t>();
        auto feature_quant_infos = req_body["feature_quant_infos"].get<std::vector<QuantizationInfo>>();
        auto counts_quant_info = req_body["counts_quant_info"].get<QuantizationInfo>();

        // FIXME: validate inputs from request body
        manager_.initialize_job(x_dim, y_dim, vec_dim, num_aggregations, feature_quant_infos, counts_quant_info,
                                std::make_unique<BinFileDatasetProvider>(vec_dim, data_filepath_));

        // TODO: error handling? if init fails
        res.status = 200;
    });

    server_.Post(EPOCH_ROUTE, [&](const auto &req, auto &res) {
        json req_body = json::from_cbor(req.body);

        // FIXME: validate inputs from request body

        auto model = req_body["model"].get<std::vector<float>>();
        auto nbhd_radius = req_body["nbhd_radius"].get<float>();

        WorkerStatus prev_status = manager_.start_epoch<EuclideanSquaredDistance>(model, nbhd_radius);
        post_routes_respond(prev_status, res);
    });

    server_.Post(DECRYPTION_ROUTE, [&](const auto &req, auto &res) {
        json req_body = json::from_cbor(req.body);

        auto ciphertext = req_body["ciphertext"].get<std::vector<uint8_t>>();

        // FIXME: validate inputs from request body
        WorkerStatus prev_status = manager_.start_decryption(ciphertext);
        post_routes_respond(prev_status, res);
    });
}

void HTTPSDataHost::listen(std::string_view host, int port)
{
    register_get_routes();
    register_post_routes();
    server_.listen(std::string(host), port);
}

void HTTPSDataHost::listen(int port)
{
    listen(DATAHOST_DEFAULT_HOST, port);
}

