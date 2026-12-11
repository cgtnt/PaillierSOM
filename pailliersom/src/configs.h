#ifndef PAILLIERSOM_CONFIGS_H
#define PAILLIERSOM_CONFIGS_H

#include <string>
#include <vector>

struct TLSIdentityConfig
{
    std::string certificate_path;
    std::string key_path;
};

struct MutualTLSConfig
{
    TLSIdentityConfig identity_config;
    std::string peer_certificate_path;
};

struct DataHostGatewayConfig
{
    std::string address;
    std::string peer_certificate_path;
};

struct DataHostConfig
{
    std::string data_path;
    int listening_port;
    MutualTLSConfig mutual_coordinator_config;
};

struct SOMConfig
{
    size_t x_dim;
    size_t y_dim;
    size_t vec_dim;
};

struct TrainingConfig
{
    SOMConfig som_config;
    std::vector<float> nbhd_radii;
    float max_training_samples;   //TODO: alternatively add this to API of DataHostGateway and get it from hosts directly instead of config
};

struct FeatureConfig
{
    float min_value;
    float max_value;
    size_t bits_precision;
};

struct CoordinatorConfig
{
    TLSIdentityConfig identity_config;
    std::vector<FeatureConfig> feature_configs;
    TrainingConfig training_config;
    std::string output_path;
    std::vector<DataHostGatewayConfig> data_host_gateway_configs;
};

#endif // PAILLIERSOM_CONFIGS_H
