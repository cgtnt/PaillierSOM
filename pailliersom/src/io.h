#ifndef IO_H_
#define IO_H_

#include "som/paillier_util.h"

#include "nlohmann/json.hpp"


using json = nlohmann::json;

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Paillier::PublicKey, modulus, modulus_squared, generator);
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Paillier::PrivateKey, lcm, mul_inv);


namespace file {
    std::ifstream open_read(std::string_view filepath);
    std::ofstream open_write(std::string_view filepath);

    Paillier::PublicKey load_paillier_pub_key(std::string_view filename);
    Paillier::PrivateKey load_paillier_priv_key(std::string_view filename);

    void store_paillier_pub_key(std::string_view filename, const Paillier::PublicKey& key);
    void store_paillier_priv_key(std::string_view filename, const Paillier::PrivateKey& key);
};

#endif
