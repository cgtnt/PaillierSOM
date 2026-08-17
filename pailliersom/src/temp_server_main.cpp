#include "som/federated_som.h"

#include "https_networking.h"
#include "io.h"

#include <string>

int main() {
    auto pub_key = file::load_paillier_pub_key("aux/pub_key.txt");
    auto priv_key = file::load_paillier_priv_key("aux/priv_key.txt");

    Paillier::KeyPair keypair{ .pub_key = std::move(pub_key), .priv_key = std::move(priv_key) };

    std::string data_path = "data/rgb_10k.bin";

    HTTPSDataHost host(
        "aux/server_cert.pem",
        "aux/server_key.pem",
        "aux/client_cert.pem",
        keypair,
        data_path
    );

    host.listen();

    return 0;
}
