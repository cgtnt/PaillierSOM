#include "som/data_host.h"

#include "https_networking.h"
#include "io.h"

#include <string>

int main() {
    auto pub_key = file::load_paillier_pub_key("aux/pub_key.txt");
    auto priv_key = file::load_paillier_priv_key("aux/priv_key.txt");

    Paillier::KeyPair keypair{ .pub_key = std::move(pub_key), .priv_key = std::move(priv_key) };

    std::string data_path = "/home/cgtnt/src/cuni/pailliersom/test/data/rgb_10k.bin";

    MutualTLSConfig mutual_tls_config = {
        .identity_config = {
            .certificate_path = "/home/cgtnt/src/cuni/pailliersom/aux/server-cert.pem",
            .key_path = "/home/cgtnt/src/cuni/pailliersom/aux/server-key.pem"
        },
        .peer_certificate_path ="/home/cgtnt/src/cuni/pailliersom/aux/client-cert.pem"
    };

    HTTPSDataHost host(
        mutual_tls_config,
        keypair,
        data_path
    );

    host.listen("localhost");

    return 0;
}
