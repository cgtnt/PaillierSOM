#include "som/federated_som.h"

#include "https_networking.h"
#include "io.h"

#include <string>

int main() {
    auto pub_key = file::load_paillier_pub_key("aux/pub_key.txt");
    auto priv_key = file::load_paillier_priv_key("aux/priv_key.txt");

    Paillier::KeyPair keypair{ .pub_key = std::move(pub_key), .priv_key = std::move(priv_key) };

    std::string data_path = "/home/cgtnt/src/cuni/pailliersom/test/data/rgb_10k.bin";

    HTTPSDataHost host(
        "/home/cgtnt/src/cuni/pailliersom/aux/server-cert.pem",
        "/home/cgtnt/src/cuni/pailliersom/aux/server-key.pem",
        "/home/cgtnt/src/cuni/pailliersom/aux/client-cert.pem",
        keypair,
        data_path
    );

    host.listen("localhost");

    return 0;
}
