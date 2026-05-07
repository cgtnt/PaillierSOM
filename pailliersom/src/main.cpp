#include "paillier/paillier.h"

#include <iostream>
#include <iomanip>

int main() {
    SystemRandomNumberGenerator rng;
    auto keypair = PaillierAPI<4096>::KeyGenerator::generate_keypair(rng);

    std::cout << "Priv key - lcm:" << std::endl;
    for (auto&& byte : keypair.priv_key.lcm) 
        std::cout << std::hex << std::setw(2) <<std::setfill('0') << static_cast<int>(byte) << ' ';
    std::cout << std::dec << std::endl;

    std::cout << "Priv key - mul_inv:" << std::endl;
    for (auto&& byte : keypair.priv_key.mul_inv) 
        std::cout << std::hex << std::setw(2) <<std::setfill('0') << static_cast<int>(byte) << ' ';
    std::cout << std::dec << std::endl;

    std::cout << "Pub key - generator:" << std::endl;
    for (auto&& byte : keypair.pub_key.generator) 
        std::cout << std::hex << std::setw(2) <<std::setfill('0') << static_cast<int>(byte) << ' ';
    std::cout << std::dec << std::endl;

    std::cout << "Pub key - modulus:" << std::endl;
    for (auto&& byte : keypair.pub_key.modulus) 
        std::cout << std::hex << std::setw(2) <<std::setfill('0') << static_cast<int>(byte) << ' ';
    std::cout << std::dec << std::endl;

    return 0;
}
