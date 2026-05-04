#ifndef PAILLIER_H_
#define PAILLIER_H_

#include <cstdint>
#include <vector>
#include <span>

class RandomNumberGenerator {
public:
    virtual void generate(std::span<uint8_t> buffer) const = 0;

    virtual ~RandomNumberGenerator() = 0;
};

// TODO: loading keys from file, saving to file

// -- Key types --

struct PublicKey {
    std::vector<uint8_t> modulus;
    std::vector<uint8_t> generator;
};

struct PrivateKey {
    std::vector<uint8_t> lcm;
    std::vector<uint8_t> mul_inv;
};

struct KeyPair {
    PublicKey pub_key;
    PrivateKey priv_key;
};


// -- Crypto operations --

class KeyGenerator {
public:
    [[nodiscard]] static KeyPair generate_keypair(RandomNumberGenerator& rng, size_t bit_length);

};

class HomomorphicEvaluator {
private:
    PublicKey pub_key_;

public:
    HomomorphicEvaluator(PublicKey pub_key) : pub_key_(pub_key) {};
       
    std::vector<uint8_t> add(std::span<const uint8_t> ciphertext1, std::span<const uint8_t> ciphertext2) const;
    std::vector<uint8_t> add_plain(std::span<const uint8_t> ciphertext, std::span<const uint8_t> plaintext) const;

    std::vector<uint8_t> multiply_scalar(std::span<const uint8_t> ciphertext, std::span<const uint8_t> scalar) const;
};

class Encryptor {
private:
    PublicKey pub_key_;

public:
    Encryptor(PublicKey pub_key) : pub_key_(pub_key) {};

    std::vector<uint8_t> encrypt(std::span<const uint8_t> plaintext) const;
};

class Decryptor {
private:
    PrivateKey priv_key_;

public:
    Decryptor(PrivateKey priv_key) : priv_key_(priv_key) {};

    std::vector<uint8_t> decrypt(std::span<const uint8_t> ciphertext) const;
};

#endif
