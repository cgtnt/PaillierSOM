#ifndef PAILLIER_H_
#define PAILLIER_H_

#include <cstdint>
#include <vector>
#include <span>

// -- API container types --

template <typename T>
using vector_t = std::vector<T>;

template <typename T>
using sec_vector_t = std::vector<T>; // TODO: secure vector with memory zeroing

// -- Randomness --

class RandomNumberGenerator {
public:
    virtual void generate(std::span<uint8_t> buffer) const = 0;

    virtual ~RandomNumberGenerator() = default;
};

// FIXME: this is not guaranteed to be CSRNG - change source of randomness 
class SystemRandomNumberGenerator : public RandomNumberGenerator {
public:
    void generate(std::span<uint8_t> buffer) const override;
};

// TODO: loading keys from file, saving to file

// -- Key types --

struct PublicKey {
    vector_t<uint8_t> modulus;
    vector_t<uint8_t> generator;
};

struct PrivateKey {  
    sec_vector_t<uint8_t> lcm;
    sec_vector_t<uint8_t> mul_inv;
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
       
    vector_t<uint8_t> add(std::span<const uint8_t> ciphertext1, std::span<const uint8_t> ciphertext2) const;
    vector_t<uint8_t> add_plain(std::span<const uint8_t> ciphertext, std::span<const uint8_t> plaintext) const;

    vector_t<uint8_t> multiply_scalar(std::span<const uint8_t> ciphertext, std::span<const uint8_t> scalar) const;
};

class Encryptor {
private:
    PublicKey pub_key_;

public:
    Encryptor(PublicKey pub_key) : pub_key_(pub_key) {};

    vector_t<uint8_t> encrypt(std::span<const uint8_t> plaintext) const;
};

class Decryptor {
private:
    PrivateKey priv_key_;

public:
    Decryptor(PrivateKey priv_key) : priv_key_(priv_key) {};

    sec_vector_t<uint8_t> decrypt(std::span<const uint8_t> ciphertext) const;
};

#endif
