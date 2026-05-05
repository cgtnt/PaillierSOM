#include "paillier/paillier.h"

#include "math_util.h"
#include <random>

// TODO: rewrite using mpn with mpn_sec_* functions? 
KeyPair KeyGenerator::generate_keypair(RandomNumberGenerator& rng, size_t bit_length) {
    // TODO: maybe check that bit_length is a power of 2?

    mpz_t prime_p, prime_q;
    mpz_init(prime_p), mpz_init(prime_q);
    size_t prime_bit_length = bit_length / 2;
    PrimeUtils::generate_prime(rng, prime_bit_length, prime_p);
    PrimeUtils::generate_prime(rng, prime_bit_length, prime_q);   

    // modulo = p * q
    // then modulo length is bitlength
    mpz_t modulo;
    mpz_init(modulo);
    mpz_mul(modulo, prime_p, prime_q);
   
    mpz_t p_decr, q_decr;
    mpz_init(p_decr), mpz_init(q_decr);
    mpz_sub_ui(p_decr, prime_p, 1);
    mpz_sub_ui(q_decr, prime_q, 1);

    // fi(modulo)=(p-1)(q-1)    length <= modulo bitlength
    mpz_t fi;
    mpz_init(fi);
    mpz_mul(fi, p_decr, q_decr);

    // generator = modulo + 1    
    mpz_t generator;
    mpz_init(generator);
    mpz_add_ui(generator, modulo, 1);
    
    // lcm = fi(modulo)
    // then lcm bit length <= modulo bitlength since lcm of two nums is at most p * q
    mpz_t lcm;
    mpz_init(lcm);
    mpz_set(lcm, fi);

    // mul_inv = fi(n)^(-1) mod n 
    mpz_t mul_inv;
    mpz_init(mul_inv);
    mpz_invert(mul_inv, fi, modulo); // TODO: error handling? 

    size_t vec_length = WordUtils::get_byte_length(bit_length);

    // TODO: change this to big endian at some point? would need converion functions betwene them then
    auto pub_key = PublicKey {
        .modulus = GMPSerializer::to_vec_le<vector_t<uint8_t>>(modulo, vec_length),
        .generator = GMPSerializer::to_vec_le<vector_t<uint8_t>>(generator, vec_length)
    };

    auto priv_key = PrivateKey {
        .lcm = GMPSerializer::to_vec_le<sec_vector_t<uint8_t>>(lcm, vec_length),
        .mul_inv = GMPSerializer::to_vec_le<sec_vector_t<uint8_t>>(mul_inv, vec_length)
    };

    mpz_clear(modulo);
    mpz_clear(prime_p), mpz_clear(prime_q);
    mpz_clear(p_decr), mpz_clear(q_decr);
    mpz_clear(fi);
    mpz_clear(generator);
    mpz_clear(lcm);
    mpz_clear(mul_inv);

    return KeyPair {
        .pub_key = std::move(pub_key),
        .priv_key = std::move(priv_key),
    };
};

void SystemRandomNumberGenerator::generate(std::span<uint8_t> buffer) const {
    std::random_device rd;   
    std::mt19937 prng(rd());
    std::uniform_int_distribution<> dist(0, 255);

    for (size_t i = 0; i < buffer.size(); ++i)
        buffer[i] = static_cast<uint8_t>(dist(prng));
};
