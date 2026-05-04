#include "paillier/paillier.h"

#include "math_util.h"

// TODO: change init of mpz_t variables to allocate expected size or use mpn
KeyPair KeyGenerator::generate_keypair(RandomNumberGenerator& rng, size_t bit_length) {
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
 
    auto pub_key = PublicKey {
        .modulus = GMPSerializer::to_vec<vector_t<uint8_t>>(modulo),
        .generator = GMPSerializer::to_vec<vector_t<uint8_t>>(generator)
    };

    auto priv_key = PrivateKey {
        .lcm = GMPSerializer::to_vec<sec_vector_t<uint8_t>>(lcm),
        .mul_inv = GMPSerializer::to_vec<sec_vector_t<uint8_t>>(mul_inv)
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
