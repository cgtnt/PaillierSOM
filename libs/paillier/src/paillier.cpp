#include "paillier/paillier.h"

#include "math_util.h"

KeyPair KeyGenerator::generate_keypair(RandomNumberGenerator& rng, size_t bit_length) {
    mpz_t prime_p, prime_q;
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

    // generator = modulo + 1    -- beware of overflow?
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
   
    // then convert to vecs of byte?? check interface in paillier.h 
    // private key = (lcm, mul_inv)
    // pub key = (modulo, generator)
    // keypair = (private key, pub key)
};
