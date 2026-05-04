#include "math_util.h"

// warning: this must force highest significant bit to be 1 to ensure prime is actually of given bit_length
mpz_t PrimeUtils::generate_prime(RandomNumberGenerator& rng, size_t bit_length) {
    std::vector<uint8_t> buffer;
    rng.generate(buffer);
    // primality testing + conversion to mpz_class
    //  
    //
}

bool PrimeUtils::test_primality(mpz_class candidate) {
    
}
