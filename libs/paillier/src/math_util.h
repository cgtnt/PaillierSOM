#ifndef MATH_UTIL_H_
#define MATH_UTIL_H_

#include <gmpxx.h>
#include "paillier/paillier.h"

// TODO: utility for conversion of mpz_class to std::vector<uint8_t> and vice versa

template <typename T>
using vector_t = std::vector<T>;

template <typename T>
using sec_vector_t = std::vector<T>; // TODO: secure vector with memory zeroing

class BignumUtils {
public:
    
};

class PrimeUtils {
public:
    static bool test_primality(mpz_class candidate);

    static void generate_prime(RandomNumberGenerator& rng, size_t bit_length, mpz_t prime);
};

#endif
