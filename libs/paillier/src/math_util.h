#ifndef MATH_UTIL_H_
#define MATH_UTIL_H_

#include <gmpxx.h>
#include "paillier/paillier.h"

constexpr int RABIN_MILLER_DEFAULT_REPS = 56;

class PrimeUtils {
public:
    static bool is_prime(const mpz_t candidate, int rabin_miller_reps = RABIN_MILLER_DEFAULT_REPS);

    static void generate_prime(RandomNumberGenerator& rng, size_t bit_length, mpz_t prime, int prime_test_reps = RABIN_MILLER_DEFAULT_REPS);
};

enum class WordOrder : int {
    LSB = -1,
    MSB = 1
};

constexpr size_t WORD_NUM_UNUSED_BITS = 0;

class GMPSerializer {
public:
    template <typename vec_t>
    static vec_t to_vec(const mpz_t num, WordOrder vec_endianness);

    template <typename vec_t>
    inline static vec_t to_vec(const mpz_t num) {
        return to_vec<vec_t>(num, WordOrder::LSB);   
    };

    // need also vec of limbs to vec of byte
    
    // vec to mpz 
    template <typename vec_t>
    static void to_mpz(const vec_t& vec, mpz_t num, WordOrder vec_endianness = WordOrder::LSB);
};

#endif
