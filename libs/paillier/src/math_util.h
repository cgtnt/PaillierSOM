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

class WordUtils {
public:
    static inline size_t get_byte_length(size_t bit_length) {
        return (bit_length + 7) / 8;
    };
};

enum class WordOrder : int {
    LSB = -1,
    MSB = 1
};

constexpr size_t WORD_NUM_UNUSED_BITS = 0;

class GMPSerializer {
public:
    template <typename vec_t>
    static vec_t to_vec(const mpz_t num, size_t target_vec_size, WordOrder target_vec_endianness = WordOrder::LSB);

    // need also vec of limbs to vec of byte and vice versa
    // those should be constant time 
    
    // vec to mpz 
    template <typename vec_t>
    static void to_mpz(const vec_t& vec, mpz_t num, WordOrder vec_endianness = WordOrder::LSB);
};

template <typename vec_t>
vec_t GMPSerializer::to_vec(const mpz_t num, size_t target_vec_size, WordOrder target_vec_endianness) {
    constexpr size_t word_size = sizeof(typename vec_t::value_type);

    vec_t result(target_vec_size, 0);
    size_t countp = 0;
    mpz_export(
        result.data(),
        &countp,
        static_cast<int>(target_vec_endianness),
        word_size,
        static_cast<int>(WordOrder::MSB), // order of bits in a byte
        WORD_NUM_UNUSED_BITS,
        num
    );

    if (target_vec_endianness == WordOrder::MSB && countp < target_vec_size) {
        size_t dest_idx = target_vec_size - 1;
        size_t src_idx = countp - 1;

        while (src_idx >= 0)
            result[dest_idx--] = result[src_idx--]; 

        for (size_t i = 0; i <= dest_idx; ++i) 
            result[i] = 0;
    }

    return result;
}

template <typename vec_t>
void GMPSerializer::to_mpz(const vec_t& vec, mpz_t num, WordOrder vec_endianness) {
    constexpr size_t word_size = sizeof(typename vec_t::value_type);

    mpz_import(
        num,
        vec.size(),
        static_cast<int>(vec_endianness),
        word_size,
        static_cast<int>(WordOrder::MSB),
        WORD_NUM_UNUSED_BITS,
        vec.data()
    );
}

#endif
