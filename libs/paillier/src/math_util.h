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
    }

    template <typename word_t>
    static inline size_t get_word_length(size_t bit_length) {
        constexpr size_t word_size = sizeof(word_t);
        return (get_byte_length(bit_length) + word_size - 1) / word_size;
    }
};

enum class WordOrder : int {
    LSB = -1,
    MSB = 1
};

constexpr size_t WORD_NUM_UNUSED_BITS = 0;

class GMPSerializer {
public:
    template <typename vec_t>
    static vec_t to_vec_le(const mpz_t num, size_t target_vec_size);
    template <typename vec_t>
    static vec_t to_vec_be(const mpz_t num, size_t target_vec_size);

    // need also vec of limbs to vec of byte and vice versa
    // those should be constant time 
    
    // vec to mpz 
    template <typename vec_t>
    static void to_mpz(const vec_t& vec, mpz_t num, WordOrder vec_endianness = WordOrder::LSB);
};

template <typename vec_t>
vec_t GMPSerializer::to_vec_le(const mpz_t num, size_t target_vec_size) {
    constexpr size_t word_size = sizeof(typename vec_t::value_type);

    vec_t result(target_vec_size, 0);
    size_t countp = 0;
    mpz_export(
        result.data(),
        &countp,
        static_cast<int>(WordOrder::LSB),
        word_size,
        static_cast<int>(WordOrder::MSB), // order of bits in a byte
        WORD_NUM_UNUSED_BITS,
        num
    );

    return result;
}

template <typename vec_t>
vec_t GMPSerializer::to_vec_be(const mpz_t num, size_t target_vec_size) {
    constexpr size_t word_size = sizeof(typename vec_t::value_type);

    vec_t result(target_vec_size, 0);
    
    size_t actual_size = WordUtils::get_word_length<typename vec_t::value_type>(mpz_sizeinbase(num, 2));
    size_t offset = target_vec_size - actual_size;

    size_t countp = 0;
    mpz_export(
        result.data() + offset,
        &countp,
        static_cast<int>(WordOrder::MSB),
        word_size,
        static_cast<int>(WordOrder::MSB), // order of bits in a byte
        WORD_NUM_UNUSED_BITS,
        num
    );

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
