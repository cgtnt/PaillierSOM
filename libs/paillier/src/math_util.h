#ifndef MATH_UTIL_H_
#define MATH_UTIL_H_

#include <gmpxx.h>
#include <concepts>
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
    // assume in_vec num of bits is divisible by word size of target vec? 
    template <typename vec_in_t, typename vec_out_t>
    requires 
        std::same_as<typename vec_in_t::value_type, uint8_t> &&
        std::same_as<typename vec_out_t::value_type, mp_limb_t>
    static  vec_out_t ct_bytes_to_limb(const vec_in_t& src, size_t target_vec_size);

    template <typename vec_in_t, typename vec_out_t>
    requires 
        std::same_as<typename vec_in_t::value_type, mp_limb_t> &&
        std::same_as<typename vec_out_t::value_type, uint8_t>
    static  vec_out_t ct_limb_to_bytes(const vec_in_t& src, size_t target_vec_size);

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

template <typename vec_in_t, typename vec_out_t>
requires 
    std::same_as<typename vec_in_t::value_type, uint8_t> &&
    std::same_as<typename vec_out_t::value_type, mp_limb_t>
vec_out_t GMPSerializer::ct_bytes_to_limb(const vec_in_t& src, size_t target_vec_size) {
    vec_out_t result(target_vec_size, 0);
    
    constexpr size_t limb_size = sizeof(mp_limb_t);

    // TODO: enforce src.size() is equal to target_vec_size * limb_size ?
    // or handle size mismatch by padding? 
    
    for (size_t limb_idx = 0; limb_idx < target_vec_size; ++limb_idx) {
        size_t src_block_idx = limb_idx * limb_size;

        for (size_t src_block_offset = 0; src_block_offset < limb_size; ++src_block_offset) {
            size_t limb_bit_offset = src_block_offset * 8;

            result[limb_idx] = result[limb_idx] | (static_cast<mp_limb_t>(src[src_block_idx + src_block_offset]) << limb_bit_offset);
        }
    }

    return result;
}

template <typename vec_in_t, typename vec_out_t>
requires 
    std::same_as<typename vec_in_t::value_type, mp_limb_t> &&
    std::same_as<typename vec_out_t::value_type, uint8_t>
vec_out_t GMPSerializer::ct_limb_to_bytes(const vec_in_t& src, size_t target_vec_size) {
    vec_out_t result(target_vec_size, 0);
   
    constexpr size_t limb_size = sizeof(mp_limb_t);

    // TODO: enforce src.size() * limb_size is equal to target_vec_size ?
    // or handle size mismatch by padding? 
    
    for (size_t dest_idx = 0; dest_idx < target_vec_size; ++dest_idx) {
        size_t limb_idx = dest_idx / limb_size;           
        size_t limb_offset = dest_idx % limb_size;           
        size_t limb_bit_offset = limb_offset * 8;

        result[dest_idx] = result[dest_idx] | static_cast<uint8_t>(src[limb_idx] >> limb_bit_offset);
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
