#ifndef UTILS_H_
#define UTILS_H_

#include <gmpxx.h>

#include <span>
#include <cstdint>
#include <vector>
#include <array>

template <typename T>
using vector_t = std::vector<T>;

template <typename T>
using sec_vector_t = std::vector<T>; // TODO: secure vector with memory zeroing

template <typename T, size_t N>
using array_t = std::array<T, N>;

template <typename T, size_t N>
using sec_array_t = std::array<T, N>; // TODO: secure allocator with memory zeroing

namespace detail {

namespace RNGUtils {
    constexpr int RABIN_MILLER_DEFAULT_REPS = 56;
    constexpr size_t GENERATE_IN_FIELD_SECURITY_BITS = 256; // NIST.SP.800-57pt1r5 sec 5.6.1.1

    // TODO: this uses mpz functions for primality testing and thus isnt constant time 
    bool is_prime(const mpz_t candidate, int rabin_miller_reps = RABIN_MILLER_DEFAULT_REPS);            

    // FIXME: this is not guaranteed to be CSRNG - change source of randomness 
    void generate_random(std::span<mp_limb_t> num_out);

    // TODO: this uses mpz functions for primality testing and thus isnt constant time 
    template <size_t limb_length>
    void generate_prime(mpz_t prime_out, int prime_test_reps = RABIN_MILLER_DEFAULT_REPS);

    template <size_t limb_length>
    void generate_in_field(std::span<const mp_limb_t, limb_length> bound, std::span<mp_limb_t, limb_length> num_out);
};

namespace WordUtils {
    constexpr inline size_t get_byte_length(size_t bit_length) {
        return (bit_length + 7) / 8;
    }

    template <typename word_t>
    constexpr inline size_t get_bit_length(size_t word_length) {
        return word_length * sizeof(word_t) * 8;
    }

    template <typename word_t>
    constexpr inline size_t get_word_length(size_t bit_length) {
        constexpr size_t word_size = sizeof(word_t);
        return (get_byte_length(bit_length) + word_size - 1) / word_size;
    }

    constexpr mp_limb_t limb_msb_mask = (static_cast<mp_limb_t>(1) << (sizeof(mp_limb_t) * 8 - 1));
    constexpr mp_limb_t limb_lsb_mask = static_cast<mp_limb_t>(1);

    constexpr mp_limb_t limb_full_mask = ~static_cast<mp_limb_t>(0);
    constexpr mp_limb_t limb_empty_mask = static_cast<mp_limb_t>(0);

    template <size_t len>
    bool ct_is_zero(std::span<const mp_limb_t, len> num);

    template <size_t len>
    bool ct_is_less_than(std::span<const mp_limb_t, len> num_1, std::span<const mp_limb_t, len> num_2);
};

namespace GMPSerializer {
    enum class WordOrder : int {
        LSB = -1,
        MSB = 1
    };

    constexpr size_t WORD_NUM_UNUSED_BITS = 0;

    template <typename array_out_t>
    requires 
        std::same_as<typename array_out_t::value_type, mp_limb_t>
    array_out_t mpz_to_array(const mpz_t num_out);

    template <typename array_out_t>
    requires 
        std::same_as<typename array_out_t::value_type, mp_limb_t>
    array_out_t ct_bytes_to_limbs(std::span<const uint8_t> src);

    template <typename array_out_t>
    requires 
        std::same_as<typename array_out_t::value_type, uint8_t>
    array_out_t ct_limbs_to_bytes(std::span<const mp_limb_t> src);

    template <typename array_t>
    void array_to_mpz(const array_t& array, mpz_t num_out, WordOrder array_endianness = WordOrder::LSB);

    // need constant time array copy with padding
};

namespace GMPSecureWrapper {
    void powm(std::span<const mp_limb_t> base, std::span<const mp_limb_t> exponent, std::span<const mp_limb_t> modulo, std::span<mp_limb_t> res_out);

    void mul(std::span<const mp_limb_t> first, std::span<const mp_limb_t> second, std::span<mp_limb_t> res_out);

    void mod(std::span<mp_limb_t> numerator_res_out, std::span<const mp_limb_t> denominator);

    void add_1(std::span<const mp_limb_t> first, mp_limb_t second, std::span<mp_limb_t> res_out);

    void sub_1(std::span<const mp_limb_t> first, mp_limb_t second, std::span<mp_limb_t> res_out);

    void div_mod(std::span<mp_limb_t> numerator_mod_res_out, std::span<const mp_limb_t> denominator, std::span<mp_limb_t> div_res_out);
}

// -- definitions --

template <size_t len>
void RNGUtils::generate_in_field(std::span<const mp_limb_t, len> bound, std::span<mp_limb_t, len> out) {   
    // implements the simple modular method from NIST.SP.800-90Ar1

    constexpr size_t buffer_size = len + WordUtils::get_word_length<mp_limb_t>(GENERATE_IN_FIELD_SECURITY_BITS);
    sec_array_t<mp_limb_t, buffer_size> buffer;

    generate_random(buffer);   
 
    GMPSecureWrapper::mod(buffer, bound);
    
    std::memcpy(out.data(), buffer.data(), out.size() * sizeof(mp_limb_t));
}

template <size_t limb_length>
void RNGUtils::generate_prime(mpz_t prime, int prime_test_reps) {
    sec_array_t<mp_limb_t, limb_length> buffer{};

    mpz_t candidate;
    mpz_init(candidate);

    while (!is_prime(candidate, prime_test_reps)) {
        RNGUtils::generate_random(buffer);

        // force highest significant bit to be 1 to ensure prime is actually of given bit_length
        // force lowest bit to 1 since even numbers arent prime
        buffer[0] = buffer[0] | WordUtils::limb_msb_mask;
        buffer[limb_length - 1] = buffer[limb_length - 1] | WordUtils::limb_lsb_mask;

        GMPSerializer::array_to_mpz(buffer, candidate, GMPSerializer::WordOrder::MSB);
    }
    
    mpz_set(prime, candidate);
    
    mpz_clear(candidate);
}


template <size_t len>
bool WordUtils::ct_is_zero(std::span<const mp_limb_t, len> num) {
    mp_limb_t acc = static_cast<mp_limb_t>(0);

    for (auto&& limb : num)
        acc |= limb;

    return acc == static_cast<mp_limb_t>(0);
}

template <size_t len>
bool WordUtils::ct_is_less_than(std::span<const mp_limb_t, len> num_1, std::span<const mp_limb_t, len> num_2) {
    sec_array_t<mp_limb_t, len> scratch;
    mp_limb_t borrow = mpn_sub_n(
        scratch.data(),
        num_1.data(),
        num_2.data(),
        len
    );

    return borrow == static_cast<mp_limb_t>(1);
}


template <typename array_out_t>
requires 
    std::same_as<typename array_out_t::value_type, mp_limb_t>
array_out_t GMPSerializer::mpz_to_array(const mpz_t num) {
    constexpr size_t word_size = sizeof(typename array_out_t::value_type);

    // TODO: should this throw exception if the dest array is not big enough or is it user's responsibility
    //size_t required_size = WordUtils::get_word_length<array_out_t::value_type>(mpz_sizeinbase(num, 2));

    array_out_t result{};
    size_t countp = 0;
    mpz_export(
        result.data(),
        &countp,
        static_cast<int>(WordOrder::LSB),
        word_size,
        0, // CPU-native bit order in byte
        WORD_NUM_UNUSED_BITS,
        num
    );

    return result;
}

// this works only for little endian input vec due to shifting in limb
template <typename array_out_t>
requires 
    std::same_as<typename array_out_t::value_type, mp_limb_t>
array_out_t GMPSerializer::ct_bytes_to_limbs(std::span<const uint8_t> src) {
    array_out_t result{};
    
    constexpr size_t limb_size = sizeof(mp_limb_t);

    // TODO: enforce src.size() is equal to target_vec_size * limb_size ?
    // or handle size mismatch by padding? 
    
    for (size_t limb_idx = 0; limb_idx < result.size(); ++limb_idx) {
        size_t src_block_idx = limb_idx * limb_size;

        for (size_t src_block_offset = 0; src_block_offset < limb_size; ++src_block_offset) {
            size_t limb_bit_offset = src_block_offset * 8;

            result[limb_idx] = result[limb_idx] | (static_cast<mp_limb_t>(src[src_block_idx + src_block_offset]) << limb_bit_offset);
        }
    }

    return result;
}

// this produces little endian vector due to shifting in limb
template <typename array_out_t>
requires 
    std::same_as<typename array_out_t::value_type, uint8_t>
array_out_t GMPSerializer::ct_limbs_to_bytes(std::span<const mp_limb_t> src) {
    array_out_t result{};
   
    constexpr size_t limb_size = sizeof(mp_limb_t);

    // TODO: enforce src.size() * limb_size is equal to target_vec_size ?
    // or handle size mismatch by padding? 
    
    for (size_t dest_idx = 0; dest_idx < result.size(); ++dest_idx) {
        size_t limb_idx = dest_idx / limb_size;           
        size_t limb_offset = dest_idx % limb_size;           
        size_t limb_bit_offset = limb_offset * 8;

        result[dest_idx] = result[dest_idx] | static_cast<uint8_t>(src[limb_idx] >> limb_bit_offset);
    }

    return result;
}

template <typename array_t>
void GMPSerializer::array_to_mpz(const array_t& array, mpz_t num, WordOrder array_endianness) {
    constexpr size_t word_size = sizeof(typename array_t::value_type);

    mpz_import(
        num,
        array.size(),
        static_cast<int>(array_endianness),
        word_size,
        0, // CPU-native bit order 
        WORD_NUM_UNUSED_BITS,
        array.data()
    );
}

}

#endif 
