#ifndef PAILLIER_H_
#define PAILLIER_H_

#include <cstdint>
#include <array>
#include <span>
#include <gmpxx.h>

// -- API container types --

// template <typename T>
// using vector_t = std::vector<T>;
//
// template <typename T>
// using sec_vector_t = std::vector<T>; // TODO: secure vector with memory zeroing

template <typename T, size_t N>
using array_t = std::array<T, N>;

template <typename T, size_t N>
using sec_array_t = std::array<T, N>; // TODO: secure allocator with memory zeroing


// TODO: loading keys from file, saving to file

namespace detail {
    constexpr int RABIN_MILLER_DEFAULT_REPS = 56;

    // -- Randomness --
    class RNGUtils {
    public:
        // FIXME: this is not guaranteed to be CSRNG - change source of randomness 
        class RandomNumberGenerator {
        public:
            RandomNumberGenerator() = delete;
            
            static void generate(std::span<mp_limb_t> buffer);
        };

        static bool is_prime(const mpz_t candidate, int rabin_miller_reps = RABIN_MILLER_DEFAULT_REPS);

        template <size_t bytes>
        static void generate_prime(mpz_t prime, int prime_test_reps = RABIN_MILLER_DEFAULT_REPS);

        // TODO: this rng should generate the num limb by limb? 
        static void generate_in_field(std::span<mp_limb_t> bound, std::span<mp_limb_t> out);
    // rejection sampling?
        
    };

    class WordUtils {
    public:
        static constexpr inline size_t get_byte_length(size_t bit_length) {
            return (bit_length + 7) / 8;
        }

        template <typename word_t>
        static constexpr inline size_t get_word_length(size_t bit_length) {
            constexpr size_t word_size = sizeof(word_t);
            return (get_byte_length(bit_length) + word_size - 1) / word_size;
        }

        static constexpr mp_limb_t limb_msb_mask = (static_cast<mp_limb_t>(1) << (sizeof(mp_limb_t) * 8 - 1));
        static constexpr mp_limb_t limb_lsb_mask = static_cast<mp_limb_t>(1);

        static constexpr mp_limb_t limb_full_mask = ~static_cast<mp_limb_t>(0);
        static constexpr mp_limb_t limb_empty_mask = static_cast<mp_limb_t>(0);
    };

    enum class WordOrder : int {
        LSB = -1,
        MSB = 1
    };

    constexpr size_t WORD_NUM_UNUSED_BITS = 0;

    class GMPSerializer {
    public:
        template <typename array_out_t>
        requires 
            std::same_as<typename array_out_t::value_type, uint8_t>
        static array_out_t to_array(const mpz_t num);

        // those should be constant time 
        // assume in_array num of bits is divisible by word size of out_array? 
        template <typename array_in_t, typename array_out_t>
        requires 
            std::same_as<typename array_in_t::value_type, uint8_t> &&
            std::same_as<typename array_out_t::value_type, mp_limb_t>
        static  array_out_t ct_bytes_to_limb(const array_in_t& src);

        template <typename array_in_t, typename array_out_t>
        requires 
            std::same_as<typename array_in_t::value_type, mp_limb_t> &&
            std::same_as<typename array_out_t::value_type, uint8_t>
        static  array_out_t ct_limb_to_bytes(const array_in_t& src);

        // vec to mpz 
        template <typename array_t>
        static void to_mpz(const array_t& vec, mpz_t num, WordOrder array_endianness = WordOrder::LSB);

        // need constant time array copy with padding
    };

    // -- gmp array sizes --

    template <size_t modulus_bit_length>
    constexpr size_t plain_limbs = WordUtils::get_word_length<mp_limb_t>(modulus_bit_length);

    template <size_t modulus_bit_length>
    constexpr size_t cipher_limbs = 2 * plain_limbs<modulus_bit_length>;
};


// -- Public API --

template <size_t modulus_bit_length>
//requires (  ) // make sure modulus_bit_length is power of 2 (or 8)?
class PaillierAPI {
public:
    PaillierAPI() = delete;

    static constexpr size_t plain_bytes = detail::WordUtils::get_byte_length(modulus_bit_length);
    static constexpr size_t cipher_bytes = 2 * plain_bytes;

    // -- Keys --

    struct PublicKey {
        array_t<uint8_t, plain_bytes> modulus;
        array_t<uint8_t, cipher_bytes> modulus_squared;
        array_t<uint8_t, plain_bytes> generator;
    };

    struct PrivateKey {  
        sec_array_t<uint8_t, plain_bytes> lcm;
        sec_array_t<uint8_t, plain_bytes> mul_inv;
    };

    struct KeyPair {
        PublicKey pub_key;
        PrivateKey priv_key;
    };

    // -- Crypto operations --

    class KeyGenerator {
    public:
        KeyGenerator() = delete;

        [[nodiscard]] static KeyPair generate_keypair();
    };

    class HomomorphicEvaluator {
    private:
        PublicKey pub_key_;

    public:
        HomomorphicEvaluator(PublicKey pub_key) : pub_key_(pub_key) {};
           
        sec_array_t<uint8_t, plain_bytes> add(std::span<const uint8_t, cipher_bytes> ciphertext1, std::span<const uint8_t, cipher_bytes> ciphertext2) const;
        sec_array_t<uint8_t, plain_bytes> add_plain(std::span<const uint8_t, cipher_bytes> ciphertext, std::span<const uint8_t, plain_bytes> plaintext) const;

        sec_array_t<uint8_t, plain_bytes> multiply_scalar(std::span<const uint8_t, cipher_bytes> ciphertext, std::span<const uint8_t, plain_bytes> scalar) const;
    };

    // implements scheme 1 from the paillier paper https://link.springer.com/chapter/10.1007/3-540-48910-X_16

    class Encryptor {
    private:
        PublicKey pub_key_;

    public:
        Encryptor(PublicKey pub_key) : pub_key_(pub_key) {};

        array_t<uint8_t, cipher_bytes> encrypt(std::span<const uint8_t, plain_bytes> plaintext) const;
    };

    class Decryptor {
    private:
        PrivateKey priv_key_;

    public:
        Decryptor(PrivateKey priv_key) : priv_key_(priv_key) {};

        sec_array_t<uint8_t, plain_bytes> decrypt(std::span<const uint8_t, cipher_bytes> ciphertext) const;
    };

};

// -- PaillierAPI implementations --

// TODO: rewrite using mpn with mpn_sec_* functions? 
template <size_t modulus_bit_length>
PaillierAPI<modulus_bit_length>::KeyPair PaillierAPI<modulus_bit_length>::KeyGenerator::generate_keypair() {
    constexpr size_t prime_limb_length = detail::plain_limbs<modulus_bit_length> / 2;

    mpz_t prime_p, prime_q;
    mpz_init(prime_p), mpz_init(prime_q);
    detail::RNGUtils::generate_prime<prime_limb_length>(prime_p);
    detail::RNGUtils::generate_prime<prime_limb_length>(prime_q);   

    // modulo = p * q
    // then modulo length is bitlength
    mpz_t modulo;
    mpz_init(modulo);
    mpz_mul(modulo, prime_p, prime_q);

    mpz_t modulo_squared;
    mpz_init(modulo_squared);
    mpz_mul(modulo_squared, modulo, modulo);
   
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
    
    // TODO: change these vectors to arrays of fixed lengths (lengths defined in PaillierSystem
    // TODO: change this to big endian at some point? would need converion functions betwene them then
    auto pub_key = PublicKey {
        .modulus = detail::GMPSerializer::to_array<array_t<uint8_t, plain_bytes>>(modulo),
        .modulus_squared = detail::GMPSerializer::to_array<array_t<uint8_t, cipher_bytes>>(modulo_squared),
        .generator = detail::GMPSerializer::to_array<array_t<uint8_t, plain_bytes>>(generator)
    };

    auto priv_key = PrivateKey {
        .lcm = detail::GMPSerializer::to_array<sec_array_t<uint8_t, plain_bytes>>(lcm),
        .mul_inv = detail::GMPSerializer::to_array<sec_array_t<uint8_t, plain_bytes>>(mul_inv)
    };

    mpz_clear(modulo);
    mpz_clear(modulo_squared);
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

template <size_t modulus_bit_length>
array_t<uint8_t, PaillierAPI<modulus_bit_length>::cipher_bytes> PaillierAPI<modulus_bit_length>::Encryptor::encrypt(std::span<const uint8_t, plain_bytes> plaintext) const {

    sec_array_t<mp_limb_t, detail::plain_limbs<modulus_bit_length>> random{}; // generate random here
    // need number < N so thsi wont work on its own
    //rng.generate(random); // TODO: check if secure
    

};

// template <size_t modulus_bit_length>
// sec_array_t<uint8_t, PaillierSystem<modulus_bit_length>::plain_bytes> PaillierSystem<modulus_bit_length>::Decryptor::decrypt(std::span<const uint8_t, cipher_bytes> ciphertext) const {
// sec_array_t<uint8_t> 
//     
//};
//

// -- detail namespace implementations -- 

template <size_t limb_length>
void detail::RNGUtils::generate_prime(mpz_t prime, int prime_test_reps) {
    sec_array_t<mp_limb_t, limb_length> buffer{};

    mpz_t candidate;
    mpz_init(candidate);

    while (!is_prime(candidate, prime_test_reps)) {
        RNGUtils::RandomNumberGenerator::generate(buffer);

        // force highest significant bit to be 1 to ensure prime is actually of given bit_length
        // force lowest bit to 1 since even numbers arent prime
        buffer[0] = buffer[0] | detail::WordUtils::limb_msb_mask;
        buffer[limb_length - 1] = buffer[limb_length - 1] | detail::WordUtils::limb_lsb_mask;

        GMPSerializer::to_mpz(buffer, candidate, WordOrder::MSB);
    }
    
    mpz_set(prime, candidate);
    
    mpz_clear(candidate);
}

//void detail::RNGUtils::generate_in_field(std::span<mp_limb_t> bound, std::span<mp_limb_t> out) {
    
//}

template <typename array_out_t>
requires 
    std::same_as<typename array_out_t::value_type, uint8_t>
array_out_t detail::GMPSerializer::to_array(const mpz_t num) {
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
        static_cast<int>(WordOrder::MSB), // order of bits in a byte
        WORD_NUM_UNUSED_BITS,
        num
    );

    return result;
}

// this works only for little endian input vec due to shifting in limb
template <typename array_in_t, typename array_out_t>
requires 
    std::same_as<typename array_in_t::value_type, uint8_t> &&
    std::same_as<typename array_out_t::value_type, mp_limb_t>
array_out_t detail::GMPSerializer::ct_bytes_to_limb(const array_in_t& src) {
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
template <typename array_in_t, typename array_out_t>
requires 
    std::same_as<typename array_in_t::value_type, mp_limb_t> &&
    std::same_as<typename array_out_t::value_type, uint8_t>
array_out_t detail::GMPSerializer::ct_limb_to_bytes(const array_in_t& src) {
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
void detail::GMPSerializer::to_mpz(const array_t& array, mpz_t num, WordOrder array_endianness) {
    constexpr size_t word_size = sizeof(typename array_t::value_type);

    mpz_import(
        num,
        array.size(),
        static_cast<int>(array_endianness),
        word_size,
        static_cast<int>(WordOrder::MSB),
        WORD_NUM_UNUSED_BITS,
        array.data()
    );
}

#endif
