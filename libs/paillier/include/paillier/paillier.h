#ifndef PAILLIER_H_
#define PAILLIER_H_

#include <cstdint>
#include <array>
#include <span>
#include <gmpxx.h>
#include <vector>
#include <memory>

// -- API container types --

template <typename T>
using vector_t = std::vector<T>;

template <typename T>
using sec_vector_t = std::vector<T>; // TODO: secure vector with memory zeroing

template <typename T, size_t N>
using array_t = std::array<T, N>;

template <typename T, size_t N>
using sec_array_t = std::array<T, N>; // TODO: secure allocator with memory zeroing


// TODO: loading keys from file, saving to file

namespace detail {
    constexpr int RABIN_MILLER_DEFAULT_REPS = 56;

    // -- Randomness --
    namespace RNGUtils {
        // FIXME: this is not guaranteed to be CSRNG - change source of randomness 
        // TODO: get rid of this class and just keep generate as a func of RNGUtils
        class RandomNumberGenerator {
        public:
            RandomNumberGenerator() = delete;
            
            static void generate(std::span<mp_limb_t> num_out);
        };

        bool is_prime(const mpz_t candidate, int rabin_miller_reps = RABIN_MILLER_DEFAULT_REPS);            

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

    enum class WordOrder : int {
        LSB = -1,
        MSB = 1
    };

    constexpr size_t WORD_NUM_UNUSED_BITS = 0;

    namespace GMPSerializer {
        template <typename array_out_t>
        requires 
            std::same_as<typename array_out_t::value_type, uint8_t>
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

    template <size_t modulus_bit_length>
    struct PublicKeyLimbs;

    template <size_t modulus_bit_length>
    struct PrivateKeyLimbs;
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

    class Encryptor {
    private:
        std::unique_ptr<detail::PublicKeyLimbs<modulus_bit_length>> pub_key_;

    public:
        inline explicit Encryptor(PublicKey pub_key) : 
            pub_key_(std::make_unique<detail::PublicKeyLimbs<modulus_bit_length>>(std::move(pub_key))) {};

        array_t<uint8_t, cipher_bytes> encrypt(std::span<const uint8_t, plain_bytes> plaintext) const;
    };

    class Decryptor {
    private:
        std::unique_ptr<detail::PrivateKeyLimbs<modulus_bit_length>> priv_key_;
        std::unique_ptr<detail::PublicKeyLimbs<modulus_bit_length>> pub_key_;

    public:
        inline explicit Decryptor(KeyPair keypair) : 
            priv_key_(std::make_unique<detail::PrivateKeyLimbs<modulus_bit_length>>(std::move(keypair.priv_key))),
            pub_key_(std::make_unique<detail::PublicKeyLimbs<modulus_bit_length>>(std::move(keypair.pub_key))) {};

        sec_array_t<uint8_t, plain_bytes> decrypt(std::span<const uint8_t, cipher_bytes> ciphertext) const;
    };

};

namespace detail {
    // -- gmp array sizes --

    template <size_t modulus_bit_length>
    constexpr size_t plain_limbs = WordUtils::get_word_length<mp_limb_t>(modulus_bit_length);

    template <size_t modulus_bit_length>
    constexpr size_t cipher_limbs = 2 * plain_limbs<modulus_bit_length>;

    // -- internal key types 
    
    template <size_t modulus_bit_length>
    struct PublicKeyLimbs {
        array_t<mp_limb_t, plain_limbs<modulus_bit_length>> modulus;
        array_t<mp_limb_t, cipher_limbs<modulus_bit_length>> modulus_squared;
        array_t<mp_limb_t, plain_limbs<modulus_bit_length>> generator;
        
        explicit PublicKeyLimbs(const PaillierAPI<modulus_bit_length>::PublicKey& key);

        PaillierAPI<modulus_bit_length>::PublicKey make_public_key();
    };

    template <size_t modulus_bit_length>
    struct PrivateKeyLimbs {  
        sec_array_t<mp_limb_t, plain_limbs<modulus_bit_length>> lcm;
        sec_array_t<mp_limb_t, plain_limbs<modulus_bit_length>> mul_inv;

        explicit PrivateKeyLimbs(const PaillierAPI<modulus_bit_length>::PrivateKey& key);
        
        PaillierAPI<modulus_bit_length>::PrivateKey make_private_key();
    };
};

// ======== Definitions =========

// -- PaillierAPI --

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
    
    // TODO: change this to big endian at some point? would need converion functions betwene them then
    auto pub_key = PublicKey {
        .modulus = detail::GMPSerializer::mpz_to_array<array_t<uint8_t, plain_bytes>>(modulo),
        .modulus_squared = detail::GMPSerializer::mpz_to_array<array_t<uint8_t, cipher_bytes>>(modulo_squared),
        .generator = detail::GMPSerializer::mpz_to_array<array_t<uint8_t, plain_bytes>>(generator)
    };

    auto priv_key = PrivateKey {
        .lcm = detail::GMPSerializer::mpz_to_array<sec_array_t<uint8_t, plain_bytes>>(lcm),
        .mul_inv = detail::GMPSerializer::mpz_to_array<sec_array_t<uint8_t, plain_bytes>>(mul_inv)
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

// TODO: clean
template <size_t modulus_bit_length>
array_t<uint8_t, PaillierAPI<modulus_bit_length>::cipher_bytes> PaillierAPI<modulus_bit_length>::Encryptor::encrypt(std::span<const uint8_t, plain_bytes> input) const {
    auto plaintext = detail::GMPSerializer::ct_bytes_to_limbs<sec_array_t<mp_limb_t, detail::plain_limbs<modulus_bit_length>>>(input);

    sec_array_t<mp_limb_t, detail::plain_limbs<modulus_bit_length>> r{};
    detail::RNGUtils::generate_in_field<detail::plain_limbs<modulus_bit_length>>(pub_key_->modulus, r);

    sec_array_t<mp_limb_t, detail::cipher_limbs<modulus_bit_length>> r_to_n_mod_n2{};

    // TODO: move this to be a data member of the Encrypto to avoid allocation cost - make sure to zero vector after each enc operation ?
    sec_vector_t<mp_limb_t> scratch_r_to_n_mod_n2(mpn_sec_powm_itch(r.size(), modulus_bit_length, pub_key_->modulus_squared.size()));  
    mpn_sec_powm(
        r_to_n_mod_n2.data(),
        r.data(), r.size(),
        pub_key_->modulus.data(), modulus_bit_length, // THIS NEEDS TO BE NUMBER OF BITS
        pub_key_->modulus_squared.data(), pub_key_->modulus_squared.size(),
        scratch_r_to_n_mod_n2.data()
    );

    sec_array_t<mp_limb_t, detail::cipher_limbs<modulus_bit_length>> mn{};

    sec_vector_t<mp_limb_t> scratch_mn(mpn_sec_mul_itch(plaintext.size(), pub_key_->modulus.size()));
    mpn_sec_mul(
        mn.data(),
        plaintext.data(), plaintext.size(),
        pub_key_->modulus.data(), pub_key_->modulus.size(),
        scratch_mn.data()
    );

    sec_array_t<mp_limb_t, detail::cipher_limbs<modulus_bit_length>> g_to_m_mod_n2{};

    sec_vector_t<mp_limb_t> scratch_inter_add_g_to_m(mpn_sec_add_1_itch(mn.size()));
    mpn_sec_add_1(
        g_to_m_mod_n2.data(),
        mn.data(), mn.size(),
        static_cast<mp_limb_t>(1),
        scratch_inter_add_g_to_m.data()
    );

    sec_array_t<mp_limb_t, 2 * detail::cipher_limbs<modulus_bit_length>> g_to_m_times_r_to_n{};

    sec_vector_t<mp_limb_t> scratch_g_to_m_times_r_to_n(mpn_sec_mul_itch(r_to_n_mod_n2.size(), g_to_m_mod_n2.size()));
    mpn_sec_mul(
        g_to_m_times_r_to_n.data(),
        r_to_n_mod_n2.data(), r_to_n_mod_n2.size(),
        g_to_m_mod_n2.data(), g_to_m_mod_n2.size(),
        scratch_g_to_m_times_r_to_n.data()
    );

    sec_vector_t<mp_limb_t> scratch_remainder(mpn_sec_div_r_itch(g_to_m_times_r_to_n.size(), pub_key_->modulus_squared.size()));
    mpn_sec_div_r(
        g_to_m_times_r_to_n.data(), g_to_m_times_r_to_n.size(),
        pub_key_->modulus_squared.data(), pub_key_->modulus_squared.size(),
        scratch_remainder.data()
    );

    // need to now take cipher bits of product_big (div remainder) as result
    array_t<mp_limb_t, detail::cipher_limbs<modulus_bit_length>> result_limbs;
    
    for (size_t idx = 0; idx < result_limbs.size(); ++idx)
        result_limbs[idx] = g_to_m_times_r_to_n[idx];

    return detail::GMPSerializer::ct_limbs_to_bytes<array_t<uint8_t, cipher_bytes>>(result_limbs);

    // zero the scratch space here if moved to be a data member
};


template <size_t modulus_bit_length>
sec_array_t<uint8_t, PaillierAPI<modulus_bit_length>::plain_bytes> PaillierAPI<modulus_bit_length>::Decryptor::decrypt(std::span<const uint8_t, cipher_bytes> input) const {
    auto ciphertext = detail::GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, detail::cipher_limbs<modulus_bit_length>>>(input);

    array_t<mp_limb_t, detail::cipher_limbs<modulus_bit_length>> c_to_lambda_mod_n2{};

    vector_t<mp_limb_t> scratch_c_to_lambda_mod_n2(mpn_sec_powm_itch(ciphertext.size(), modulus_bit_length, pub_key_->modulus_squared.size()));  
    mpn_sec_powm(
        c_to_lambda_mod_n2.data(),
        ciphertext.data(), ciphertext.size(),
        priv_key_->lcm.data(), modulus_bit_length, // THIS NEEDS TO BE NUMBER OF BITS
        pub_key_->modulus_squared.data(), pub_key_->modulus_squared.size(),
        scratch_c_to_lambda_mod_n2.data()
    );

    array_t<mp_limb_t, detail::cipher_limbs<modulus_bit_length>> inter_sub_L_of_c_to_lambda{};

    vector_t<mp_limb_t> scratch_inter_sub_L(mpn_sec_sub_1_itch(c_to_lambda_mod_n2.size()));
    mpn_sec_sub_1(
        inter_sub_L_of_c_to_lambda.data(),
        c_to_lambda_mod_n2.data(), c_to_lambda_mod_n2.size(),
        static_cast<mp_limb_t>(1),
        scratch_inter_sub_L.data()
    );

    array_t<mp_limb_t, detail::cipher_limbs<modulus_bit_length>> L_of_c_to_lambda{};

    vector_t<mp_limb_t> scratch_inter_L_div(mpn_sec_div_qr_itch(inter_sub_L_of_c_to_lambda.size(), pub_key_->modulus.size()));
    mpn_sec_div_qr(
        L_of_c_to_lambda.data(), 
        inter_sub_L_of_c_to_lambda.data(), inter_sub_L_of_c_to_lambda.size(),
        pub_key_->modulus.data(), pub_key_->modulus.size(),
        scratch_inter_L_div.data()
    );

    sec_array_t<mp_limb_t, detail::plain_limbs<modulus_bit_length> + detail::cipher_limbs<modulus_bit_length>> L_times_mul_inv{};

    sec_vector_t<mp_limb_t> scratch_L_times_mul_inv(mpn_sec_mul_itch(L_of_c_to_lambda.size(), priv_key_->mul_inv.size()));
    mpn_sec_mul(
        L_times_mul_inv.data(),
        L_of_c_to_lambda.data(), L_of_c_to_lambda.size(),
        priv_key_->mul_inv.data(), priv_key_->mul_inv.size(),
        scratch_L_times_mul_inv.data()
    );

    sec_vector_t<mp_limb_t> scratch_remainder(mpn_sec_div_r_itch(L_times_mul_inv.size(), pub_key_->modulus.size()));
    mpn_sec_div_r(
        L_times_mul_inv.data(), L_times_mul_inv.size(),
        pub_key_->modulus.data(), pub_key_->modulus.size(),
        scratch_remainder.data()
    );

    // need to now take plain bits of product_big (div remainder) as result
    sec_array_t<mp_limb_t, detail::plain_limbs<modulus_bit_length>> result_limbs;
    
    for (size_t idx = 0; idx < result_limbs.size(); ++idx)
        result_limbs[idx] = L_times_mul_inv[idx];

    return detail::GMPSerializer::ct_limbs_to_bytes<sec_array_t<uint8_t, plain_bytes>>(result_limbs);
};

// -- detail --

template <size_t len>
bool detail::WordUtils::ct_is_zero(std::span<const mp_limb_t, len> num) {
    mp_limb_t acc = static_cast<mp_limb_t>(0);

    for (auto&& limb : num)
        acc |= limb;

    return acc == static_cast<mp_limb_t>(0);
}

template <size_t len>
bool detail::WordUtils::ct_is_less_than(std::span<const mp_limb_t, len> num_1, std::span<const mp_limb_t, len> num_2) {
    sec_array_t<mp_limb_t, len> scratch;
    mp_limb_t borrow = mpn_sub_n(
        scratch.data(),
        num_1.data(),
        num_2.data(),
        len
    );

    return borrow == static_cast<mp_limb_t>(1);
}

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

        GMPSerializer::array_to_mpz(buffer, candidate, WordOrder::MSB);
    }
    
    mpz_set(prime, candidate);
    
    mpz_clear(candidate);
}


template <typename array_out_t>
requires 
    std::same_as<typename array_out_t::value_type, uint8_t>
array_out_t detail::GMPSerializer::mpz_to_array(const mpz_t num) {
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
template <typename array_out_t>
requires 
    std::same_as<typename array_out_t::value_type, mp_limb_t>
array_out_t detail::GMPSerializer::ct_bytes_to_limbs(std::span<const uint8_t> src) {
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
array_out_t detail::GMPSerializer::ct_limbs_to_bytes(std::span<const mp_limb_t> src) {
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
void detail::GMPSerializer::array_to_mpz(const array_t& array, mpz_t num, WordOrder array_endianness) {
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

template <size_t mod_bit_len>
detail::PublicKeyLimbs<mod_bit_len>::PublicKeyLimbs(const PaillierAPI<mod_bit_len>::PublicKey& key) : 
    modulus(GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, plain_limbs<mod_bit_len>>>(key.modulus)), 
    modulus_squared(GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, cipher_limbs<mod_bit_len>>>(key.modulus_squared)), 
    generator(GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, plain_limbs<mod_bit_len>>>(key.generator)) {};

template <size_t modulus_bit_length>
PaillierAPI<modulus_bit_length>::PublicKey detail::PublicKeyLimbs<modulus_bit_length>::make_public_key() {
    return {
        .modulus = GMPSerializer::ct_limbs_to_bytes(modulus),
        .modulus_squared = GMPSerializer::ct_limbs_to_bytes(modulus_squared),
        .generator = GMPSerializer::ct_limbs_to_bytes(generator)
    };
}

template <size_t mod_bit_len>
detail::PrivateKeyLimbs<mod_bit_len>::PrivateKeyLimbs(const PaillierAPI<mod_bit_len>::PrivateKey& key) : 
    lcm(GMPSerializer::ct_bytes_to_limbs<sec_array_t<mp_limb_t, plain_limbs<mod_bit_len>>>(key.lcm)),
    mul_inv(GMPSerializer::ct_bytes_to_limbs<sec_array_t<mp_limb_t, plain_limbs<mod_bit_len>>>(key.mul_inv)) {};

template <size_t modulus_bit_length>
PaillierAPI<modulus_bit_length>::PrivateKey detail::PrivateKeyLimbs<modulus_bit_length>::make_private_key() {
    return {
        .lcm = GMPSerializer::ct_limbs_to_bytes(lcm),
        .mul_inv = GMPSerializer::ct_limbs_to_bytes(mul_inv)
    };
}

template <size_t len>
void detail::RNGUtils::generate_in_field(std::span<const mp_limb_t, len> bound, std::span<mp_limb_t, len> out) {   
    RandomNumberGenerator::generate(out);   
  
    // TODO: this needs to be improved. pure rejection sampling too slow
    while (!WordUtils::ct_is_less_than<len>(out, bound) || WordUtils::ct_is_zero<len>(out))
        RandomNumberGenerator::generate(out);   
}

#endif
