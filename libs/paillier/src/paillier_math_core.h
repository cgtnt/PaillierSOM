#ifndef PAILLIER_MATH_CORE_H_
#define PAILLIER_MATH_CORE_H_

#include <gmpxx.h>
#include <span>

#include "utils.h"

namespace detail {

template <size_t modulus_bit_length>
//requires (  ) // make sure modulus_bit_length is power of 2 (or 8)?
class PaillierMathCore {
public:
    PaillierMathCore() = delete;

    static constexpr size_t plain_limbs = WordUtils::get_word_length<mp_limb_t>(modulus_bit_length);
    static constexpr size_t cipher_limbs = 2 * plain_limbs;

    struct PublicKeyLimbs {
        array_t<mp_limb_t, plain_limbs> modulus;
        array_t<mp_limb_t, cipher_limbs> modulus_squared;
        array_t<mp_limb_t, plain_limbs> generator;
    };

    struct PrivateKeyLimbs {  
        sec_array_t<mp_limb_t, plain_limbs> lcm;
        sec_array_t<mp_limb_t, plain_limbs> mul_inv;
    };

    struct KeyPairLimbs {
        PublicKeyLimbs pub_key;
        PrivateKeyLimbs priv_key;
    };

    // -- Crypto operations --

    [[nodiscard]] static KeyPairLimbs generate_keypair();

    static array_t<mp_limb_t, cipher_limbs> encrypt(std::span<const mp_limb_t, plain_limbs> plaintext, const PublicKeyLimbs& pub_key);
    static sec_array_t<mp_limb_t, plain_limbs> decrypt(std::span<const mp_limb_t, cipher_limbs> ciphertext, const KeyPairLimbs& key_pair);
           
    static array_t<mp_limb_t, cipher_limbs> add(std::span<const mp_limb_t, cipher_limbs> ciphertext1, std::span<const mp_limb_t, cipher_limbs> ciphertext2, const PublicKeyLimbs& pub_key);
    static array_t<mp_limb_t, cipher_limbs> add_plain(std::span<const mp_limb_t, cipher_limbs> ciphertext, std::span<const mp_limb_t, plain_limbs> plaintext, const PublicKeyLimbs& pub_key);
    static array_t<mp_limb_t, cipher_limbs> multiply_scalar(std::span<const mp_limb_t, cipher_limbs> ciphertext, std::span<const mp_limb_t, plain_limbs> scalar, const PublicKeyLimbs& pub_key);
};
// -- definitions --

// TODO: rewrite using mpn with mpn_sec_* functions? 
template <size_t modulus_bit_length>
PaillierMathCore<modulus_bit_length>::KeyPairLimbs PaillierMathCore<modulus_bit_length>::generate_keypair() {
    constexpr size_t prime_limb_length = plain_limbs / 2;

    mpz_t prime_p, prime_q;
    mpz_init(prime_p), mpz_init(prime_q);
    RNGUtils::generate_prime<prime_limb_length>(prime_p);
    RNGUtils::generate_prime<prime_limb_length>(prime_q);   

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
    auto pub_key = PublicKeyLimbs {
        .modulus = GMPSerializer::mpz_to_array<array_t<mp_limb_t, plain_limbs>>(modulo),
        .modulus_squared = GMPSerializer::mpz_to_array<array_t<mp_limb_t, cipher_limbs>>(modulo_squared),
        .generator = GMPSerializer::mpz_to_array<array_t<mp_limb_t, plain_limbs>>(generator)
    };

    auto priv_key = PrivateKeyLimbs {
        .lcm = GMPSerializer::mpz_to_array<sec_array_t<mp_limb_t, plain_limbs>>(lcm),
        .mul_inv = GMPSerializer::mpz_to_array<sec_array_t<mp_limb_t, plain_limbs>>(mul_inv)
    };

    mpz_clear(modulo);
    mpz_clear(modulo_squared);
    mpz_clear(prime_p), mpz_clear(prime_q);
    mpz_clear(p_decr), mpz_clear(q_decr);
    mpz_clear(fi);
    mpz_clear(generator);
    mpz_clear(lcm);
    mpz_clear(mul_inv);

    return KeyPairLimbs {
        .pub_key = std::move(pub_key),
        .priv_key = std::move(priv_key),
    };
};

template <size_t modulus_bit_length>
array_t<mp_limb_t, PaillierMathCore<modulus_bit_length>::cipher_limbs> PaillierMathCore<modulus_bit_length>::encrypt(std::span<const mp_limb_t, plain_limbs> plaintext, const PublicKeyLimbs& pub_key) {
    sec_array_t<mp_limb_t, plain_limbs> r{};
    RNGUtils::generate_in_field<plain_limbs>(pub_key.modulus, r);

    sec_array_t<mp_limb_t, cipher_limbs> r_to_n_mod_n2{};
    GMPSecureWrapper::powm(
        r, 
        pub_key.modulus, 
        pub_key.modulus_squared, 
        r_to_n_mod_n2
    );

    sec_array_t<mp_limb_t, cipher_limbs> mn{};
    GMPSecureWrapper::mul(
        plaintext,
        pub_key.modulus,
        mn
    );

    sec_array_t<mp_limb_t, cipher_limbs> g_to_m_mod_n2{};
    GMPSecureWrapper::add_1(
        mn,
        static_cast<mp_limb_t>(1),
        g_to_m_mod_n2
    );

    sec_array_t<mp_limb_t, 2 * cipher_limbs> g_to_m_times_r_to_n{};
    GMPSecureWrapper::mul(
        r_to_n_mod_n2,
        g_to_m_mod_n2,
        g_to_m_times_r_to_n
    );

    GMPSecureWrapper::mod(
        g_to_m_times_r_to_n,
        pub_key.modulus_squared
    );

    // need to now take cipher bits of product_big (div remainder) as result
    array_t<mp_limb_t, cipher_limbs> result_limbs;
    
    for (size_t idx = 0; idx < result_limbs.size(); ++idx)
        result_limbs[idx] = g_to_m_times_r_to_n[idx];

    return result_limbs;
};


template <size_t modulus_bit_length>
sec_array_t<mp_limb_t, PaillierMathCore<modulus_bit_length>::plain_limbs> PaillierMathCore<modulus_bit_length>::decrypt(std::span<const mp_limb_t, cipher_limbs> ciphertext, const KeyPairLimbs& key_pair) {
    array_t<mp_limb_t, cipher_limbs> c_to_lambda_mod_n2{};
    GMPSecureWrapper::powm(
        ciphertext,
        key_pair.priv_key.lcm,
        key_pair.pub_key.modulus_squared,
        c_to_lambda_mod_n2
    );

    array_t<mp_limb_t, cipher_limbs> inter_sub_L_of_c_to_lambda{};
    GMPSecureWrapper::sub_1(
        c_to_lambda_mod_n2, 
        static_cast<mp_limb_t>(1),
        inter_sub_L_of_c_to_lambda
    );

    array_t<mp_limb_t, cipher_limbs> L_of_c_to_lambda{};
    GMPSecureWrapper::div_mod(
        inter_sub_L_of_c_to_lambda,
        key_pair.pub_key.modulus,
        L_of_c_to_lambda
    );

    sec_array_t<mp_limb_t, plain_limbs + cipher_limbs> L_times_mul_inv{};
    GMPSecureWrapper::mul(
        L_of_c_to_lambda,
        key_pair.priv_key.mul_inv,
        L_times_mul_inv
    );

    GMPSecureWrapper::mod(
        L_times_mul_inv,
        key_pair.pub_key.modulus
    );

    // need to now take plain bits of product_big (div remainder) as result
    sec_array_t<mp_limb_t, plain_limbs> result_limbs;
    
    for (size_t idx = 0; idx < result_limbs.size(); ++idx)
        result_limbs[idx] = L_times_mul_inv[idx];

    return result_limbs;
};

template <size_t modulus_bit_length>
array_t<mp_limb_t, PaillierMathCore<modulus_bit_length>::cipher_limbs> PaillierMathCore<modulus_bit_length>::add(std::span<const mp_limb_t, cipher_limbs> ciphertext1, std::span<const mp_limb_t, cipher_limbs> ciphertext2, const PublicKeyLimbs& pub_key) {
    array_t<mp_limb_t, 2 * cipher_limbs> ciphers_mul{};
    GMPSecureWrapper::mul(
        ciphertext1,
        ciphertext2,
        ciphers_mul 
    );

    GMPSecureWrapper::mod(
        ciphers_mul,
        pub_key.modulus_squared
    );

    array_t<mp_limb_t, cipher_limbs> result_limbs;
    
    for (size_t idx = 0; idx < result_limbs.size(); ++idx)
        result_limbs[idx] = ciphers_mul[idx];

    return result_limbs;
}

template <size_t modulus_bit_length>
array_t<mp_limb_t, PaillierMathCore<modulus_bit_length>::cipher_limbs> PaillierMathCore<modulus_bit_length>::add_plain(std::span<const mp_limb_t, cipher_limbs> ciphertext, std::span<const mp_limb_t, plain_limbs> plaintext, const PublicKeyLimbs& pub_key) {
    sec_array_t<mp_limb_t, cipher_limbs> mn{};
    GMPSecureWrapper::mul(
        plaintext,
        pub_key.modulus,
        mn
    );

    sec_array_t<mp_limb_t, cipher_limbs> g_to_m_mod_n2{};
    GMPSecureWrapper::add_1(
        mn,
        static_cast<mp_limb_t>(1),
        g_to_m_mod_n2
    );

    return add(ciphertext, g_to_m_mod_n2, pub_key);
}

template <size_t modulus_bit_length>
array_t<mp_limb_t, PaillierMathCore<modulus_bit_length>::cipher_limbs> PaillierMathCore<modulus_bit_length>::multiply_scalar(std::span<const mp_limb_t, cipher_limbs> ciphertext, std::span<const mp_limb_t, plain_limbs> scalar, const PublicKeyLimbs& pub_key) {
    sec_array_t<mp_limb_t, cipher_limbs> cipher_pow_k_mod_n2{};
    GMPSecureWrapper::powm(
        ciphertext,
        scalar,
        pub_key.modulus_squared,
        cipher_pow_k_mod_n2
    );

    return cipher_pow_k_mod_n2;
}

}

#endif
