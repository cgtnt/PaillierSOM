#ifndef PAILLIER_H_
#define PAILLIER_H_

#include <cstdint>
#include <span>
#include <gmpxx.h>

// TODO: loading keys from file, saving to file

#include "../../src/paillier_math_core.h"

// -- Public API --

template <size_t modulus_bit_length>
//requires (  ) // make sure modulus_bit_length is power of 2 (or 8)?
class PaillierAPI {
private:
    using MathCore = detail::PaillierMathCore<modulus_bit_length>;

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

    [[nodiscard]] static KeyPair generate_keypair();

    class Encryptor {
    private:
        MathCore::PublicKeyLimbs pub_key_;

    public:
        explicit Encryptor(const PublicKey& pub_key);

        array_t<uint8_t, cipher_bytes> encrypt(std::span<const uint8_t, plain_bytes> plaintext) const;
    };

    class Decryptor {
    private:
        MathCore::KeyPairLimbs key_pair_;

    public:
        explicit Decryptor(const KeyPair& keypair);

        sec_array_t<uint8_t, plain_bytes> decrypt(std::span<const uint8_t, cipher_bytes> ciphertext) const;
    };

    class HomomorphicEvaluator {
    private:
        MathCore::PublicKeyLimbs pub_key_;

    public:
        explicit HomomorphicEvaluator(const PublicKey& pub_key);
           
        array_t<uint8_t, cipher_bytes> add(std::span<const uint8_t, cipher_bytes> ciphertext1, std::span<const uint8_t, cipher_bytes> ciphertext2) const;
        array_t<uint8_t, cipher_bytes> add_plain(std::span<const uint8_t, cipher_bytes> ciphertext, std::span<const uint8_t, plain_bytes> plaintext) const;

        array_t<uint8_t, cipher_bytes> multiply_scalar(std::span<const uint8_t, cipher_bytes> ciphertext, std::span<const uint8_t, plain_bytes> scalar) const;
    };

private:
    static MathCore::PublicKeyLimbs make_public_key_limbs(const PublicKey& key);
    static MathCore::PrivateKeyLimbs make_private_key_limbs(const PrivateKey& key);
};


// ======== Definitions =========


template <size_t mod_bit_len>
PaillierAPI<mod_bit_len>::MathCore::PublicKeyLimbs PaillierAPI<mod_bit_len>::make_public_key_limbs(const PublicKey& key) {
    typename MathCore::PublicKeyLimbs key_limbs {
        .modulus = detail::GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, MathCore::plain_limbs>>(key.modulus),
        .modulus_squared = detail::GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, MathCore::cipher_limbs>>(key.modulus_squared),  
        .generator = detail::GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, MathCore::plain_limbs>>(key.generator)
    };

    return key_limbs;
}

template <size_t mod_bit_len>
PaillierAPI<mod_bit_len>::MathCore::PrivateKeyLimbs PaillierAPI<mod_bit_len>::make_private_key_limbs(const PrivateKey& key) {
    typename MathCore::PrivateKeyLimbs key_limbs {
        .lcm = detail::GMPSerializer::ct_bytes_to_limbs<sec_array_t<mp_limb_t, MathCore::plain_limbs>>(key.lcm),
        .mul_inv = detail::GMPSerializer::ct_bytes_to_limbs<sec_array_t<mp_limb_t, MathCore::plain_limbs>>(key.mul_inv)
    };

    return key_limbs;
}

template <size_t mod_bit_len>
PaillierAPI<mod_bit_len>::Encryptor::Encryptor(const PublicKey& pub_key) : 
    pub_key_(make_public_key_limbs(pub_key)) {};

template <size_t mod_bit_len>
PaillierAPI<mod_bit_len>::Decryptor::Decryptor(const KeyPair& keypair) : 
    key_pair_(
        make_public_key_limbs(keypair.pub_key),
        make_private_key_limbs(keypair.priv_key)
    ) {};

template <size_t mod_bit_len>
PaillierAPI<mod_bit_len>::HomomorphicEvaluator::HomomorphicEvaluator(const PublicKey& pub_key) : 
    pub_key_(make_public_key_limbs(pub_key)) {};

// template <size_t modulus_bit_length>
// PaillierAPI<modulus_bit_length>::PublicKey detail::PublicKeyLimbs<modulus_bit_length>::make_public_key() {
//     return {
//         .modulus = GMPSerializer::ct_limbs_to_bytes(modulus),
//         .modulus_squared = GMPSerializer::ct_limbs_to_bytes(modulus_squared),
//         .generator = GMPSerializer::ct_limbs_to_bytes(generator)
//     };
// }

// template <size_t modulus_bit_length>
// PaillierAPI<modulus_bit_length>::PrivateKey detail::PrivateKeyLimbs<modulus_bit_length>::make_private_key() {
//     return {
//         .lcm = GMPSerializer::ct_limbs_to_bytes(lcm),
//         .mul_inv = GMPSerializer::ct_limbs_to_bytes(mul_inv)
//     };
// }

template <size_t modulus_bit_length>
PaillierAPI<modulus_bit_length>::KeyPair PaillierAPI<modulus_bit_length>::generate_keypair() {
    auto key_pair_limbs = MathCore::generate_keypair();

    // TODO: change this to big endian at some point? would need converion functions betwene them then
    auto pub_key = PublicKey {
        .modulus = detail::GMPSerializer::ct_limbs_to_bytes<array_t<uint8_t, plain_bytes>>(key_pair_limbs.pub_key.modulus),
        .modulus_squared = detail::GMPSerializer::ct_limbs_to_bytes<array_t<uint8_t, cipher_bytes>>(key_pair_limbs.pub_key.modulus_squared),
        .generator = detail::GMPSerializer::ct_limbs_to_bytes<array_t<uint8_t, plain_bytes>>(key_pair_limbs.pub_key.generator)
    };

    auto priv_key = PrivateKey {
        .lcm = detail::GMPSerializer::ct_limbs_to_bytes<sec_array_t<uint8_t, plain_bytes>>(key_pair_limbs.priv_key.lcm),
        .mul_inv = detail::GMPSerializer::ct_limbs_to_bytes<sec_array_t<uint8_t, plain_bytes>>(key_pair_limbs.priv_key.mul_inv)
    };

    return KeyPair {
        .pub_key = std::move(pub_key),
        .priv_key = std::move(priv_key),
    };
};

template <size_t modulus_bit_length>
array_t<uint8_t, PaillierAPI<modulus_bit_length>::cipher_bytes> PaillierAPI<modulus_bit_length>::Encryptor::encrypt(std::span<const uint8_t, plain_bytes> plaintext) const {
    auto plaintext_limbs = detail::GMPSerializer::ct_bytes_to_limbs<sec_array_t<mp_limb_t, MathCore::plain_limbs>>(plaintext);
    auto result_limbs = MathCore::encrypt(plaintext_limbs, pub_key_);
    return detail::GMPSerializer::ct_limbs_to_bytes<array_t<uint8_t, cipher_bytes>>(result_limbs);
};


template <size_t modulus_bit_length>
sec_array_t<uint8_t, PaillierAPI<modulus_bit_length>::plain_bytes> PaillierAPI<modulus_bit_length>::Decryptor::decrypt(std::span<const uint8_t, cipher_bytes> ciphertext) const {
    auto ciphertext_limbs = detail::GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, MathCore::cipher_limbs>>(ciphertext);
    auto result_limbs = MathCore::decrypt(ciphertext_limbs, key_pair_);
    return detail::GMPSerializer::ct_limbs_to_bytes<sec_array_t<uint8_t, plain_bytes>>(result_limbs);
};

template <size_t modulus_bit_length>
array_t<uint8_t, PaillierAPI<modulus_bit_length>::cipher_bytes> PaillierAPI<modulus_bit_length>::HomomorphicEvaluator::add(std::span<const uint8_t, cipher_bytes> ciphertext1, std::span<const uint8_t, cipher_bytes> ciphertext2) const {
    auto ciphertext1_limbs = detail::GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, MathCore::cipher_limbs>>(ciphertext1);
    auto ciphertext2_limbs = detail::GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, MathCore::cipher_limbs>>(ciphertext2);
    auto result_limbs = MathCore::add(ciphertext1_limbs, ciphertext2_limbs, pub_key_);
    return detail::GMPSerializer::ct_limbs_to_bytes<array_t<uint8_t, cipher_bytes>>(result_limbs);
}

template <size_t modulus_bit_length>
array_t<uint8_t, PaillierAPI<modulus_bit_length>::cipher_bytes> PaillierAPI<modulus_bit_length>::HomomorphicEvaluator::add_plain(std::span<const uint8_t, cipher_bytes> ciphertext, std::span<const uint8_t, plain_bytes> plaintext) const {
    auto ciphertext_limbs = detail::GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, MathCore::cipher_limbs>>(ciphertext);
    auto plaintext_limbs = detail::GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, MathCore::plain_limbs>>(plaintext);
    auto result_limbs = MathCore::add_plain(ciphertext_limbs, plaintext_limbs, pub_key_);
    return detail::GMPSerializer::ct_limbs_to_bytes<array_t<uint8_t, cipher_bytes>>(result_limbs);
}

template <size_t modulus_bit_length>
array_t<uint8_t, PaillierAPI<modulus_bit_length>::cipher_bytes> PaillierAPI<modulus_bit_length>::HomomorphicEvaluator::multiply_scalar(std::span<const uint8_t, cipher_bytes> ciphertext, std::span<const uint8_t, plain_bytes> scalar) const {
    auto ciphertext_limbs = detail::GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, MathCore::cipher_limbs>>(ciphertext);
    auto scalar_limbs = detail::GMPSerializer::ct_bytes_to_limbs<array_t<mp_limb_t, MathCore::plain_limbs>>(scalar);
    auto result_limbs = MathCore::multiply_scalar(ciphertext_limbs, scalar_limbs, pub_key_);
    return detail::GMPSerializer::ct_limbs_to_bytes<array_t<uint8_t, cipher_bytes>>(result_limbs);
}

#endif
