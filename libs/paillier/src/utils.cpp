#include "utils.h"

#include <random>

void detail::RNGUtils::generate_random(std::span<mp_limb_t> buffer) {
    std::random_device rd;   
    std::mt19937 prng(rd());

    for (size_t word_idx = 0; word_idx < buffer.size(); ++word_idx) {
        buffer[word_idx] = 0;

        for (size_t offset_idx = 0; offset_idx < sizeof(mp_limb_t) / 4; ++offset_idx) 
            buffer[word_idx] = buffer[word_idx] | (prng() << (offset_idx * 32));
    }
};

bool detail::RNGUtils::is_prime(const mpz_t candidate, int rabin_miller_reps) {
    int res = mpz_probab_prime_p(candidate, rabin_miller_reps);
    return res > 0;
}

void detail::GMPSecureWrapper::powm(std::span<const mp_limb_t> base, std::span<const mp_limb_t> exponent, std::span<const mp_limb_t> modulo, std::span<mp_limb_t> res_out) {
    size_t exponent_bit_length = WordUtils::get_bit_length<mp_limb_t>(exponent.size());

    sec_vector_t<mp_limb_t> scratch_mem(mpn_sec_powm_itch(base.size(), exponent_bit_length, modulo.size()));  

    mpn_sec_powm(
        res_out.data(),
        base.data(), base.size(),
        exponent.data(), exponent_bit_length,
        modulo.data(), modulo.size(),
        scratch_mem.data()
    );
}

void detail::GMPSecureWrapper::mul(std::span<const mp_limb_t> first, std::span<const mp_limb_t> second, std::span<mp_limb_t> res_out) {
    sec_vector_t<mp_limb_t> scratch_mem(mpn_sec_mul_itch(first.size(), second.size()));

    mpn_sec_mul(
        res_out.data(),
        first.data(), first.size(),
        second.data(), second.size(),
        scratch_mem.data()
    );
}

void detail::GMPSecureWrapper::mod(std::span<mp_limb_t> numerator_res_out, std::span<const mp_limb_t> denominator) {
    sec_vector_t<mp_limb_t> scratch_mem(mpn_sec_div_r_itch(numerator_res_out.size(), denominator.size()));

    mpn_sec_div_r(
        numerator_res_out.data(), numerator_res_out.size(),
        denominator.data(), denominator.size(),
        scratch_mem.data()
    );
}

void detail::GMPSecureWrapper::add_1(std::span<const mp_limb_t> first, mp_limb_t second, std::span<mp_limb_t> res_out) {
    sec_vector_t<mp_limb_t> scratch_mem(mpn_sec_add_1_itch(first.size()));

    mpn_sec_add_1(
        res_out.data(),
        first.data(), first.size(),
        second,
        scratch_mem.data()
    );
}

void detail::GMPSecureWrapper::sub_1(std::span<const mp_limb_t> first, mp_limb_t second, std::span<mp_limb_t> res_out) {
    sec_vector_t<mp_limb_t> scratch_mem(mpn_sec_sub_1_itch(first.size()));

    mpn_sec_sub_1(
        res_out.data(),
        first.data(), first.size(),
        second, 
        scratch_mem.data()
    );
}

void detail::GMPSecureWrapper::div_mod(std::span<mp_limb_t> numerator_mod_res_out, std::span<const mp_limb_t> denominator, std::span<mp_limb_t> div_res_out) {
    sec_vector_t<mp_limb_t> scratch_mem(mpn_sec_div_qr_itch(numerator_mod_res_out.size(), denominator.size()));

    mpn_sec_div_qr(
        div_res_out.data(), 
        numerator_mod_res_out.data(), numerator_mod_res_out.size(),
        denominator.data(), denominator.size(),
        scratch_mem.data()
    );
}
