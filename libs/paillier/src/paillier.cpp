#include "paillier/paillier.h"

#include <random>

void detail::RNGUtils::RandomNumberGenerator::generate(std::span<mp_limb_t> buffer) {
    // TODO: rewrite to return limbs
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


void detail::RNGUtils::generate_in_field(std::span<mp_limb_t> bound, std::span<mp_limb_t> out) {   
    // RandomNumberGenerator::generate(out);   
   
    // TODO: delete this  use RNG above instead
    out[0] = static_cast<mp_limb_t>(2);

    // rejection sampling?
    // TODO: implement
    // strictly between 0 and bound !! 
}
