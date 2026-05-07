#include "paillier/paillier.h"

#include <random>

void SystemRandomNumberGenerator::generate(std::span<uint8_t> buffer) const {
    std::random_device rd;   
    std::mt19937 prng(rd());
    std::uniform_int_distribution<> dist(0, 255);

    for (size_t i = 0; i < buffer.size(); ++i)
        buffer[i] = static_cast<uint8_t>(dist(prng));
};

bool detail::RNGUtils::is_prime(const mpz_t candidate, int rabin_miller_reps) {
    int res = mpz_probab_prime_p(candidate, rabin_miller_reps);
    return res > 0;
}
