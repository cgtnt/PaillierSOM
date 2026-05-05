#include "math_util.h"

void PrimeUtils::generate_prime(RandomNumberGenerator& rng, size_t bit_length, mpz_t prime, int prime_test_reps) {
    size_t byte_length = WordUtils::get_byte_length(bit_length);
    vector_t<uint8_t> buffer(byte_length, 0);

    mpz_t candidate;
    mpz_init(candidate);

    while (!is_prime(candidate, prime_test_reps)) {
        rng.generate(buffer);

        // force highest significant bit to be 1 to ensure prime is actually of given bit_length
        // force lowest bit to 1 since even numbers arent prime
        buffer[0] = buffer[0] | 0x80;
        buffer[byte_length - 1] = buffer[byte_length - 1] | 0x01;

        GMPSerializer::to_mpz(buffer, candidate, WordOrder::MSB);
    }
    
    mpz_set(prime, candidate);
    
    mpz_clear(candidate);
}

// wrapper for mpz primality test function
bool PrimeUtils::is_prime(const mpz_t candidate, int rabin_miller_reps) {
    int res = mpz_probab_prime_p(candidate, rabin_miller_reps);
    return res > 0;
}
