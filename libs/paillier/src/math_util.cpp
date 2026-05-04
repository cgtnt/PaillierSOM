#include "math_util.h"

// FIXME:  make constant time
void PrimeUtils::generate_prime(RandomNumberGenerator& rng, size_t bit_length, mpz_t prime, int prime_test_reps) {
    vector_t<uint8_t> buffer;   // TODO: makesure buffer is of size bit_length
    mpz_t candidate;
    mpz_init(candidate);

    while (!is_prime(candidate, prime_test_reps)) {
        buffer.clear();
        // TODO: clear should zero it 
        rng.generate(buffer);
        // TODO: this should force highest significant bit to be 1 to ensure prime is actually of given bit_length
        GMPSerializer::to_mpz(buffer, candidate);
    }
    
    mpz_set(prime, candidate);
    
    mpz_clear(candidate);
}

// wrapper for mpz primality test function
bool PrimeUtils::is_prime(const mpz_t candidate, int rabin_miller_reps) {
    int res = mpz_probab_prime_p(candidate, rabin_miller_reps);
    return res > 0;
}

// FIXME:  have this take target length as param and output vector of exact length and run in constant time
template <typename vec_t>
vec_t GMPSerializer::to_vec(const mpz_t num, WordOrder vec_endianness) {
    constexpr size_t word_size = sizeof(vec_t::value_type);

    if (mpz_sgn(num) == 0)
        return vec_t(1, 0);

    // calculate size of vector
    size_t num_bits = mpz_sizeinbase(num, 2);
    size_t num_bytes = (num_bits / 8) + (num_bits % 8 > 0 ? 1 : 0);
    size_t num_words = (num_bytes / word_size) + (num_bytes % word_size > 0 ? 1 : 0);

    vec_t result(num_words, 0);
    size_t countp = 0;
    mpz_export(
        &result[0],
        &countp,
        static_cast<int>(vec_endianness),
        word_size,
        static_cast<int>(WordOrder::MSB),
        WORD_NUM_UNUSED_BITS,
        num
    );

    return result;
}
