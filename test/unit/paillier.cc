#include <gtest/gtest.h>

#include "paillier/paillier.h"
#include "som/coordinator.h"
#include "som/data_host.h"

TEST (PaillierCryptosystemTests, EncRoundTrip) {
    auto keypair = Paillier::generate_keypair();

    Paillier::Encryptor encryptor(keypair.pub_key);
    Paillier::Decryptor decryptor(keypair);

    std::array<uint8_t, Paillier::plain_bytes> block_1{};
    block_1[0] = 1;
    block_1[1] = 255;
    auto enc_block_1 = encryptor.encrypt(block_1);

    auto dec_block_1 = decryptor.decrypt(enc_block_1);

    EXPECT_EQ(dec_block_1, block_1);
}

TEST (PaillierCryptosystemTests, AdditionOfEncs) {
    auto keypair = Paillier::generate_keypair();

    Paillier::Encryptor encryptor(keypair.pub_key);
    Paillier::HomomorphicEvaluator evaluator(keypair.pub_key);
    Paillier::Decryptor decryptor(keypair);

    std::array<uint8_t, Paillier::plain_bytes> block_1{};
    block_1[0] = 1;
    block_1[1] = 255;
    auto enc_block_1 = encryptor.encrypt(block_1);

    std::array<uint8_t, Paillier::plain_bytes> block_2{};
    block_2[1] = 1;
    auto enc_block_2 = encryptor.encrypt(block_2);
    
    auto enc_res = evaluator.add(enc_block_1, enc_block_2);

    std::array<uint8_t, Paillier::plain_bytes> expected_res{};
    expected_res[0] = 1;
    expected_res[2] = 1;

    auto dec_res = decryptor.decrypt(enc_res);

    EXPECT_EQ(dec_res, expected_res);
}

TEST (PaillierCryptosystemTests, AdditionToPlain) {
    auto keypair = Paillier::generate_keypair();

    Paillier::Encryptor encryptor(keypair.pub_key);
    Paillier::HomomorphicEvaluator evaluator(keypair.pub_key);
    Paillier::Decryptor decryptor(keypair);

    std::array<uint8_t, Paillier::plain_bytes> block_1{};
    block_1[0] = 1;
    block_1[1] = 255;

    std::array<uint8_t, Paillier::plain_bytes> block_2{};
    block_2[1] = 1;
    auto enc_block_2 = encryptor.encrypt(block_2);
    
    auto enc_res = evaluator.add_plain(enc_block_2, block_1);

    std::array<uint8_t, Paillier::plain_bytes> expected_res{};
    expected_res[0] = 1;
    expected_res[2] = 1;

    auto dec_res = decryptor.decrypt(enc_res);

    EXPECT_EQ(dec_res, expected_res);
}


TEST(PaillierBitPackingTests, RoundTripCrossBlock) {
    std::vector<uint64_t> values_to_pack(500, 0x0000000000014077);
    size_t bits_to_pack = 17;

    std::vector<uint8_t> packed(Paillier::plain_bytes * 5, 0);

    PaillierBitPacker packer(packed, PAILLIER_PACKING_BITS_PER_BLOCK);

    for (auto&& val : values_to_pack)
        packer.pack_next(val, bits_to_pack);

    std::vector<uint64_t> values_unpacked;
    values_unpacked.reserve(values_to_pack.size());

    PaillierBitUnpacker unpacker(packed, PAILLIER_PACKING_BITS_PER_BLOCK);

    for (size_t i = 0; i < values_to_pack.size(); ++i)
        values_unpacked.push_back(unpacker.unpack_next(bits_to_pack));

    EXPECT_EQ(values_to_pack, values_unpacked);
}

TEST(EncryptedUpdateAccumulatorTests, Trivial) {
    auto keypair = Paillier::generate_keypair();
    Paillier::HomomorphicEvaluator evaluator(keypair.pub_key);
    Paillier::Encryptor encryptor(keypair.pub_key);
    Paillier::Decryptor decryptor(keypair);

    EncryptedUpdateAccumulator accumulator(2);

    std::array<uint8_t, Paillier::plain_bytes> block_1_1{};
    std::array<uint8_t, Paillier::plain_bytes> block_2_1{};

    block_1_1[0] = 1;
    block_2_1[0] = 255;

    std::array<uint8_t, Paillier::plain_bytes> block_1_2{};
    std::array<uint8_t, Paillier::plain_bytes> block_2_2{};

    block_1_2[0] = 1;
    block_2_2[0] = 1;

    auto enc_block_1_1 = encryptor.encrypt(block_1_1);
    auto enc_block_2_1 = encryptor.encrypt(block_2_1);
    auto enc_block_1_2 = encryptor.encrypt(block_1_2);
    auto enc_block_2_2 = encryptor.encrypt(block_2_2);

    accumulator.add_block(0, enc_block_1_1, evaluator);
    accumulator.add_block(0, enc_block_1_2, evaluator);
    accumulator.add_block(1, enc_block_2_1, evaluator);
    accumulator.add_block(1, enc_block_2_2, evaluator);

    auto res = accumulator.get_accumulator(); 
    
    std::array<uint8_t, Paillier::cipher_bytes> res_block_1_enc{};
    std::array<uint8_t, Paillier::cipher_bytes> res_block_2_enc{};

    std::memcpy(res_block_1_enc.data(), res.data(), Paillier::cipher_bytes);
    std::memcpy(res_block_2_enc.data(), res.data() + Paillier::cipher_bytes, Paillier::cipher_bytes);

    auto res_block_1 = decryptor.decrypt(res_block_1_enc);
    auto res_block_2 = decryptor.decrypt(res_block_2_enc);

    EXPECT_EQ(res_block_1[0], 2);

    EXPECT_EQ(res_block_2[0], 0);
    EXPECT_EQ(res_block_2[1], 1);
}