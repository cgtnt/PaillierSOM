#ifndef IO_UTILS_H_
#define IO_UTILS_H_

#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <vector>

constexpr size_t DEFAULT_BIN_READER_BUFFER_SIZE = 64 * 1024 * 1024; // desired size of buffer in num of bytes

class BinFileDatasetProvider
{
  private:
    size_t vec_dim_;

    std::string filepath_;
    std::ifstream file_;
    std::vector<float> buffer_;

    size_t current_vec_idx_ = 0;
    size_t current_vec_count_ = 0;

    bool load_next_chunk();

  public:
    BinFileDatasetProvider(size_t vec_dim, std::string_view filepath,
                           size_t buffer_size_b = DEFAULT_BIN_READER_BUFFER_SIZE);

    std::optional<std::span<const float>> next_vec();

    void reset();
};

#endif
