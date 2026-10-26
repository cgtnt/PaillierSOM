#include "../include/io/io_utils.h"

BinFileDatasetProvider::BinFileDatasetProvider(size_t vec_dim, std::string_view filepath, size_t buffer_size_b)
    : vec_dim_(vec_dim), filepath_(std::string(filepath)), file_(filepath_, std::ios::binary)
{
    if (!file_.is_open())
        throw std::runtime_error("Failed to open file \"" + filepath_ + "\"");

    size_t vecs_per_chunk = buffer_size_b / (vec_dim_ * sizeof(float));
    buffer_.resize(vecs_per_chunk * vec_dim_);

    load_next_chunk();
}

bool BinFileDatasetProvider::load_next_chunk()
{
    if (file_.eof())
        return false;

    file_.read(reinterpret_cast<char *>(buffer_.data()), buffer_.size() * sizeof(float));

    size_t extracted_bytes = file_.gcount();

    if (extracted_bytes == 0)
        return false;

    if (extracted_bytes % sizeof(float) != 0)
        throw std::runtime_error("File \"" + filepath_ +
                                 "\" contains an invalid number of bytes (not "
                                 "divisble by size of \"float\")");

    size_t extracted_floats = extracted_bytes / sizeof(float);

    if (extracted_floats % vec_dim_ != 0)
        throw std::runtime_error("File \"" + filepath_ +
                                 "\" contains an invalid number of floats (not "
                                 "divisble by dimension of data vectors)");

    size_t extracted_vectors = extracted_floats / vec_dim_;

    current_vec_idx_ = 0;
    current_vec_count_ = extracted_vectors;

    return true;
}

std::optional<std::span<const float>> BinFileDatasetProvider::next_vec()
{
    if (current_vec_idx_ >= current_vec_count_)
        if (!load_next_chunk())
            return std::nullopt;

    size_t offset = current_vec_idx_++ * vec_dim_;
    return std::span<const float>(&buffer_[offset], vec_dim_);
}

void BinFileDatasetProvider::reset()
{
    file_.clear();
    file_.seekg(0, std::ios::beg);

    if (!load_next_chunk())
        throw std::runtime_error("Cannot reset. Failed to load data chunk from \"" + filepath_ + "\"");
}
