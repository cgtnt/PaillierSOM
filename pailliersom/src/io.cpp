#include "io.h"

#include <fstream>

std::ifstream file::open_read(std::string_view filepath)
{
    std::ifstream in_file;
    in_file.open(std::string(filepath));

    if (!in_file.is_open())
        throw std::runtime_error("Failed to open file \"" + std::string(filepath) + "\" for reading");

    return in_file;
}
std::ofstream file::open_write(std::string_view filepath)
{
    std::ofstream out_file;
    out_file.open(std::string(filepath));

    if (!out_file.is_open())
        throw std::runtime_error("Failed to open file \"" + std::string(filepath) + "\" for writing");

    return out_file;
}

Paillier::PublicKey file::load_paillier_pub_key(std::string_view filename)
{
    auto stream = file::open_read(filename);
    json j = json::parse(stream);

    auto modulus = j["modulus"].get<array_t<uint8_t, Paillier::plain_bytes>>();
    auto modulus_squared = j["modulus_squared"].get<array_t<uint8_t, Paillier::cipher_bytes>>();
    auto generator = j["generator"].get<array_t<uint8_t, Paillier::plain_bytes>>();

    return Paillier::PublicKey{.modulus = std::move(modulus),
                               .modulus_squared = std::move(modulus_squared),
                               .generator = std::move(generator)};
}
Paillier::PrivateKey file::load_paillier_priv_key(std::string_view filename)
{
    auto stream = file::open_read(filename);
    json j = json::parse(stream);

    auto lcm = j["lcm"].get<array_t<uint8_t, Paillier::plain_bytes>>();
    auto mul_inv = j["mul_inv"].get<array_t<uint8_t, Paillier::plain_bytes>>();

    return Paillier::PrivateKey{.lcm = std::move(lcm), .mul_inv = std::move(mul_inv)};
}

void file::store_paillier_pub_key(std::string_view filename, const Paillier::PublicKey &key)
{
    auto stream = file::open_write(filename);
    json j = key;
    stream << j.dump();
}
void file::store_paillier_priv_key(std::string_view filename, const Paillier::PrivateKey &key)
{
    auto stream = file::open_write(filename);
    json j = key;
    stream << j.dump();
}

CoordinatorConfig file::load_coordinator_config(std::string_view filename)
{
    try
    {
        return YAML::LoadFile(std::string(filename)).as<CoordinatorConfig>();
    }
    catch (const YAML::Exception& e)
    {
        // TODO: better error hnadling -> translate from YAML error
        throw std::runtime_error(std::string(e.what()));
    }
}
DataHostConfig file::load_data_host_config(std::string_view filename)
{
    try
    {
        return YAML::LoadFile(std::string(filename)).as<DataHostConfig>();
    }
    catch (const YAML::Exception& e)
    {
        // TODO: better error hnadling -> translate from YAML error
        throw std::runtime_error(std::string(e.what()));
    }
}

void file::store_model(std::string_view filepath, MatrixView<float> model)
{
    auto output = file::open_write(filepath);

    for (size_t x = 0; x < model.get_x_dim(); ++x)
    {
        for (size_t y = 0; y < model.get_y_dim(); ++y)
        {
            auto vec = model.get_vec(x, y);
            for (size_t i = 0; i < vec.size(); ++i)
                output << vec[i] << ((i + 1) % vec.size() == 0 ? "\n" : ",");
        }
    }
}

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
