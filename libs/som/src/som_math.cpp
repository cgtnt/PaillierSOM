#include "../include/som/som_math.h"

#include <random>

constexpr float ZERO_EPSILON_THRESHOLD = 1e-7f;

inline bool is_zero(float num)
{
    return std::fabs(num) < ZERO_EPSILON_THRESHOLD;
}

ModelUpdate::ModelUpdate(size_t num_centroids, size_t vec_dim)
{
    sums.resize(num_centroids * vec_dim, 0);
    counts.resize(num_centroids, 0);
}

void BatchTrainingPolicy::update_model(MatrixView<float> model, const ModelUpdate &update)
{
    size_t vec_dim = model.get_vec_dim();
    size_t x_dim = model.get_x_dim();
    size_t y_dim = model.get_y_dim();

    MatrixView<const float> sums_view(x_dim, y_dim, vec_dim, update.sums);
    MatrixView<const float> counts_view(x_dim, y_dim, 1, update.counts);

    for (size_t x = 0; x < x_dim; ++x)
    {
        for (size_t y = 0; y < y_dim; ++y)
        {
            auto model_vec = model.get_vec(x, y);
            auto sums_vec = sums_view.get_vec(x, y);
            auto count = counts_view.get_vec(x, y)[0];

            if (is_zero(count))
                continue;

            for (size_t v_idx = 0; v_idx < vec_dim; ++v_idx)
                model_vec[v_idx] = sums_vec[v_idx] / count;
        }
    }
}

void ModelUpdate::clear()
{
    std::ranges::fill(sums, 0);
    std::ranges::fill(counts, 0);
}

float EuclideanSquaredDistance::calculate(std::span<const float> a, std::span<const float> b) noexcept
{
    float dist = 0;

    for (size_t i = 0; i < a.size(); ++i)
    {
        float coor_diff = a[i] - b[i];
        dist += coor_diff * coor_diff;
    }

    return dist;
}

float EuclideanDistance::calculate(std::span<const float> a, std::span<const float> b) noexcept
{
    float dist_sqr = 0;

    for (size_t i = 0; i < a.size(); ++i)
    {
        float coor_diff = a[i] - b[i];
        dist_sqr += coor_diff * coor_diff;
    }

    return std::sqrt(dist_sqr);
}

void bounded_random_model_init(std::span<float> model, std::span<FeatureInfo> feature_infos)
{
    std::random_device rd;
    std::mt19937 engine(rd());

    std::vector<std::uniform_real_distribution<float>> feature_distributions;
    auto features_count = feature_infos.size();

    for (auto &&info : feature_infos)
        feature_distributions.emplace_back(info.min_value, info.max_value);

    for (size_t i = 0; i < model.size(); ++i)
        model[i] = feature_distributions[i % features_count](engine);
}
