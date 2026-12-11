#ifndef SOM_MATH_H_
#define SOM_MATH_H_

#include <algorithm>
#include <cmath>
#include <functional>
#include <span>
#include <vector>

#include "quantization.h"

template <typename T> class MatrixView
{
  private:
    size_t x_dim_, y_dim_, vec_dim_;
    std::span<T> data_;

    inline size_t get_idx_(size_t x, size_t y) const
    {
        return (x * y_dim_ + y) * vec_dim_;
    }

  public:
    MatrixView(size_t x_d, size_t y_d, size_t vec_d, std::span<T> data)
        : x_dim_(x_d), y_dim_(y_d), vec_dim_(vec_d), data_(data){};

    template <typename U>
    MatrixView(const MatrixView<U> &other)
        : x_dim_(other.get_x_dim()), y_dim_(other.get_y_dim()), vec_dim_(other.get_vec_dim()), data_(other.data()){};

    inline size_t get_x_dim() const
    {
        return x_dim_;
    }
    inline size_t get_y_dim() const
    {
        return y_dim_;
    }
    inline size_t get_vec_dim() const
    {
        return vec_dim_;
    }

    inline size_t size() const
    {
        return x_dim_ * y_dim_;
    }
    inline std::span<T> data() const
    {
        return data_;
    }

    inline std::span<T> get_vec(size_t x, size_t y) const
    {
        return data_.subspan(get_idx_(x, y), vec_dim_);
    }
};

struct EuclideanSquaredDistance
{
    static float calculate(std::span<const float> a, std::span<const float> b) noexcept;
};

struct EuclideanDistance
{
    static float calculate(std::span<const float> a, std::span<const float> b) noexcept;
};

struct ModelUpdate
{
    std::vector<float> sums;
    std::vector<float> counts;

    ModelUpdate() = default;
    ModelUpdate(size_t num_centroids, size_t vec_dim);

    void clear();
};

void bounded_random_model_init(std::span<float> model, std::span<FeatureInfo> feature_infos);

class BatchTrainingPolicy
{
  public:
    static void update_model(MatrixView<float> model, const ModelUpdate &update);

    template <typename DataProvider, typename DataDistanceMetric>
    static void train_update(
        MatrixView<const float> model, MatrixView<const float> neuron_dists, DataProvider &training_data_provider,
        float nbhd_radius, ModelUpdate &out,
        std::function<float(float, float)> nbhd_func = [](float dist, float inv_sq_sigma) {
            return std::exp(dist * inv_sq_sigma);
        })
    {
        auto x_dim = model.get_x_dim();
        auto y_dim = model.get_y_dim();
        auto vec_dim = model.get_vec_dim();
        auto num_centroids = model.size();

        ModelUpdate update_scratch_buffer(num_centroids, vec_dim);
        out.clear();

        MatrixView<float> temp_sums_view(x_dim, y_dim, vec_dim, update_scratch_buffer.sums);
        MatrixView<float> temp_counts_view(x_dim, y_dim, 1, update_scratch_buffer.counts);

        MatrixView<float> out_sums_view(x_dim, y_dim, vec_dim, out.sums);
        MatrixView<float> out_counts_view(x_dim, y_dim, 1, out.counts);

        auto data_point = training_data_provider.next_vec();
        while (data_point)
        {
            float min_dist = std::numeric_limits<float>::infinity();
            size_t bmu_x_idx = 0, bmu_y_idx = 0;

            // find BMU
            for (size_t x = 0; x < x_dim; ++x)
            {
                for (size_t y = 0; y < y_dim; ++y)
                {
                    auto centroid = model.get_vec(x, y);

                    auto dist = DataDistanceMetric::calculate(centroid, *data_point);
                    if (dist < min_dist)
                    {
                        min_dist = dist;
                        bmu_x_idx = x, bmu_y_idx = y;
                    }
                }
            }

            // add vec to bmu without applying nbhd function

            auto sum_to_update = temp_sums_view.get_vec(bmu_x_idx, bmu_y_idx);
            for (size_t v_idx = 0; v_idx < vec_dim; ++v_idx)
                sum_to_update[v_idx] += (*data_point)[v_idx];

            temp_counts_view.get_vec(bmu_x_idx, bmu_y_idx)[0] += 1;

            // read next data point
            data_point = training_data_provider.next_vec();
        }

        float inv_sq_sigma = -1 / (nbhd_radius * nbhd_radius);

        std::vector<float> thetas_scratch(num_centroids * num_centroids, 0);
        MatrixView<float> thetas_scratch_matrix(num_centroids, num_centroids, 1, thetas_scratch);

        // calculating theta matrix
        for (size_t row_x = 0; row_x < x_dim; ++row_x)
            for (size_t row_y = 0; row_y < y_dim; ++row_y)
            {
                size_t neuron_idx_1 = row_x * y_dim + row_y;

                for (size_t col_x = 0; col_x < x_dim; ++col_x)
                    for (size_t col_y = 0; col_y < y_dim; ++col_y)
                    {
                        size_t neuron_idx_2 = col_x * y_dim + col_y;
                        thetas_scratch_matrix.get_vec(neuron_idx_1, neuron_idx_2)[0] =
                            nbhd_func(neuron_dists.get_vec(neuron_idx_1, neuron_idx_2)[0], inv_sq_sigma);
                    }
            }

        // normalizing rows of theta matrix
        for (size_t row_x = 0; row_x < x_dim; ++row_x)
            for (size_t row_y = 0; row_y < y_dim; ++row_y)
            {
                size_t neuron_idx_1 = row_x * y_dim + row_y;

                float row_sum = 0;

                // sum all values in row
                for (size_t col_x = 0; col_x < x_dim; ++col_x)
                    for (size_t col_y = 0; col_y < y_dim; ++col_y)
                    {
                        size_t neuron_idx_2 = col_x * y_dim + col_y;
                        row_sum += thetas_scratch_matrix.get_vec(neuron_idx_1, neuron_idx_2)[0];
                    }

                // normalize each value in row
                for (size_t col_x = 0; col_x < x_dim; ++col_x)
                    for (size_t col_y = 0; col_y < y_dim; ++col_y)
                    {
                        size_t neuron_idx_2 = col_x * y_dim + col_y;
                        thetas_scratch_matrix.get_vec(neuron_idx_1, neuron_idx_2)[0] /= row_sum;
                    }
            }

        // applying nbhd function
        for (size_t src_x = 0; src_x < x_dim; ++src_x)
            for (size_t src_y = 0; src_y < y_dim; ++src_y)
            {
                float src_count = temp_counts_view.get_vec(src_x, src_y)[0];

                if (src_count == 0)
                    continue;

                auto src_sums = temp_sums_view.get_vec(src_x, src_y);

                for (size_t dest_x = 0; dest_x < x_dim; ++dest_x)
                    for (size_t dest_y = 0; dest_y < y_dim; ++dest_y)
                    {
                        size_t dist_idx_1 = src_x * y_dim + src_y;
                        size_t dist_idx_2 = dest_x * y_dim + dest_y;
                        float theta = thetas_scratch_matrix.get_vec(dist_idx_1, dist_idx_2)[0];

                        auto dest_sums = out_sums_view.get_vec(dest_x, dest_y);
                        auto dest_counts = out_counts_view.get_vec(dest_x, dest_y);

                        dest_counts[0] += src_count * theta;
                        for (size_t v_idx = 0; v_idx < vec_dim; ++v_idx)
                            dest_sums[v_idx] += src_sums[v_idx] * theta;
                    }
            }
    }
};

#endif
