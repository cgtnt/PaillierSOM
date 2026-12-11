import numpy as np

num_samples = 10000
vec_dim = 3

data = np.random.rand(num_samples, vec_dim).astype(np.float32)

output_file = "rgb_dataset.bin"
data.tofile(output_file)
