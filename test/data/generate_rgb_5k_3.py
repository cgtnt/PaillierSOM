import numpy as np

dataset_shape = (5_000, 3)
dataset_1_filepath = "rgb_5k_1.bin"
dataset_2_filepath = "rgb_5k_2.bin"
dataset_3_filepath = "rgb_5k_3.bin"

dataset_1 = np.random.randint(0, 256, dataset_shape)
dataset_1.astype(np.float32).tofile(dataset_1_filepath)

dataset_2 = np.random.randint(0, 256, dataset_shape)
dataset_2.astype(np.float32).tofile(dataset_2_filepath)

dataset_3 = np.random.randint(0, 256, dataset_shape)
dataset_3.astype(np.float32).tofile(dataset_3_filepath)

total_mean = (np.mean(dataset_1, axis=0) + np.mean(dataset_2, axis=0) + np.mean(dataset_3, axis=0)) / 3.0

print("Mean of dataset: ", total_mean)
