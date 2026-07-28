import numpy as np

dataset_shape = (10_000, 3)
dataset_filepath = "rgb_10k.bin"

rgb_dataset = np.random.randint(0, 256, dataset_shape)
rgb_dataset.astype(np.float32).tofile(dataset_filepath)

print("Mean of dataset: ", np.mean(rgb_dataset, axis=0))
