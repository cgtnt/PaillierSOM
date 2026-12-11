import matplotlib.pyplot as plt
import math
import numpy as np

AGGREGATIONS = 2_000_000
BLOCK_LENGTH = 4096

precisions = range(8, 64, 2)

agg_log = math.ceil(math.log2(AGGREGATIONS))
packaged_values = [math.floor(BLOCK_LENGTH / (agg_log + p)) for p in precisions]

fig, ax = plt.subplots()             # Create a figure containing a single Axes.

ax.set_title(f"Number of values for desired precision for {AGGREGATIONS} aggregations")

ax.set_xlabel("Precision")
ax.set_ylabel("Number of packed values")

ax.grid(True)
ax.bar(precisions, packaged_values, width=1, edgecolor="white", linewidth=0.7)  # Plot some data on the Axes.

ax.set(xticks=precisions, yticks=range(0, 260, 10))
ax.tick_params(axis='x', rotation=25)

plt.show()                           # Show the figure.
