#!/bin/env python3

import numpy as np
import somoclu

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model_file", default="model.csv", type=str, help="Path to SOM to visualize")

def main(args: argparse.Namespace):
    x_dim = 10
    y_dim = 10
    vec_dim = 3

    codebook_file = args.model_file + ".cb"

    model_csv = np.loadtxt(args.model_file, delimiter=",")
    np.savetxt(codebook_file, model_csv)

    som = somoclu.Somoclu(n_columns=x_dim, n_rows=y_dim)
    som.load_codebook(codebook_file)

    dummy = np.zeros((1, vec_dim))
    som.train(data=dummy, epochs=0)

    som.view_umatrix()

    som.view_component_planes()

if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)