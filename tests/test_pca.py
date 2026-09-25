import os
import sys

import numpy as np
import matplotlib.pyplot as plt

# Make the library in ../src importable and locate the dataset directory.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATASET = os.path.join(ROOT, "dataset")

from model import (
    load_and_center_dataset,
    get_covariance,
    get_eig,
    project_and_reconstruct_image,
    display_image,
)

# Run the full PCA pipeline on the low-resolution CelebA set.
X = load_and_center_dataset(os.path.join(DATASET, "celeba_60x50.npy"))
S = get_covariance(X)
Lambda, U = get_eig(S, 50)

celeb_idx = 25  # any index between 0 and 99
x = X[celeb_idx]
x_fullres = np.load(os.path.join(DATASET, "celeba_218x178x3.npy"))[celeb_idx]

reconstructed = project_and_reconstruct_image(x, U)
print(x_fullres.shape)      # should be (218, 178, 3)
print(x.shape)              # should be (3000,) from the low-res set
print(reconstructed.shape)  # should be (3000,)

fig, ax1, ax2, ax3 = display_image(x_fullres, x, reconstructed)
plt.show()
