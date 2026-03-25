import numpy as np
import matplotlib.pyplot as plt
from hw3 import load_and_center_dataset, get_covariance, get_eig, project_and_reconstruct_image, display_image

# Test PCA pipeline
X = load_and_center_dataset('celeba_60x50.npy')
S = get_covariance(X)
Lambda, U = get_eig(S, 50)

celeb_idx = 34  # pick any index between 0 and 99
x = X[celeb_idx]
x_fullres = np.load('celeba_218x178x3.npy')[celeb_idx]

reconstructed = project_and_reconstruct_image(x, U)
fig, ax1, ax2, ax3 = display_image(x_fullres, x, reconstructed)

plt.show()   # show the figure
