import numpy as np
import imageio
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

gt = imageio.imread('./docs/3402-fig2-c.bmp')
das = imageio.imread('./docs/3402-fig2-a.bmp')
yl = imageio.imread('./docs/3402-fig2-b.bmp')

for img in [das, yl]:
    print(np.round(psnr(gt, img), 2))

for img in [das, yl]:
    print(np.round(ssim(gt, img)*100, 2))
