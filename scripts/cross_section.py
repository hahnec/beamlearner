import numpy as np
import imageio
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
plt.rc('text', usetex=True)

das = imageio.imread('./docs/3402-fig2-a.bmp')
yl = imageio.imread('./docs/3402-fig2-b.bmp')
gt = imageio.imread('./docs/3402-fig2-c.bmp')

sidx = 70
eidx = 88
arange = np.arange(sidx, eidx+1)
size = 1.1
figsize = [el*size for el in [5, 1.75]]
plt.figure(figsize=figsize)
vidx = 47
plt.plot(arange, gt[vidx, sidx:eidx+1]/gt[vidx, :].max(), c='#FF5733', label='GT by $\mathcal{D}(\mathbf{H},8)$')
for img, label, c, l in zip([das, yl], ['Traditional DAS', 'Learned $A(t,\\theta,r)$'], ['k', '#335EFF'], [':', '--']):
    plt.plot(arange, img[vidx, sidx:eidx+1]/img[vidx, :].max(), c=c, label=label, linestyle=l)
plt.xlabel('Lateral domain $\\theta$ [px]')
plt.ylabel('Norm. Amplitude [a.u.]', y=.35)
plt.xlim((sidx, eidx))
plt.ylim((-0.02, 1.04))
plt.legend()
plt.tight_layout()
plt.savefig('3402-fig2-d.eps')
plt.show()
