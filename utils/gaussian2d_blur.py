import math
import torch
import torch.nn.functional as F


def gaussian2d_kernel(kernel_size=5, sigma=1.0):
    kernel = torch.Tensor([[math.exp(-((x - kernel_size//2) ** 2 + (y - kernel_size//2)**2) / (2*sigma**2)) 
                                for x in range(kernel_size)] for y in range(kernel_size)])
    return kernel / kernel.sum()

def gaussian2d_blur(image, kernel_size=5, sigma=1.0):
    c = image.shape[1]
    kernel = gaussian2d_kernel(kernel_size, sigma)[None, None, ...].to(image.device)
    return F.conv2d(image, kernel.repeat(c, c, 1, 1), padding=kernel_size//2)


if __name__ == '__main__':

    image = torch.randn(3, 2, 256, 256)  # Example 3-channel image
    blurred_image = gaussian2d_blur(image, kernel_size=5, sigma=1.0)
