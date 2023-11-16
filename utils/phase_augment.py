import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import random
from model.beamform import linear_1d


class RandomHorizontalLineShift(object):
    def __init__(self, max_shift, affected_lines=None):
        self.max_shift = max_shift
        self.affected_lines = affected_lines

    def __call__(self, img):

        img = np.array(img)
        h, w, c = img.shape

        self.affected_lines = min(h, self.affected_lines) if self.affected_lines else h//2

        # Randomly select the shift amount
        shift_amounts = np.random.randint(-self.max_shift, self.max_shift + 1, self.affected_lines)

        for ch in range(c):
            # Randomly select the y-coordinate of the horizontal line to shift
            ys = np.random.randint(0, h, self.affected_lines)

            for y, shift in zip(ys, shift_amounts):
                if shift != 0:
                    img[y, :, ch] = np.roll(img[y, :, ch], shift)

        return img

class GeometricShift(object):
    def __init__(self, scale, coords):
        self.scale = scale
        self.coords = coords

    def __call__(self, img):

        img = np.array(img)
        h, w, c = img.shape

        # choose shift map
        shift_map = np.zeros_like(img)
        shift_map = self.create_quadrant_map(shift_map)

        # prepare coordinates
        tx_coords = np.linspace(self.coords.min(), self.coords.max(), w, dtype=float)
        idcs = np.arange(len(tx_coords))[None, :, None]
        idcs = np.tile(idcs, (h, 1, c)).astype(int)
        
        # shift indices
        shift_idcs = (idcs+shift_map).swapaxes(0, -1)

        # interpolate
        shifted_img = self.shift(img.swapaxes(0, -1), shift_idcs)

        return shifted_img.swapaxes(0, -1)

    def create_quadrant_map(self, arr, size=2):
        
        # reset
        arr[arr != 0] = 0

        # place quadrant
        h, w = arr.shape[:2]
        arr[h//size:, w//size:] = 1
        arr[:h//size, :w//size] = 1

        return arr

    def shift(self, signal, indices):

        c, h, w = signal.shape

        shift_map = np.ones((h, w, c)).astype(int) * int(self.scale)

        # Calculate the floor indices
        indices_floor = np.floor(indices).astype(int)

        # Calculate the fractional part
        alpha = indices - indices_floor

        # Adjust indices for boundary conditions
        indices_floor = np.clip(indices_floor, 0, h - 2)

        # Initialize an array for interpolated signals
        interpolated_signal = np.zeros(signal.shape)

        # Linear interpolation
        for ch in range(c):
            for col in range(w):
                interpolated_signal[ch, :, col] = (1 - alpha[ch, :, col]) * signal[ch, indices_floor[ch, :, col], col] + alpha[ch, :, col] * signal[ch, indices_floor[ch, :, col] + 1, col]

        return interpolated_signal

class PhaseShifter(object):
    def __init__(self, coords, max_shift=None):
        self.coords = coords
        self.max_shift = max_shift

    def __call__(self, img):
        
        b, a, h, w, c = img.shape if len(img.shape) == 5 else (1, *img.shape)
        img = img.flatten(0, 1) if len(img.shape) == 5 else img

        # choose shift map
        shift_map = torch.zeros_like(img[0, 0])
        for _ in range(3):
            if random.random() < .5:
                prand_map = self.create_random_map(shift_map.clone(), max_shift=self.max_shift)
                shift_map += self.create_random_map(shift_map.clone(), max_shift=self.max_shift)
                shift_map[prand_map<.9*self.max_shift] = 0
            if random.random() < .5:
                shift_map += self.create_square_map(shift_map.clone(), max_shift=self.max_shift)
            if random.random() < 0:#.5:
                shift_map += self.create_gauss_map(shift_map.clone(), max_shift=self.max_shift)

        # prepare coordinates
        tx_coords = torch.linspace(self.coords.min(), self.coords.max(), w, dtype=float)
        idcs = torch.arange(len(tx_coords))[None, :, None].to(img.device)
        idcs = torch.tile(idcs, (h, 1, c)).long()
        
        # shift indices
        shift_idcs = (idcs+shift_map).swapaxes(0, -1)

        # interpolate
        shifted_img = linear_1d(img, shift_idcs.swapaxes(0, -1)[None].repeat(b*a,1,1,1))   #(signal, indices)

        return shifted_img.view(b, a, h, w, c), shift_map[None, None, None]

    def create_square_map(self, shift_map, rel_size=None, max_shift=None):

        h, w = shift_map.shape[:2]
        rel_size = rel_size if rel_size else int(torch.randint(low=1, high=min(h, w)//10, size=(1,)))
        max_shift = min(h, w)//rel_size if max_shift is None else int(max_shift) 
        shift = int(torch.randint(low=-max_shift, high=+max_shift, size=(1,))) if max_shift != 0 else 0
        
        # reset
        shift_map = torch.zeros_like(shift_map)

        # place quadrant
        shift_map[h//rel_size:, w//rel_size:] = shift
        shift_map[:h//rel_size, :w//rel_size] = shift

        return shift_map

    def create_lines_map(self, shift_map, max_shift=None, line_len=None):

        h, w = shift_map.shape[:2]
        shift = int(torch.randint(low=-int(max_shift), high=+int(max_shift), size=(1,)))
        
        # reset
        shift_map = torch.zeros_like(shift_map)

        # place line
        for _ in range(50):
            i = int(torch.randint(low=0, high=h, size=(1,)))
            j = int(torch.randint(low=0, high=w, size=(1,)))
            line_len = line_len if line_len else int(torch.randint(low=1, high=w//10, size=(1,)))
            shift_map[i, j:j+line_len] = shift

        return shift_map

    def create_random_map(self, shift_map, max_shift=None):
        
        shift_map = torch.zeros_like(shift_map)
        if max_shift != 0: shift_map = shift_map.uniform_(-max_shift, +max_shift)

        return shift_map

    def create_gauss_map(self, shift_map, max_shift=None):
        
        shift_map = torch.zeros_like(shift_map)
        from utils.gaussian2d_blur import gaussian2d_kernel
        sigma = int(torch.randint(low=1, high=15, size=(1,)))
        k_size = 2 * int((3 * sigma)+1) + 1
        gaussian = gaussian2d_kernel(kernel_size=k_size, sigma=sigma)
        shift = int(torch.randint(low=-int(max_shift), high=+int(max_shift), size=(1,)))
        gaussian /= gaussian.max() * shift 

        h, w = shift_map.shape[:2]
        i = int(torch.randint(low=k_size//2, high=h-k_size//2, size=(1,)))
        j = int(torch.randint(low=k_size//2, high=w-k_size//2, size=(1,)))
        shift_map[i-k_size//2:i+k_size//2+1, j-k_size//2:j+k_size//2+1] = gaussian

        return shift_map


if __name__ == '__main__':

    # Example usage in a data transformation pipeline
    transform = transforms.Compose([
        RandomHorizontalLineShift(max_shift=3),  # Adjust max_shift as needed
        transforms.ToTensor(),
    ])

    image = np.array(Image.open("./magnitude_sgspcn_rf.png"))

    augmented_image = transform(image.copy())

    import matplotlib.pyplot as plt
    figs, axs = plt.subplots(2, 1)
    axs[0].imshow(torch.tensor(image))
    axs[1].imshow(augmented_image.permute(1,2,0))
    plt.show()
