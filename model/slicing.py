import torch


class Slicer(object):
    def __init__(self, in_channels, k, lateral_dim, slice_type='win', device='cpu'):
        """ class for extraction of k transducer features """

        self.in_channels = in_channels
        self.k = 2**4 if k is None else k
        # size k must not be greater than number of channels
        if self.in_channels > self.k:
            # select slicing operation
            if slice_type == 'top':
                self.feat_slicing = lambda x: torch.topk(x, k=self.k, dim=1)[0]
            elif slice_type == 'win':
                self.feat_slicing = WinK(in_channels, self.k, lateral_dim, device)

    def __call__(self, x):

        return self.feat_slicing(x) #+ x.mean(1, keepdim=True)


class WinK(object):
    def __init__(self, in_channels, k, lateral_dim, device='cpu'):

        self.in_channels = in_channels
        self.k = k
        self.kwin_index = torch.arange(self.k, dtype=int)
    
        # define starting index for window (rejecting boundaries from invalid indices)
        indices = torch.linspace(-self.k//2, self.in_channels+self.k//2, lateral_dim, dtype=int)
        indices[indices<0] = 0
        indices[indices>self.in_channels-self.k] = self.in_channels-self.k

        # stack window indices
        self.k_indices = (indices[None]+self.kwin_index[:, None])[None, ..., None].to(device)

    def __call__(self, x):
        """ slice tensor given sliding window indices """
        
        return torch.gather(x, 1, self.k_indices.repeat(x.shape[0], 1, 1, x.shape[-1]))
