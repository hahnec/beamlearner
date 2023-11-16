import torch


class ArgsToTensor(object):
    def __call__(self, *args):
        return [torch.tensor(arg) for arg in args]


class NormalizeVol(object):
    def __init__(self):
        super(NormalizeVol, self).__init__()

    def __call__(self, waveform, *args, **kwargs):

        output = waveform/abs(waveform).max()

        if len(args) == 0 and len(kwargs) == 0:
            return output
        else:
            return output, *args, *kwargs
