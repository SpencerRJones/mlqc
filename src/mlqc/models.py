import numpy as np
import torch
from torch import nn

class ChannelPredictor(nn.Module):
    
    '''
    Central Neural Network architecture for predicting the Tb of the
    withheld channel from the other channels. 1 input layer, 1 output
    layer, and 2 hidden layers. Initialization values are:

    nchannels     | Number of channels that the sensor has
    nsurfacetypes | Number of unique surface classes. For one-hot
                    encoding, the number of additional features =
                    the number of unique classes.

    Length of the input vector for the NN is the number of channels - 1
    (one is withheld) + the number of unique surface classes.
    '''

    def __init__(self, nchannels, nsurfacetypes, hidden_size=256, output_size=1):
        input_size = nchannels - 1 + nsurfacetypes
        super(ChannelPredictor, self).__init__()
        self.l1 = nn.Linear(input_size, hidden_size)
        self.l2 = nn.Linear(hidden_size, hidden_size)
        self.l3 = nn.Linear(hidden_size, hidden_size)
        self.l4 = nn.Linear(hidden_size, output_size)
        self.actvn = nn.GELU()

    def forward(self, x):
        out = self.l1(x)
        out = self.actvn(out)
        out = self.l2(out)
        out = self.actvn(out)
        out = self.l3(out)
        out = self.actvn(out)
        out = self.l4(out)

        return out


