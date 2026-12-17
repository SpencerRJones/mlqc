'''
calc_norm_params.py

Calculate normalization parameters from the training data. These is
essentially the min and max values of the Tbs. The surface code will
be given to the network using one-hot encoding.
'''

import numpy as np
import xarray as xr
from mlqc.datatools import norm_path

########################################################################

training_data_path = 'training_data'
sensor = 'SSMIS'
satellite = 'F17'

########################################################################

training_data_file = f'{training_data_path}/{sensor}_{satellite}_training_split.nc'
with xr.open_dataset(training_data_file) as f:
    Tbs_min = f.Tbs.min(axis=0).values
    Tbs_max = f.Tbs.max(axis=0).values

np.save(f'{norm_path}/{sensor}/Tbs_min.npy', Tbs_min)
np.save(f'{norm_path}/{sensor}/Tbs_max.npy', Tbs_max)