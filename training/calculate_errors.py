'''
Calculate the error statistics used by the MLQC algorithm to flag
bad data.
'''

from mlqc.QualityControl import predict_Tbs, unique_sfc_classes
from mlqc.sensors import SSMIS
from mlqc.datatools import MinMaxNormalizer
from mlqc.paths import model_path
import numpy as np
import xarray as xr
import torch

########################################################################

sensor = 'SSMIS'
satellite = 'F17'

#Data to calculate errors from. Default is the test data file.
input_file = f'training_data/{sensor}_{satellite}_testing_split.nc'
output_path = f'../src/mlqc/norm_params/{sensor}'
model_path = f'{model_path}/{sensor}'

########################################################################

torch.set_num_threads(8)

with xr.open_dataset(input_file) as f:
    Tbs = f.Tbs.values
    sfc = f.sfctype.values

normalizer = MinMaxNormalizer(sensor=sensor, satellite=satellite)
Tbs = normalizer.transform(Tbs)

Tbs_pred = predict_Tbs(
    sensor=sensor,
    satellite=satellite,
    Tbs=Tbs, 
    sfctype=sfc, 
    unique_classes=unique_sfc_classes,
    batch_size=1000, 
    model_path=model_path,
    verbose=True
)

norm_err = Tbs_pred - Tbs
err = normalizer.invert(Tbs_pred) - normalizer.invert(Tbs)

mean_err = np.mean(err, axis=0)
std_err  = np.std(err, axis=0)
mean_nerr = np.mean(norm_err, axis=0)
std_nerr = np.std(norm_err, axis=0)

np.save(f'{output_path}/err_mean.npy', mean_err)
np.save(f'{output_path}/err_std.npy',  std_err)
np.save(f'{output_path}/norm_err_mean', mean_nerr)
np.save(f'{output_path}/norm_err_std.npy', std_nerr)