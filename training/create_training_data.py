'''
create_training_data.py

Script to create the training/testing/validation splits from the
raw Level 1C files for all supported sensors.
'''

import numpy as np
import xarray as xr
from mlqc import sensors
from mlqc.datatools import read_L1C
from mlqc.utils import attach_surface_type
import glob
from tqdm import tqdm

########################################################################
'''
General setup
'''

sensor = 'SSMIS'
satellite = 'F17'
l1c_path = f'/edata1/archive/GPM/1C_{satellite}_V7'
out_path = f'training_data'
start = None
end = '2016-04-01'
seed = 12345
nfiles = 200
frac_train = 0.8
frac_val   = 0.1
frac_test  = 0.1

########################################################################

sensors.check_sensor_is_supported(sensor)

if sensor == 'SSMIS':
    sensinfo = sensors.SSMIS(satellite=satellite)

#Random seed for reproducibility
np.random.seed(seed)

#Get list of files
flist = sorted(glob.glob(f'{l1c_path}/*/*/1C.{sensinfo.satellite}.{sensinfo.sensor_name}.*.HDF5'))

def file_date(f):
    d = f.split('/')[-1].split('.')[-4][:8]
    return np.datetime64(f'{d[:4]}-{d[4:6]}-{d[6:8]}')

if start is not None:
    start = np.datetime64(start, 'D')
    flist = [f for f in flist if file_date(f) >= start]

if end is not None:
    end = np.datetime64(end, 'D')
    flist = [f for f in flist if file_date(f) <= end]

flist = np.random.choice(flist, nfiles)

#Loop through files and get good quality data.
offset = 0
for i, ifile in enumerate(tqdm(flist, desc="Processing Files")):

    data = read_L1C(ifile, sensor=sensor)

    #Get only good quality data and reshape:
    goodqual = np.all(data['quality'] == 0, axis=2)
    if np.all(goodqual == False): continue #All pixels were bad, so skip this file
    data['lat'] = data['lat'][goodqual]
    data['lon'] = data['lon'][goodqual]
    data['scantime'] = data['scantime'][np.where(goodqual)[0]]
    data['Tbs'] = data['Tbs'][goodqual]

    #Check for NaNs (shouldn't be any if all good, but I've seen some)
    if np.any(np.isnan(data['Tbs'])): raise

    #Attach surface type to each pixel
    data['sfctype'] = attach_surface_type(
        lats=data['lat'], 
        lons=data['lon'], 
        time=data['scantime'], 
        sensor=sensor)

    npixs = data['lat'].size

    #Output as NetCDF
    ds = xr.Dataset(
        data_vars = {
            'lat': (['pixel'], data['lat']),
            'lon': (['pixel'], data['lon']),
            'scantime': (['pixel'], data['scantime']),
            'sfctype': (['pixel'], data['sfctype']),
            'Tbs': (['pixel','channel'], data['Tbs'])
        },
        coords = {
            'pixel': np.arange(offset,offset+npixs),
            'channel': np.arange(sensinfo.nchannels)
        }
    )
    offset += npixs

    if i == 0:
        ds_out = ds
    else:
        ds_out = xr.concat((ds_out, ds), dim='pixel')


#Create training/validation/testing splits
npixs = ds_out.sizes['pixel']

beg_train = 0
end_train = int(frac_train*npixs)
beg_val = end_train
end_val = beg_val + int(frac_val*npixs)
beg_test = end_val
end_test = npixs

train_ds = ds_out.isel(pixel=np.arange(beg_train,end_train))
val_ds = ds_out.isel(pixel=np.arange(beg_val,end_val))
test_ds = ds_out.isel(pixel=np.arange(beg_test,end_test))

#Free up some memory
del ds_out

#Fully shuffle the training split
rng = np.random.default_rng(seed=seed)
perm = rng.permutation(train_ds.sizes['pixel'])
train_ds = train_ds.isel(pixel=perm)
train_ds['original_index'] = (['pixel'], perm)
train_ds.coords['pixel'] = np.arange(train_ds.sizes['pixel'])


#Write out the datasets
print('Writing out datasets...')
train_ds.to_netcdf(f'{out_path}/{sensor}_{satellite}_training_split.nc', engine='netcdf4')
val_ds.to_netcdf(f'{out_path}/{sensor}_{satellite}_validation_split.nc', engine='netcdf4')
test_ds.to_netcdf(f'{out_path}/{sensor}_{satellite}_testing_split.nc', engine='netcdf4')

print('Done!')
