'''
'''

import numpy as np
import xarray as xr
from .sensors import *
from .paths import norm_path
import torch
from torch.utils.data import Dataset

########################################################################

def extract_channel(Tbs, chan):
    if type(chan) not in [int, np.int32, np.int64]:
        raise TypeError(f'{chan=} must be integer type.')
    
    keep = np.ones(Tbs.shape[1], dtype=np.bool)
    keep[chan] = False

    return Tbs[:,keep], Tbs[:,[chan]]


########################################################################

def load_x(Tbs, sfctype, unique_classes):
    '''
    Create prediction tensor x from input tensors Tbs and
    sfctype. Output columns 0 to nchans-1 are Tb values and
    the rest of the columns are the one-hot encoding values
    for surface type.
    '''

    if len(Tbs) != len(sfctype):
        raise ValueError(f'Tbs and surface type must match along axis 0.')

    #One-hot encoding for surface classes
    nsfc_classes = len(unique_classes)
    idx = np.searchsorted(unique_classes, sfctype)
    x = np.eye(nsfc_classes, dtype=np.float32)[idx]
    x = torch.as_tensor(x)

    x = torch.cat([Tbs,x], axis=1)
    
    return x
    
########################################################################

class PairedTbSurfaceDataset(Dataset):
    def __init__(self, Tbs, sfctype, extract_chan=None):
        self.Tbs = torch.as_tensor(Tbs, dtype=torch.float32)
        self.sfc = torch.as_tensor(sfctype, dtype=torch.int32)
        assert self.Tbs.ndim == 2, \
            f'Tbs has unexpected shape. Should be [npixels,nchannels] but got {self.Tbs.shape}.'
        assert self.sfc.ndim == 1, \
            f'Sfctype has unexpected shape. Should be [npixels] but got {self.sfc.shape}.'
        assert len(self.Tbs) == len(self.sfc), \
            f'Length mismatch on first dimension. Tbs={len(self.Tbs)}, Sfctype={len(self.sfc)}.'

    def __len__(self):
        return len(self.Tbs)

    def __getitem__(self, idx):
        return self.Tbs[idx], self.sfc[idx]

########################################################################

class MinMaxNormalizer:
    def __init__(self, sensor, satellite, norm_path=norm_path, 
                 lowbound=-1, upbound=1,
                 ignore_nan=False, ignore_inf=False):
        self.min = np.load(f'{norm_path}/{sensor}/Tbs_min.npy')
        self.max = np.load(f'{norm_path}/{sensor}/Tbs_max.npy')
        self.a = lowbound
        self.b = upbound

    #(Set up handling of inf and nan later)

    def transform(self, x):
        return self.a + (x-self.min)*(self.b-self.a)/(self.max-self.min)

    def invert(self, x):
        return self.min + (self.max-self.min)*(x-self.a)/(self.b-self.a)

########################################################################

def read_L1C(file, sensor):

    '''
    Reads a GPM Level 1C File and orients the data into expected
    shapes for the MLQC model.
    '''

    def scantime2datetime(scantime):

        year, month, day, hour, minute, second = scantime
    
        year = year.astype('i')
        month = month.astype('i')
        day = day.astype('i')
        hour = hour.astype('i')
        minute = minute.astype('i')
        second = second.astype('i')
    
        datestr = [f'{year[i]}-{month[i]:02}-{day[i]:02}T{hour[i]:02}:{minute[i]:02}:{second[i]:02}'
                   for i in range(year.size)]
    
        date_array = np.array(datestr, dtype='datetime64[s]')
    
        return date_array
    
    
    check_sensor_is_supported(sensor)

    data = {}

    if sensor == 'SSMIS':
        '''
        nscans: generally around 3220
        npixs: 90
    
        Tb array will be set up as follows:
            Tbs =  [m x n], where m is the number of samples and n is the
                   number of channels (features)
            1-2:   19V and H
            3:     22V
            4-5:   37V and H
            6-9:   92V and H (high-frequency channels are double sampled)
            10-11: 150H
            12-13: 183+-1 H
            14-15: 183+-3 H
            16-17: 183+-7 H
        '''
        sens = SSMIS()
        tb_dim = sens.nchannels
        qual_dim = sens.nscangroups
        
        with xr.open_dataset(file, group='S1', decode_timedelta=False) as f:
            lat = f.Latitude.values
            lon = f.Longitude.values

        nscans, npixs = lat.shape
        Tbs = np.zeros([nscans,npixs,tb_dim], dtype=np.float32)
        qual = np.zeros([nscans,npixs,qual_dim], dtype=np.int32)

        with xr.open_dataset(file, group='S1', decode_timedelta=False) as f:
            qual[:,:,0] = f.Quality.values
            Tbs[:,:,0:2] = f.Tc[:,:,0:2].values #19V and H
            Tbs[:,:,2]   = f.Tc[:,:,2].values #23V

        with xr.open_dataset(file, group='S2', decode_timedelta=False) as f:
            qual[:,:,1] = f.Quality.values
            Tbs[:,:,3:5] = f.Tc.values #37V and H

        with xr.open_dataset(file, group='S3', decode_timedelta=False) as f:
            qual[:,:,2] = f.Quality[:,::2].values
            Tbs[:,:,9]  = f.Tc[:,0::2,0].values #150H
            Tbs[:,:,10] = f.Tc[:,1::2,0].values #150H
            Tbs[:,:,11] = f.Tc[:,0::2,1].values #183 +- 1H
            Tbs[:,:,12] = f.Tc[:,1::2,1].values #183 +- 1H
            Tbs[:,:,13] = f.Tc[:,0::2,2].values #183 +- 3H
            Tbs[:,:,14] = f.Tc[:,1::2,2].values #183 +- 3H
            Tbs[:,:,15] = f.Tc[:,0::2,3].values #183 +- 6H
            Tbs[:,:,16] = f.Tc[:,1::2,3].values #183 +- 6H

        with xr.open_dataset(file, group='S4', decode_timedelta=False) as f:
            qual[:,:,3] = f.Quality[:,::2].values
            Tbs[:,:,5] = f.Tc[:,0::2,0].values #91V
            Tbs[:,:,6] = f.Tc[:,1::2,0].values #91V
            Tbs[:,:,7] = f.Tc[:,0::2,1].values #91H
            Tbs[:,:,8] = f.Tc[:,1::2,1].values #91H

        with xr.open_dataset(file, group='S1/ScanTime', decode_timedelta=False) as f:
            scantime = (f.Year.values, f.Month.values, f.DayOfMonth.values, 
                        f.Hour.values, f.Minute.values, f.Second.values)

        #Change scan time format from L1C to datetime format for easier use
        scantime = scantime2datetime(scantime)

        data['nscans'] = nscans
        data['npixels'] = npixs
        data['lat'] = lat
        data['lon'] = lon
        data['scantime'] = scantime
        data['Tbs'] = Tbs
        data['quality'] = qual

    return data
    