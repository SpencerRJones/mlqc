import numpy as np
import glob
import pickle
from mlqc import sensors
from mlqc.datatools import (MinMaxNormalizer, read_L1C, 
                            extract_channel, load_x, PairedTbSurfaceDataset)
from mlqc.sfc import unique_sfc_classes, attach_surface_type
from mlqc.models import ChannelPredictor
from mlqc.paths import model_path, norm_path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

def QualityControl(sensor:             str, 
                   satellite:          str, 
                   files:              list, 
                   error_threshold:    float = 4.,
                   batch_size:         int = 1000, 
                   ncpus:              int = 8,
                   return_error:       bool = False,
                   save_path:          str = None,
                   verbose:            bool = False):

    '''
    Run the MLQC model on a GPM Level 1C file or on Tb and surface
    type dataset.

    Inputs:
        sensor             | Name of the sensor
        satellite          | Name of the satellite
        files              | List of L1C filenames to run. 
        error_threshold    | How many standard deviations of error to 
                             use as flagging threshold.
        
        unique_sfc_classes | Array of unique surface codes in order. 
                             Again, default is GPM surface map.
        batch_size         | Size of batches to be used by DataLoader.
        ncpus              | Numer of CPUs to use for parallelization.
        return_error       | Whether to return prediction error. If 
                             True, returns (Tb_pred - Tb_true).
        verbose            | Display progress bar.
        
    '''

    #Some set up
    torch.set_num_threads(ncpus)
    sensor = sensors.sensor.from_name(name=sensor, satellite=satellite)
    normalizer = MinMaxNormalizer(sensor=sensor.sensor_name, satellite=satellite)
    
    #--- Process data ---#
    results = []
    for file in files:
        
        #Read in file
        data = read_L1C(file, sensor.sensor_name)

        #Reshape
        lat = data['lat'].reshape(-1)
        lon = data['lon'].reshape(-1)
        scantime = data['scantime'][0]
        Tbs = data['Tbs'].reshape(-1,sensor.nchannels)

        #Do some initial QC. Don't run the model on missing
        #surface codes or if too many Tbs are missing or bad.
        good = init_qc(lat, lon, Tbs, sensor)

        #Attach surface type
        sfctype = np.full(lat.shape, dtype=np.byte, fill_value=-99)
        sfctype[good] = attach_surface_type(
            lats = lat[good], 
            lons = lon[good], 
            time = scantime, 
            sensor = sensor.sensor_name
            )

        #Normalize and set bad values
        badTbs = np.logical_or(np.isnan(Tbs), Tbs < 0.)
        Tbs = normalizer.transform(Tbs)
        Tbs[badTbs] = -1.5

        #Run model and predict Tbs
        Tbs_pred = np.zeros_like(Tbs, dtype=np.float32)
        Tbs_pred[good] = predict_Tbs(
            sensor=sensor, 
            satellite=satellite,
            Tbs=Tbs[good], 
            sfctype=sfctype[good],
            unique_classes=unique_sfc_classes,
            batch_size=batch_size,
            verbose=verbose
        )

        #Assess errors and create flags
        flags = np.zeros_like(Tbs, dtype=np.byte)
        flags[good] = create_flags(
            sensor=sensor.sensor_name, 
            satellite=satellite, 
            Tbs_pred=Tbs_pred[good], 
            Tbs_true=Tbs[good],
            error_threshold=error_threshold,
            norm_path=norm_path, 
            normalize=False
        )

        #Set flag values for data that couldn't run
        flags[~good] = -1

        err = normalizer.invert(Tbs_pred) - normalizer.invert(Tbs)
        err[~good] = np.nan

        returnables = [flags]
        if return_error:
            returnables.append(err)

        if save_path is not None:
            outfile = f"{file.split('/')[-1]}.pkl"
            out = {}
            out['Filename'] = file
            out['nscans'] = data['nscans']
            out['npixels'] = data['npixels']
            out['Lat'] = data['lat']
            out['Lon'] = data['lon']
            out['ScanTime'] = data['scantime']
            out['Tbs'] = data['Tbs']
            out['Flag'] = flags.reshape(data['nscans'],
                                        data['npixels'],
                                        sensor.nchannels)
            out['PredictionError[K]'] = err.reshape(data['nscans'],
                                                    data['npixels'],
                                                    sensor.nchannels)
            with open(f'{save_path}/{outfile}', 'wb') as f:
                pickle.dump(out, f)

        results.append(returnables)

    return results

########################################################################

def init_qc(lat, lon, Tbs, sensor):

    '''
    Initial qc for data. Returns a boolean array of where data is good.
    A pixel is bad if its lat/lon is missing, or if missing Tbs span
    more than one frequency (e.g. 19V+19H missing is ok, 19V+37V is not).
    '''

    if isinstance(sensor, str):
        sensor = sensors.sensor.from_name(sensor)

    #Look for missing lats/lons
    badlats = np.isnan(lat) | (lat < -90.) | (lat > 90.)
    badlons = np.isnan(lon) | (lon < -180.) | (lon > 360.)
    bad = badlats | badlons

    #Look for bad Tbs
    missing = np.isnan(Tbs) | (Tbs < 0.)                  # (npixels, nchannels)

    #Group channels by frequency: group[i] is the frequency index of channel i
    ufreqs, group = np.unique(sensor.channel_frequencies, return_inverse=True)

    #For each frequency, is any of its channels missing?  -> (npixels, nfreqs)
    freq_missing = np.stack(
        [missing[:, group == g].any(axis=1) for g in range(len(ufreqs))],
        axis=1
    )

    #Bad if more than one frequency has a missing channel
    bad |= freq_missing.sum(axis=1) > 1

    return ~bad

########################################################################
    
def predict_Tbs(sensor, 
                satellite, 
                Tbs, 
                sfctype, 
                unique_classes,
                batch_size=1000, 
                model_path=model_path,
                verbose=False):

    '''
    '''

    if isinstance(sensor,str):
        sensor = sensors.sensor.from_name(sensor, satellite=satellite)

    model_path = f'{model_path}/{sensor.sensor_name}'

    if np.any(Tbs > 3.):
        raise ValueError(f'Tbs do not appear to be normalized. Normalize Tbs first.')
    
    Tbs_pred = torch.zeros(Tbs.shape, dtype=torch.float32)
    
    #Loop through channels
    iterator = (tqdm(sensor.channel_descriptions, desc='Predicting Channels') 
                if verbose else sensor.channel_descriptions)
    for ichan, chan in enumerate(iterator):

        #Initialize NN model
        model = ChannelPredictor(nchannels=sensor.nchannels, 
                                 nsurfacetypes=len(unique_classes))
        mfile = f'{model_path}/{sensor.sensor_name}_{sensor.satellite}_{chan}*.pt'
        try:
            mfile = glob.glob(mfile)[0]
        except:
            raise FileNotFoundError(
                f'Path {model_path}/{sensor.sensor_name}_{sensor.satellite}_{chan}*.pt not found.'
            )
        state_dict = torch.load(mfile)
        model.load_state_dict(state_dict)
        model.eval()

        #Set up dataloader
        dl = DataLoader(
            PairedTbSurfaceDataset(Tbs, sfctype),
            batch_size=batch_size,
            shuffle=False
        )

        #Make channel predictions
        offset = 0
        for i, (tbs, sfc) in enumerate(dl):
            
            b = len(tbs)
            
            tbs_x, y_true = extract_channel(tbs, ichan)
            
            x = load_x(tbs_x,
                       sfc, 
                       unique_classes)
            #x = x.to(device)
            with torch.no_grad():
                Tbs_pred[offset:offset+b,ichan] = model(x).reshape(b)

            offset += b

    Tbs_pred = Tbs_pred.numpy()
    
    return Tbs_pred
    

########################################################################
    
def create_flags(sensor, satellite, Tbs_pred, Tbs_true,
                 error_threshold=4., 
                 norm_path=norm_path, normalize=False):

    '''
    '''

    #Calculate normalized error
    normalizer=MinMaxNormalizer(sensor, satellite)
    if normalize:
        if (np.all(np.logical_and(Tbs_pred>-3., Tbs_pred<3.)) or 
            np.all(np.logical_and(Tbs_true>-3., Tbs_true<3.))):
            print(f'Warning: Tbs appear to be normalized, but normalize=True.')
        Tbs_pred = normalizer.transform(Tbs_pred)
        Tbs_true = normalizer.transform(Tbs_true)
    if np.any(Tbs_pred > 3.) or np.any(Tbs_true > 3.):
        print(f'Warning: Tbs do not appear to be normalized. If Tbs are raw values, set normalize=True.')
    
    norm_err = Tbs_pred - Tbs_true

    #Read in error stats, mean and sigma from files
    norm_err_mean = np.load(f'{norm_path}/{sensor}/norm_err_mean.npy')
    norm_err_std  = np.load(f'{norm_path}/{sensor}/norm_err_std.npy')

    #Calculate errors in sigma space
    norm_err = (norm_err-norm_err_mean)/norm_err_std

    #Set flags
    flag = np.zeros(Tbs_true.shape, dtype=np.byte)
    flag[abs(norm_err)>error_threshold] = 1
    
    return flag
