import numpy as np
import glob
from .sensors import check_sensor_is_supported
from .paths import sfcmap_path

unique_sfc_classes = np.array([1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18])

def attach_surface_type(lats: np.ndarray, lons: np.ndarray, 
                        time: np.datetime64, 
                        sensor: str):

    #Enforce numpy data types
    lats = np.asarray(lats)
    lons = np.asarray(lons)
    time = np.asarray(time, dtype='datetime64[ns]')

    check_sensor_is_supported(sensor)


    ###
    if sensor == 'SSMIS': sensor = 'SSMI'
    ###
    
    #Some simple checks
    if np.any(np.isnan(lats)):
        raise ValueError(f'Lat array contains NaNs at {np.where(np.isnan(lats))}')
    if np.any(np.isnan(lons)):
        raise ValueError(f'Lon array contains Nans at {np.where(np.isnan(lons))}')
    if lats.shape != lons.shape:
        raise ValueError(f'Shapes of lat and lon arrays not consistent.')

    if np.any((lats < -90) | (lats > 90)):
        raise ValueError(f'Lat values out of range [-90, 90] at {np.where((lats < -90) | (lats > 90))}')
    if np.any((lons < -180) | (lons > 180)):
        raise ValueError(f'Lon values out of range [-180, 180] at {np.where((lons < -180) | (lons > 180))}')

    if lats.shape != time.shape:
        if time.ndim == 0:                        #Single time for whole granule
            time = np.full(lats.shape, time)
        elif lats.ndim == 2 and time.shape == (lats.shape[0],):  #Matched by scan
            time = np.repeat(time, lats.shape[1]).reshape(lats.shape)
        else:
            raise ValueError(f'Shapes of lat/lon arrays {lats.shape}'
                             f' and time array {time.shape} not consistent.')


    #Reshape
    dims = lats.shape
    if lats.ndim > 1:
        lats = lats.flatten()
        lons = lons.flatten()
        time = time.flatten()

    #Get file
    day = str(time[0]).split('T')[0]
    mon = day[2:7].replace('-','')
    sfcfile = f'{sfcmap_path}/{sensor}_surfmap_{mon}_V7.dat'
    try:
        sfcfile = glob.glob(sfcfile)[0]
    except:
        raise ValueError(f'Cannot find surface file {sfcfile}.')

    #Get day index
    dayidx = int(day[-2:]) - 1
    assert dayidx >= 0 and dayidx <= 30, ValueError(f'Day {dayidx} is out of bounds.')

    #Open and read the file
    nlon = 11520
    nlat = 5760
    llinc = 0.03125
    sppd = 32.
    with open(sfcfile, 'rb') as f:
        nbytes_header = 5*4
        f.seek(dayidx * (nbytes_header + nlon*nlat))
        xsize, ysize, iyr, imo, idy = np.fromfile(f, sep='', count=5, dtype=np.int32)
        if (xsize != nlon or ysize != nlat):
            raise ValueError(f'Surface file shapes not correct.')
        if (idy != dayidx + 1 or imo != int(mon[-2:])):
            raise ValueError(f'Day or Month index is incorrect.'
                             f' {idy=} {dayidx=} {imo=} {mon=}')
    
        #Read in surface type map
        sfcmap = np.fromfile(f, 
                             sep='', 
                             count=xsize*ysize, 
                             dtype=np.byte).reshape(nlat,nlon) #Backwards from Fortran order

    #Get sfc map codes from the lat/lon coordinates of the data
    latidx = np.round((sppd * (90.  + llinc - lats))).astype(np.int32) - 1
    lonidx = np.round((sppd * (180. + llinc + lons))).astype(np.int32) - 1
    latidx[latidx==nlat] = nlat-1 #Clamp lats
    lonidx[lonidx==nlon] = 0      #Circular boundary condition for lons
    sfctype = sfcmap[latidx,lonidx]

    sfctype = sfctype.reshape(dims)

    return sfctype

