'''
General information and parameters for supported sensors.
'''

import numpy as np
from dataclasses import dataclass, field

supported_sensors = ['SSMIS']

def check_sensor_is_supported(name):
    if name not in supported_sensors:
        raise ValueError(f'Sensor {name} not supported. Currently supported sensors include {supported_sensors}.')

@dataclass(kw_only=True)
class sensor:
    '''
    General sensor class used for each sensor to store
    attributes.
    '''
    #Required
    sensor_name: str             #Name of the sensor
    channel_descriptions: list   #Channel frequencies and polarizations, a or b scan if present
    channel_frequencies: list    #Channel frequencies only
    nedt: np.ndarray             #Sensor NEDT

    #Optional
    satellite: str   | None = None #Name of satellite
    nscangroups: int | None = None #Number of different scan groups in the L1C file
    
    def __post_init__(self):
        assert type(self.sensor_name) == str, f'sensor.satellite {sensor.satellite} must be type str.'
        assert type(self.channel_descriptions) == list, f'sensor.channel_descriptions must be type list.'
        assert type(self.nedt) == np.ndarray, f'sensor.nedt must be type numpy.ndarray.'
        if self.satellite is not None:
            assert type(self.satellite) == str,   f'sensor.satellite {sensor.satellite} must be type str.'
        if self.nscangroups is not None:
            assert type(self.nscangroups) == int, f'self.nscangroups must be type int.'

        self.nchannels = len(self.channel_descriptions)

    @classmethod
    def from_name(cls, name, **kwargs):
        for sub in cls.__subclasses__():
            if sub.__name__.upper() == name.upper():
                return sub(**kwargs)
        raise ValueError(f'{name=} not supported. Supported sensors: {cls.supported()}')
    


@dataclass(kw_only=True)
class SSMIS(sensor):
    
    '''
    SSMIS data taken from the L1C file and from WMO Oscar: 
    https://space.oscar.wmo.int/instruments/view/ssmis. For sounding
    channels, only the center frequency is used for the purpose
    of identifying RFI.
    '''
    
    sensor_name: str = 'SSMIS'
    channel_descriptions: list =  field(default_factory=lambda: ['19V', '19H', '22V', '37V', '37H', 
                                   '92Va', '92Ha', '92Vb', '92Hb',
                                   '150Ha', '150Hb', 
                                   '183+-1Ha', '183+-1Hb', '183+-3Ha', '183+-3Hb', 
                                   '183+-7Ha', '183+-7Hb'])
    channel_frequencies: np.ndarray = field(default_factory=lambda: np.array([
        19.35, 19.35, 
        22.235, 
        37.0, 37.0, 
        91.655, 91.655, 91.655, 91.655, 
        150.0, 150.0, 
        183.31, 183.31, 183.31, 183.31, 183.31, 183.31
    ]))
    nedt: np.ndarray = field(default_factory=lambda: np.array([
        0.7, 0.7, 0.7, 0.5, 0.5, 0.9, 0.9, 0.9, 0.9,
        0.88, 0.88, 1.25, 1.25, 1.0, 1.0, 1.2, 1.2
        ]))
    nscangroups: int = 4


