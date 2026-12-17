'''
train_weights.py

Main training script for the MLQC model weights for each
sensor.

NEW: Subset training data based on the number of the least 
populated surface code. This is an attempt to keep the model
from optimizing only on ocean, since some land codes are two
orders of magnitude less frequent.
'''

import os
import numpy as np
import xarray as xr
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from mlqc import sensors
from mlqc.datatools import (MinMaxNormalizer, PairedTbSurfaceDataset,
                            extract_channel, load_x)
from mlqc.models import ChannelPredictor
import pickle

########################################################################
'''
General parameters
'''
stage              = 0                       #Training stage
nepochs            = 5                       #Number of epochs
training_data_path = 'training_data'         #Path of training data file
sensor             = 'SSMIS'                 #Sensor name
satellite          = 'F17'                   #Satellite name
ncpus              = 8                       #Number of CPUs to use for parallel training
device             = 'cpu'                   #Training device
batch_size         = 1000                    #Size of training data batches
num_data_workers   = 8                       #Number of parallel workers for data loading
seed               = 123456                  #Random seed
loss_fn            = 'MSE'                   #Loss function
optimizer          = 'Adam'                  #optimizer
init_lr            = 0.001                   #Initial learning rate
lr_schedule        = 'CosineAnnealing'       #Learning rate schedule. None if constant learning rate.
model_output_path  = f'../src/mlqc/model_pt/{sensor}'  #Path to save output .pt weights files
diag_path          = 'diagnostics'           #path to save training diagnostic data
drop_rand_channels = True                    #Whether or not to drop channels randomly
dropped_chan_frac  = 0.5                     #Fraction of data to have randomly dropped channels
drop_rand_freqs    = True                    #Whether or not to drop random frequencies
dropped_freq_frac  = 0.25                    #Fraction of data to have randomly dropped frequencies
report_loss        = 100                     #Report loss every ___ batches.

########################################################################

def build_training_objects(loss_fn, optimizer, lr_schedule):
    '''Create a fresh model, optimizer and lr scheduler.'''

    supported_optimizers = ['Adam']
    supported_lrsch      = ['CosineAnnealing']
    supported_loss_fns   = ['L2', 'MSE']

    if loss_fn not in supported_loss_fns:
        raise ValueError(f'Currently supported loss functions include '
                         f'{supported_loss_fns}. Got {loss_fn}.')
    if optimizer not in supported_optimizers:
        raise ValueError(f'Currently supported optimizers include '
                         f'{supported_optimizers}. Got {optimizer}.')
    if lr_schedule is not None and lr_schedule not in supported_lrsch:
        raise ValueError(f'Currently supported lr schedules include '
                         f'{supported_lrsch}. Got {lr_schedule}')

    
    model = ChannelPredictor(nchannels=nchans,
                             nsurfacetypes=len(unique_classes)).to(device)

    if loss_fn == 'MSE' or loss_fn == 'L2':
        lossf = F.mse_loss
        
    if optimizer == 'Adam':
        opt = torch.optim.Adam(model.parameters(), lr=init_lr)

    scheduler = None
    if lr_schedule == 'CosineAnnealing':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=nepochs)

    return model, lossf, opt, scheduler

def drop_random_channels(Tbs, mask_val=-1.5, rng=None):
    
    '''
    Training function to randomly mask channels as bad.

    Inputs:
        Tbs      | Tb array or tensor
        mask_val | Missing value for channel
        rng      | (Optional) Pass in seeded rng

    Returns a copy of Tbs with random channels dropped.
    '''
    
    nchan = Tbs.shape[1]

    if isinstance(Tbs, torch.Tensor):
        pix_idx = torch.arange(Tbs.shape[0], device=Tbs.device)
        tbs_out = Tbs.clone()
        rand_chan_idx = torch.randint(0, nchan, (len(pix_idx),),
                                      generator=rng, device=Tbs.device)

    elif isinstance(Tbs, np.ndarray):
        pix_idx = np.arange(Tbs.shape[0])
        tbs_out = Tbs.copy()
        if rng is None:
            rng = np.random.default_rng()
        rand_chan_idx = rng.integers(0, nchan, len(pix_idx))

    else:
        raise TypeError('Tbs must be type torch.Tensor or numpy.ndarray.')

    tbs_out[pix_idx, rand_chan_idx] = mask_val
    
    return tbs_out

def drop_random_frequencies(Tbs, frequencies, mask_val=-1.5):
    '''
    For every channel already set to mask_val, also set all channels
    that share its frequency to mask_val.

    Inputs:
        Tbs         | Tb array or tensor [npix, nchannels]
        frequencies | frequency of each channel [nchannels]
        mask_val    | missing value

    Returns a copy of Tbs.
    '''
    if isinstance(Tbs, torch.Tensor):
        freqs = torch.as_tensor(frequencies, device=Tbs.device)
        same_freq = (freqs[:, None] == freqs[None, :]).to(Tbs.dtype)   # [nchan, nchan]
        is_masked = (Tbs == mask_val).to(Tbs.dtype)                     # [npix, nchan]
        spread = (is_masked @ same_freq) > 0                            # [npix, nchan]
        tbs_out = Tbs.clone()

    elif isinstance(Tbs, np.ndarray):
        freqs = np.asarray(frequencies)
        same_freq = (freqs[:, None] == freqs[None, :]).astype(Tbs.dtype)
        is_masked = (Tbs == mask_val).astype(Tbs.dtype)
        spread = (is_masked @ same_freq) > 0
        tbs_out = Tbs.copy()

    else:
        raise TypeError('Tbs must be type torch.Tensor or numpy.ndarray.')

    tbs_out[spread] = mask_val
    return tbs_out

########################################################################

torch.set_num_threads(ncpus)

rng = np.random.default_rng(seed=seed)

#Some checks
sensors.check_sensor_is_supported(sensor)

if dropped_freq_frac > dropped_chan_frac:
    raise ValueError(f'{dropped_freq_frac=} cannot exceed {dropped_chan_frac=}.')
if drop_rand_freqs and not drop_rand_channels:
    raise ValueError(f'drop_rand_freqs cannot be True without drop_rand_channels.')

if sensor == 'SSMIS':
    si = sensors.SSMIS(satellite=satellite)

training_data_file = f'{training_data_path}/{sensor}_{satellite}_training_split.nc'
validation_data_file = f'{training_data_path}/{sensor}_{satellite}_validation_split.nc'

for path in (model_output_path, diag_path):
    if not os.path.isdir(path):
        raise FileNotFoundError(f'Directory does not exist: {os.path.abspath(path)}')

#Read in training data
print('Loading training data...')
with xr.open_dataset(training_data_file) as f:
    ntrain, nchans = f.sizes['pixel'], f.sizes['channel']
    if nchans != si.nchannels:
        raise ValueError(f'{nchans=} != expected number of channels {si.nchannels=}.')

    #Cut down training data based on frequency of occurrence
    # of surface codes. First, find the least populated one:
    sfctype = f.sfctype.values
    unique_classes, counts =np.unique(sfctype, return_counts=True)
    ntrain_per_class = counts[counts.argmin()]
    
    Tbs = f.Tbs.values
print('Done!')
print('Loading validation data...')
with xr.open_dataset(validation_data_file) as f:
    n_val, nchans = f.sizes['pixel'], f.sizes['channel']
    if nchans != si.nchannels:
        raise ValueError(f'{nchans=} != expected number of channels {si.nchannels=}.')
    sfc_val = f.sfctype.values
    Tbs_val = f.Tbs.values
print('Done!')


#Set up validation dataloader
val_dl = DataLoader(
    PairedTbSurfaceDataset(Tbs_val, sfc_val),
    batch_size = batch_size,
    shuffle = False,
    num_workers = num_data_workers,
    pin_memory=True
)

#Initialize normalizer
normalizer = MinMaxNormalizer()

#Set up dictionaries for holding data for training diagnostics
losses = {}
losses['training_loss'] = {}
losses['validation_loss'] = {}
losses['learning_rate'] = {}
losses['batch'] = {}
    
'''
Main Training Loop: do each channel one at the time.
'''

for ichan, chan in enumerate(si.channel_descriptions):

    losses['training_loss'][f'chan{ichan}'] = []
    losses['validation_loss'][f'chan{ichan}'] = []
    losses['learning_rate'][f'chan{ichan}'] = []
    losses['batch'][f'chan{ichan}'] = []

    #Reinitialize model, optimizer, and lr scheduler
    model, lossfn, opt, scheduler = build_training_objects(loss_fn, 
                                                           optimizer, 
                                                           lr_schedule)
    if stage > 0:
        mfile = f'{model_output_path}/{sensor}_{satellite}_{chan}_stage{stage-1}.pt'
        state_dict = torch.load(mfile, map_location=device)
        model.load_state_dict(state_dict)
    model.train()

    for epoch in range(nepochs):

        #Within each epoch, randomly load a subset of the data based on
        # the surface code balance
        for i, cls in enumerate(unique_classes):
            perm = rng.permutation(np.where(sfctype == cls)[0])[:ntrain_per_class]
            if i == 0:
                Tbs_train = Tbs[perm]
                sfc_train = sfctype[perm]
            else:
                Tbs_train = np.concatenate((Tbs_train, Tbs[perm]), axis=0)
                sfc_train = np.concatenate((sfc_train, sfctype[perm]))

        #Set up training dataloader
        train_dl = DataLoader(
            PairedTbSurfaceDataset(Tbs_train, sfc_train),
            batch_size = batch_size,
            shuffle = True,
            num_workers = num_data_workers,
            pin_memory=True
        )

        #Loop through training batches
        for batch, (tbs, sfc) in enumerate(train_dl):

            b = len(tbs)

            #Normalize data
            tbs = normalizer.transform(tbs)

            #Extract channel to be used as truth
            tbs_x, y_true = extract_channel(tbs, ichan)
            freqs_x, freqs_y = extract_channel(si.channel_frequencies[None,:], ichan)
            freqs_x = freqs_x.reshape(-1)

            #Drop random channels and frequencies if specified
            if drop_rand_channels:
                nranddrop = np.round(b*dropped_chan_frac).astype(int)
                randidx = rng.permutation(b)[:nranddrop]
                tbs_x[randidx] = drop_random_channels(tbs_x[randidx], mask_val=-1.5)
            if drop_rand_freqs:
                nranddrop = np.round(b*dropped_freq_frac).astype(int)
                randidx = randidx[:nranddrop]
                tbs_x[randidx] = drop_random_frequencies(tbs_x[randidx], freqs_x, mask_val=-1.5)
            
            #Create prediction tensor x
            x = load_x(tbs_x, sfc, unique_classes)
            x = x.to(device)

            #Make predictions
            y_pred = model(x)

            #Calculate loss and update weights
            loss = lossfn(y_pred, y_true)
            opt.zero_grad()
            loss.backward()
            opt.step()

            #Report loss and validation loss
            if batch % report_loss == 0:
                val_loss = 0.
                model.eval()
                with torch.no_grad():
                    for valb, (tbs_val, sfc_val) in enumerate(val_dl):
                        b = tbs_val.shape[0]
                        idx = slice(valb*batch_size, (valb+1)*batch_size)
                        tbs_val = normalizer.transform(tbs_val)
                        tbs_x_val, y_true_val = extract_channel(tbs_val, ichan)
                        x_val = load_x(tbs_x_val, sfc_val, unique_classes)
                        x_val = x_val.to(device)
                        y_pred_val = model(x_val)
                        val_loss += b*lossfn(y_pred_val, y_true_val)
                val_loss /= n_val
                model.train()
                losses['batch'][f'chan{ichan}'] = np.append(
                    losses['batch'][f'chan{ichan}'],
                    batch)
                losses['training_loss'][f'chan{ichan}'] = np.append(
                    losses['training_loss'][f'chan{ichan}'],
                    loss.item())
                losses['validation_loss'][f'chan{ichan}'] = np.append(
                    losses['validation_loss'][f'chan{ichan}'],
                    val_loss.item())
                losses['learning_rate'][f'chan{ichan}'] = np.append(
                    losses['learning_rate'][f'chan{ichan}'],
                    scheduler.get_last_lr()[0])
                print(
                    f'Channel={ichan}, Epoch={epoch} of {nepochs}, ',
                    f'batch={batch} of {len(train_dl)} ',
                    f'loss={loss.item():.2e}, val_loss={val_loss.item():.2e}',
                    f'lr={scheduler.get_last_lr()[0]:.2e}'
                )

        if lr_schedule is not None: scheduler.step()
            
    torch.save(model.state_dict(),
           f'{model_output_path}/{sensor}_{satellite}_{chan}_stage{stage}.pt')

with open(f'{diag_path}/losses_stage{stage}.pkl','wb') as f:
    pickle.dump(losses, f)
    
