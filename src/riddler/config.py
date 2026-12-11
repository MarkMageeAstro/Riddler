from __future__ import annotations

from dataclasses import dataclass

import re
import os
import glob

from pathlib import Path

import numpy as np



## Define the wavelength grid of the neural network
## Currently only the values shown here are supported, but future neural networks could be trained over different wavelength grids
START = 2000
STOP = 10000
BINS = 2000
SPACING_TYPE = 'log'
SCALE_TYPE = 'standard'

def get_wavelengths(start=START, stop=STOP, bins=BINS, SPACING_TYPE=SPACING_TYPE):
    """Return the wavelength grid upon which the neural network was trained."""
    if SPACING_TYPE == 'log':
        return np.logspace(np.log10(start), np.log10(stop), bins )
    if SPACING_TYPE == 'linear':
        return np.linspace(start, stop, bins )
    raise ValueError(f"Uknown spacing type '{spacing_type}'. Expected 'log' or 'linear'.")



## Define the parameters used to train the neural network
## Currently only the values shown here are supported, but other neural networks could be added in the future
WARM_UP = 1000
BATCH_SIZE = 8192
LEARNING_RATE = 1.0e-03
LAYERS = 4
INIT_SIGMA = -4.
NEURONS = 400
KL = 1.00e-04
ACTIVATION = "Softplus"
OPTIMIZER = "AdamW"

INPUT_SHAPE = 16
OUTPUT_SHAPE = BINS

def get_nn_filename():
    """Return the name of the folder holding the neural network, which is determined by the hyperparameters"""
    return (
        "warm-" + str(WARM_UP)
        + "_bs-" + str(BATCH_SIZE)
        + "_lr-" + "{:.2e}".format(LEARNING_RATE)
        + "_layers-" + str(LAYERS)
        + "_neurons-" + str(NEURONS)
        + "_activation-" + ACTIVATION
        + "_optimizer-" + OPTIMIZER
    )



## Create a class to hold configuration properties for the different explosion scenarios
@dataclass(frozen=True)
class ModelConfig:

    ## The short name of the explosion scenario given at the command line, e.g. DEF, DDT, etc.
    code: str

    ## The long name of the explosion scenario.
    ## Used for some folder and file names
    name: str
    
    ## Path for the training data, relative to root_dir
    ## Contains references for the underlying models used to construct each explosion scenario
    training_subdir: str

MODEL_CONFIGS = {
    "DEF": ModelConfig("DEF", "deflagration", "Inputs/TrainingData/Deflagrations/Fink_2014"),
    "DDT": ModelConfig("DDT", "delayed_detonation", "Inputs/TrainingData/DelayedDetonations/Seitenzahl_2013"),
    "DOD": ModelConfig("DOD", "double_detonation", "Inputs/TrainingData/DoubleDetonations/Gronow_2021"),
    "GCD": ModelConfig("GCD", "gravitationally_confined_detonation", "Inputs/TrainingData/GravitationallyConfinedDetonations/Lach_2021"),
    "VM": ModelConfig("VM", "mergers", "Inputs/TrainingData/Mergers")
}



def get_model_config(model_type):
    """Get the ModelConfig for the requested explosion scenario"""
    if model_type in MODEL_CONFIGS:
        return MODEL_CONFIGS[model_type]
    
    valid = ", ".join(sorted(MODEL_CONFIGS))
    raise ValueError(f"Unknown model type '{model_type}'. Valid options are: {valid}.")
    
    

def get_training_path(root_dir, model_type):
    """Return the name of the folder holding the training data, scalers, limits, and interpolators necessary for fitting."""
    return Path(root_dir) / get_model_config(model_type).training_subdir
    
    
    
def get_nn_path(root_dir, model_type):
    """Return the full path of the neural network."""
    cfg = get_model_config(model_type)
    return (
        Path(root_dir)
        / "models"
        / cfg.name
        / "P2S_NN"
        / ("start-" + str(START) + "_stop-" + str(STOP) + "_bins-" + str(BINS) + "_spacing-" + SPACING_TYPE)
        / ("scaler-" + SCALE_TYPE)
        / ("NN_" + get_nn_filename())
    )



def get_scaler_path(root_dir, model_type, kind):
    """Return the path of the scaler used to process either the properties or the spectra."""
    if kind not in ("properties", "spectra"):
        raise ValueError("kind must be either 'properties' or 'spectra'.")
    
    cfg = get_model_config(model_type)
    filename = (
        cfg.name
        + "_binned_start_wave" + str(START)
        + "_stop_wavelength" + str(STOP)
        + "_bins" + str(BINS)
        + "_" + SPACING_TYPE + "_"
        + kind
        + "_standard_scale_fit_trimmed.pkl"
    )

    return get_training_path(root_dir, model_type) / filename



def get_output_path(root_dir, sn_name, model_type):
    """Return the folder to which UltraNest will output the results."""
    return Path(root_dir) / "outputs" / sn_name / ("FittedType_" + get_model_config(model_type).name) / get_nn_filename()



def extract_run_number(path):
    """
    Function to make sure UltraNest run folders are sorted numerically (e.g. run1, run2, run3, ...)
    """
    match = re.search(r'run(\d+)', path)
    return int(match.group(1)) if match else -1



def get_latest_run_path(root_dir, sn_name, model_type):
    """
    Return the latest run folder from UltraNest
    """
    op = get_output_path(root_dir, sn_name, model_type)
    subfolders = sorted(glob.glob(str(op) + "/run*"), key=extract_run_number)
    return subfolders[-1]



def build_parameter_names(n_spectra):
    """Define the parameter that will be sampled by UltraNest
    
    log_f is a nuisance parameter to account for systematic differences between the models and the data
    time_explosion_jd, distance_modulus, host_ebv, host_rv are parameters related to the observations and apply to all spectra
    The rest are the physical parameters of the explosion model and were used in the training of the neural network. These also apply to all spectra
    For each spectrum, we also have velocity parameters that determine the inner boundary velocity
    """
    param_names = ['log_f',
               'time_explosion_jd', 'distance_modulus', 'host_ebv', 'host_rv',
               'independent',
               'total_ejecta_mass', 'core_fraction', 'core_fraction_burned', 'core_fraction_ige/burned', 'core_fraction_ni56/ige', 'shell_fraction_burned', 'shell_fraction_ige/burned', 'shell_fraction_ni56/ige', 'shell_fraction_unburned_co',
               'log_KE', 'rise_time', 'log_peak_flux'
               ]
               
    for i in range(n_spectra):
        param_names.append('velocity_at_peak_spec' + str(i+1))
        param_names.append('velocity_gradient_spec' + str(i+1))
    
    return param_names
