import sys
import glob
from pickle import load

import warnings
warnings.filterwarnings("ignore", message='', category=UserWarning, module='sklearn')
warnings.filterwarnings("ignore", message='', category=UserWarning, module='ultranest')

import numpy as np
import pandas as pd

import torch
import torch.optim as optim
torch.set_num_threads(1)


from .nn_models import NeuralNetwork
from .data import ObservedData
from .predict_spectra import SpectralPredictions

from ._mpi import comm, rank, size
from . import config, utils

import argparse
import traceback


def parse_args(argv=None):
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(
        prog="riddler",
        description="Fit type Ia supernovae spectral time series with neural network emulators of TARDIS and nested sampling from UltraNest."
    )
    parser.add_argument("sn_name", help="Name of the supernova to be fit and the folder name inside inputs/outputs where the data is stored.")
    parser.add_argument("model_type", choices=sorted(config.MODEL_CONFIGS), help="Explosion model to fit to data: deflagration (DEF), delayed detonation (DDT), double detonation (DOD), gravitationally confined detonation (GCD), or violent merger (VM).")
    parser.add_argument("restart_flag", type=lambda value: value.lower() == "true", help="Flag to determine whether or not the previous UltraNest run will continue. True to continue the last run in the outputs folder, False to start a new run.")
    parser.add_argument("stage", default="all", type=str.lower, choices=["fit", "post", "all"], help="Flag for which stage of the code to run. Fit will run only the nest sampling fitting and post will run only the post-processing of the UltraNest results. The default option is All, which runs both.")
    parser.add_argument("--root_dir", default=".", help="Directory containing the inputs, models, and outputs folders. Default is the current directory.")
    return parser.parse_args(argv)
    

def get_device():
    """Use an accelerator if one is available, otherwise use the CPU."""
    import torch
    
    return torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"



def load_neural_network(root_dir, model_type, device):
    """Load the trained neural network that will be used during fitting."""
    import torch
    
    from .nn_models import NeuralNetwork
    
    model = NeuralNetwork(config.INPUT_SHAPE, config.BINS, config.NEURONS, config.LAYERS, config.ACTIVATION).to(device)
    checkpoint = torch.load(config.get_nn_path(root_dir, model_type) / "checkpoint_best_model.pth", map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    ## Set the model to evaluation mode for fitting
    model.eval()
    return model
    
    

def load_scalers(root_dir, model_type):
    """Load the scalers that were used to standardise the training data and labels."""
    with open(config.get_scaler_path(root_dir, model_type, "properties"), 'rb') as label_fit_file:
        physical_properties_scaler = load(label_fit_file)

    with open(config.get_scaler_path(root_dir, model_type, "spectra"), 'rb') as data_fit_file:
        physical_flux_scaler = load(data_fit_file)
    
    return physical_properties_scaler, physical_flux_scaler
    
    

def load_uncertainty_scale_factor(root_dir, model_type):
    """
    Load up the scale factors for the uncertainty.
    This is a wavelength dependent array of factors by which to increase the predicted uncertainty from the neural network.
    Its purpose is to ensure that predicted uncertainties have not been underestimated.
    """
    scale_factors = pd.read_csv(config.get_nn_path(root_dir, model_type) / "predicted_uncertainty_scale_factors.csv")
    return scale_factors['Scale_Factor_50'].values
    


def postprocess(root_dir, sn_name, model_type, data_handler, prediction_handler):
    """Plot the best fit and process the posteriors of the most recent run."""
    output_path = config.get_latest_run_path(root_dir, sn_name, model_type)

    print("Loading results from: " + str(output_path), flush=True)
    equal_weighted_post = pd.read_csv(output_path + "/chains/equal_weighted_post.txt", sep=r'\s+')
    best_fitting_parameters = equal_weighted_post.mean().values
    
    nn_filename = config.get_nn_filename()
    
    print("Plotting best fitting parameters", flush=True)
    utils.plot_spectrum(root_dir, sn_name, data_handler, model_type, nn_filename, best_fitting_parameters, prediction_handler)
    
    print("Processing posterior distributions", flush=True)
    utils.process_posteriors(root_dir, sn_name, nn_filename, equal_weighted_post, data_handler, model_type)



def main(argv=None):
    warnings.filterwarnings("ignore", message='', category=UserWarning, module='sklearn')
    warnings.filterwarnings("ignore", message='', category=UserWarning, module='ultranest')

    args = parse_args(argv)
    
    import torch
    torch.set_num_threads(1)
    
    from .data import ObservedData
    from .predict_spectra import SpectralPredictions
    
    root_dir = args.root_dir
    sn_name = args.sn_name
    restart_flag = args.restart_flag
    stage = args.stage

    ## Convert between short and long names for explosion scenario
    model_name = config.MODEL_CONFIGS[args.model_type].name
    model_type = args.model_type
    
    if rank == 0:
        print("Running RIDDLER (stage: %s) on %d MPI process(es)" % (stage, size), flush=True)

    device = get_device()
    wavelengths = config.get_wavelengths()
    
    loaded_model = load_neural_network(root_dir, model_type, device)
    physical_properties_scaler, physical_flux_scaler = load_scalers(root_dir, model_type)
    uncertainty_scale_factor = load_uncertainty_scale_factor(root_dir, model_type)

    
    interpolator_list = utils.get_interpolators(root_dir, model_type)
    
    data_handler = ObservedData(root_dir, sn_name, wavelengths)
    param_names = config.build_parameter_names(len(data_handler.observed_spectra_dates))
    
    ## Create the prediction handler
    ## This class is responsible for sampling for transforming from the prior, generating the spectra, and calculating the likelihood against the data (handler)
    prediction_handler = SpectralPredictions(data_handler, model_type, physical_properties_scaler, physical_flux_scaler, interpolator_list, device, loaded_model, param_names, uncertainty_scale_factor)

    
    if args.stage in ('fit', 'all'):
        utils.run_ultranest_fitting(root_dir, sn_name, model_type, config.get_nn_filename(), restart_flag, prediction_handler)
        if comm is not None:
            comm.Barrier()
        if rank == 0:
            print("Finished RIDDLER run", flush=True)

    
    if args.stage in ('post', 'all') and rank == 0:
        try:
            postprocess(root_dir, sn_name, model_type, data_handler, prediction_handler)
            print("Finished!", flush=True)
        except Exception:
            traceback.print_exc()
            if comm is not None:
                comm.Abort(1)
            raise

    if args.stage == 'all' and comm is not None:
        comm.Barrier()
        
    return 0
    
    
if __name__ == "__main__":
    sys.exit(main())
