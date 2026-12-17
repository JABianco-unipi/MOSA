"""
    this module contains the input type definitions for all segmentation algorithms.
"""



import abc

import config.file_config as file_config
import config.experiments_config as experiments_config
from input.input_utilities import parse_probability, parse_bool, parse_choice, ask_value





class InputType(abc.ABC):


    @abc.abstractmethod
    def get_display_parameters(self): # input parameters from command line
        pass

    @abc.abstractmethod
    def get_agent_parameters(self): # input parameters for the agent to explore
        pass


    

class RegionGrowingInputType(InputType):
    
    """
    threshold : float
        threshold that represents HU values.
    
    robust : bool
        Uses robust 3×3 trimmed mean seed estimation to reduce noise sensitivity.
    
    use_edges : bool
        Adds gradient-based edge stopping constraint.
    
    grad_edge : float (0–1)
        Maximum normalized gradient allowed for region growing (lower = stricter).
    
    erosion : bool
        Applies morphological opening to break thin connections before labeling.
    
    fill_hole : bool
        Enables selective filling of small internal holes.
    
    max_hole_size : int
        Maximum pixel area of holes to fill.
    """


    def get_display_parameters(self):
        
        return {
            "robust": ask_value("robust [t/f]", parse_bool, True),
            "use_edges": ask_value("use_edges [t/f]", parse_bool, True),
            "grad_edge": ask_value("grad_edge [0-1]", parse_probability, 0.5),
            "erosion": ask_value("erosion [t/f]", parse_bool, False),
            "fill_hole": ask_value("fill_hole [t/f]", parse_bool, True),
            "max_hole_size": ask_value("max_hole_size", int, 100),
            "threshold": ask_value("threshold HU:", float, 50),
        }

    def get_agent_parameters(self):
        return {
            "robust": experiments_config.region_growing_parameters["robust"],
            "use_edges": experiments_config.region_growing_parameters["use_edges"],
            "grad_edge": experiments_config.region_growing_parameters["grad_edge"],
            "erosion": experiments_config.region_growing_parameters["erosion"],
            "fill_hole": experiments_config.region_growing_parameters["fill_hole"],
            "max_hole_size": experiments_config.region_growing_parameters["max_hole_size"],
            "threshold": experiments_config.region_growing_parameters["threshold"],
        }
    
class SAMInputType(InputType):
    """
    threshold : float (0–1)
        threshold that represents the confidence level for the segmentation.
    
    pt_labels : list of int
        List of labels for the input points. Default is [1].
    
    multipoint : bool
        If True, allows multiple points to be used for segmentation.
    """


    def get_display_parameters(self):
        
        available_models = [model.name for model in file_config.SAM_MODELS_FOLDER.iterdir() if model.suffix == ".pth"]
        model_names = [model for model in file_config.SAM_MODELS.keys() if file_config.SAM_MODELS[model]["path"].name in available_models]
        models_text = "\n".join(
            f"{i}: {model_name}"
            for i, model_name in enumerate(model_names)
        )

        if not model_names:
            raise FileNotFoundError(f"No SAM models found in {file_config.SAM_MODELS_FOLDER}. Please add a model file with a .pth extension.")
        
        model = ask_value(f"models: \n{models_text}", lambda x: parse_choice(x, model_names), model_names[0])
        
        return {
            "model": file_config.SAM_MODELS[model], # take all the model information (type and path) from SAM_MODELS
            "threshold": ask_value("threshold [0-1]", parse_probability, 0.5),
        }

    def get_agent_parameters(self):
        available_models = [model.name for model in file_config.SAM_MODELS_FOLDER.iterdir() if model.suffix == ".pth"]
        model_names = [model for model in file_config.SAM_MODELS.keys() if file_config.SAM_MODELS[model]["path"].name in available_models]

        if not model_names:
            raise FileNotFoundError(f"No SAM models found in {file_config.SAM_MODELS_FOLDER}. Please add a model file with a .pth extension.")
        
        models_config = experiments_config.sam_parameters["model_names"]  # take the list of models from experiments_config.sam_parameters

        for model in models_config:
            if model not in model_names:
                raise ValueError(f"Model {model} not found in available models: {model_names}. Please check the model name in experiments_config.sam_parameters.")
        
        return {
            "model": [file_config.SAM_MODELS[model] for model in models_config], # take all the model information (type and path) from SAM_MODELS
            "threshold": experiments_config.sam_parameters["threshold"],
        }
    

class RandomWalk_2D_3D_InputType(InputType):

    """
    beta : float
        Controls the sensitivity of the random walk algorithm to intensity differences.
    
    mode : str
        The solver method for the random walk algorithm. Options are:
            - 'cg' (conjugate gradient)
            - 'cg_j' (conjugate gradient with Jacobi preconditioner)
            - 'cg_mg' (conjugate gradient with multigrid preconditioner)
            - 'bf' (brute force)
    """



    def get_display_parameters(self):
        
        mode = ["cg","cg_mg","cg_j", "bf"]
        modes_text = "\n".join(
            f"{i}: {mode_name}"
            for i, mode_name in enumerate(mode)
        )
        return {
            "mode": ask_value(f"mode: \n{modes_text}", lambda x: parse_choice(x, mode), "cg"),
            "beta": ask_value("beta:", float, 0.1),
            "threshold": ask_value("threshold [0-1]:", parse_probability, 0.5),
        }

    def get_agent_parameters(self):
        mode = ["cg","cg_mg","cg_j", "bf"]
        
        modes_config = experiments_config.random_walker_parameters["mode"]  # take the mode from experiments_config.random_walker_parameters

        for chosen_mode in modes_config:
            if chosen_mode not in mode:
                raise ValueError(f"Mode {chosen_mode} not found in available modes: {mode}. Please check the mode name in experiments_config.random_walker_parameters.")
        
        return {
            "mode": [chosen_mode for chosen_mode in modes_config],  # return the list of modes
            "beta": experiments_config.random_walker_parameters["beta"],
            "threshold": experiments_config.random_walker_parameters["threshold"],
        }