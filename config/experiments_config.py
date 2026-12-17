"""
put here all parameters intervals for the grid search, for all algorithms implemented in the project.
all values are defined as a tuple (min, max, step) for continuous values and as a list for boolean values.
"""
import numpy as np

def parameters_generator(lower_bound, upper_bound, elements_number): 
    """
    Generates a list of parameters from lower_bound to upper_bound with the given step.
    """
    if elements_number <= 0:
        raise ValueError("Elements number must be a positive integer.")

    if not isinstance(elements_number, int):
        raise TypeError("Elements number must be an integer.")

    
    if lower_bound > upper_bound:
        raise ValueError("Lower bound must be less than or equal to upper bound.")
    
    array = np.linspace(lower_bound, upper_bound, num=elements_number)

    return array.tolist()

# define the number of sets to experiment with, this is useful for testing the code with a smaller number of sets
N_SETS_TO_EXPERIMENT = 1

# if true, the experiments will be run with all combinations of foreground and background points, otherwise 
USE_COMBO_POINTS = False  

# create unique variable for number of points (1,2,3,5,10)
N_FG_POINTS = [1, 2, 3, 5, 10]
N_BG_POINTS = [1, 2, 3, 5, 10]

SET_SPLIT_RANDOM = 42
SET_POINTS_RANDOM = 1


region_growing_parameters = {

    # is possible to leave the robust = false
    "robust": [False],
    # false = grad_edge = 1
    "use_edges": [True],
    "grad_edge": parameters_generator(0, 1.0, 5),
    "erosion": [False],
    "fill_hole": [False],
    # fill_hole = true --> max_hole = 0
    "max_hole_size": [0],
    # the treshold must stay in [0,)
    "threshold": parameters_generator(0, 100.0, 15)
    # "threshold": parameters_generator(0, 2 * np.arcsinh(3.0) , 15),
}


sam_parameters = {
    "model_names": ["SAM (ViT-B)"],
    "threshold": parameters_generator(0.1, 1.0, 30),
}

random_walker_parameters = {
    "mode": ["cg_mg"],
    "beta": parameters_generator(0.1, 1.0, 5),
    # "beta": [1.0, 3.0, 10.0, 30.0, 100.0],
    "threshold": parameters_generator(0.1, 1.0, 15),
}


def validate_config():
    if not isinstance(USE_COMBO_POINTS, bool):
        raise TypeError("USE_COMBO_POINTS must be a boolean value.")

    if not isinstance(N_FG_POINTS, list):
        raise TypeError("N_FG_POINTS must be a list of integers.")

    if not all(isinstance(x, int) for x in N_FG_POINTS):
        raise TypeError("All elements in N_FG_POINTS must be integers.")

    if not isinstance(N_BG_POINTS, list):
        raise TypeError("N_BG_POINTS must be a list of integers.")

    if not all(isinstance(x, int) for x in N_BG_POINTS):
        raise TypeError("All elements in N_BG_POINTS must be integers.")

    if not isinstance(SET_SPLIT_RANDOM, int):
        raise TypeError("SET_SPLIT_RANDOM must be an integer.")

    if not isinstance(SET_POINTS_RANDOM, int):
        raise TypeError("SET_POINTS_RANDOM must be an integer.")

    if not isinstance(N_SETS_TO_EXPERIMENT, int):
        raise TypeError("N_SETS_TO_EXPERIMENT must be an integer.")

    if N_SETS_TO_EXPERIMENT > 10 or N_SETS_TO_EXPERIMENT <= 0:
        raise ValueError("N_SETS_TO_EXPERIMENT must be between 1 and 10.")

validate_config()