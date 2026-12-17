"""
this module is used to manage the experiments for the segmentation algorithms and to compare the results with the ground truth
saving the results in a csv file for further analysis and comparison

"""
import warnings
from tqdm import tqdm
from functools import partial

import regolator.regolator_manager as reg_manager
import pandas as pd
from segmentation.seg_methods import Segmentation_2D, Segmentation_3D
import config.file_config as file_config


from config.algorithm_config import no_bg_points_algorithm, selected_algorithms, ALGORITHMS
from loading.create_files import create_csv_file
import experiments.evaluate_sets as es
from experiments.experiments_log_manager import ExperimentsLogManager



def flatten_dict(record):
    """
    This function flattens a nested dictionary into a single-level dictionary.
    Nested dictionaries are converted into string representations.
    """
    flat_record = {}
    for key, value in record.items():
        if isinstance(value, dict):
            # Convert nested dictionary to string representation
            for nested_key, nested_value in value.items():
                flat_record[f"{key}_{nested_key}"] = str(nested_value)
        else:
            flat_record[key] = value
    return flat_record




def experiment_mode(algorithms, enhance=False, enhance_reset=False):
    """
    This function is a placeholder for running experiments related to the project.
    all results from this function will be saved in experiments folder.
    the folder is composed by two subfolders: validation and test, each one containing the results of the corresponding set.
    """
    # define the patients sets for the analysis of the segmentation results
    log_manager = ExperimentsLogManager()
    state = log_manager.load_or_create_log()
    config_snapshot = state["config_snapshot"]
    exp_sets = log_manager.get_sets_as_dataframes()

    if enhance_reset:
        # Enhancement parameters will be recalculated, so all previous enhanced runs must be executed again.
        log_manager.delete_enhanced_runs()

    selected_algorithms_list = selected_algorithms(algorithms)

    for algorithm in selected_algorithms_list:
        if no_bg_points_algorithm(algorithm):
            if config_snapshot["USE_COMBO_POINTS"]:
                raise ValueError(f"{algorithm} algorithm works with foreground points.\
                                                 The background points will be ignored. to use the {algorithm} algorithm,\
                                                 set USE_COMBO_POINTS to False in the experiments_config.py file."
                )
            else:
                warnings.warn(f"{algorithm} algorithm works with foreground points. The background points will be ignored.")
            break  # Only need to check once for region growing algorithm

    num_sets = config_snapshot["N_SETS_TO_EXPERIMENT"]
    selected_sets = dict(list(exp_sets.items())[:num_sets])

    # Una funzione di enhancement configurata per ogni set
    enhanced_functions = {}

    for set_name, patients in selected_sets.items():

        df_val = patients["val"]
        df_test = patients["test"]

        val_path = file_config.validation_folder_path(set_name)
        test_path = file_config.test_folder_path(set_name)

        # create a csv file for the validation and test sets
        create_csv_file(f"{set_name}_val_set.csv", df_val, folder=val_path, dataframe=True, header=True, index=True)
        create_csv_file(f"{set_name}_test_set.csv", df_test, folder=test_path, dataframe=True, header=True, index=True)

        if enhance:
            
            val_profiles = list(df_val.index)

            hu_stats = reg_manager.parameters_main(val_profiles, f"{set_name}_val", reset=enhance_reset)

            center_hu = hu_stats.iloc[0]["mean_hu_95"]
            scale_hu = hu_stats.iloc[0]["dev_hu_95"]

            enhanced_functions[set_name] = partial( reg_manager.enhanced_preprocess, center_hu=center_hu, scale_hu=scale_hu )

    seed_bar = tqdm(
        state["pending_seed_configs"],
        desc="Seed Configurations",
        unit="config",
        position=0,
        leave=True
    )

    # for each seed configuration, run the experiments for all algorithms and save the results in a csv file
    for seed_config in seed_bar:
        
        n_fg_points = seed_config["n_fg_points"]
        n_bg_points = seed_config["n_bg_points"]

        seed_bar.set_postfix(n_fg_points=n_fg_points, n_bg_points=n_bg_points)

        sets_bar = tqdm(selected_sets.items(), desc="Sets", unit="set", position = 1, leave=False)

        # Run the experiments on each validation and test set
        for set_name, patients in sets_bar:

            sets_bar.set_postfix(set_name=set_name)

            df_val = patients["val"]
            df_test = patients["test"]


            # define a function to transform the images and volumes
            if enhance:
                enhanced_function = enhanced_functions[set_name]

                seeds_val_folder_path = file_config.final_validation_enhanced_folder_path(set_name, n_fg_points, n_bg_points)
                seeds_test_folder_path = file_config.final_test_enhanced_folder_path(set_name, n_fg_points, n_bg_points)

            else:
                enhanced_function = None

                # take the folder path for the seeds used in the experiments
                seeds_val_folder_path = file_config.final_validation_original_folder_path(set_name, n_fg_points, n_bg_points)
                seeds_test_folder_path = file_config.final_test_original_folder_path(set_name, n_fg_points, n_bg_points)

            # define a specific file for each algorithm to save the results of the experiments
            for algorithm in selected_algorithms_list:

                #  check if the algorithm is already completed for the current seed configuration and set, if so skip it
                if (log_manager.is_run_completed(set_name, n_fg_points, n_bg_points, algorithm, enhance)):
                    continue

                input_class, segmentation_class = ALGORITHMS[algorithm]
                input_instance = input_class()

                # take all possible combinations of the parameters for the algorithm
                parameters = input_instance.get_agent_parameters()  

                if isinstance(segmentation_class(), Segmentation_3D):
                    evaluator = es.SegmentationEvaluator_3D(n_fg_points, n_bg_points, random_seed = config_snapshot["SET_POINTS_RANDOM"], enhanced_func =enhanced_function)

                elif isinstance(segmentation_class(), Segmentation_2D):
                    evaluator = es.SegmentationEvaluator_2D(n_fg_points, n_bg_points, random_seed = config_snapshot["SET_POINTS_RANDOM"], enhanced_func =enhanced_function)

                else:
                    raise ValueError(f"Segmentation class {segmentation_class} is not supported.")

                # for all combination of the parameters, evaluate the algorithm on the validation set
                alg_summary = evaluator.get_grid_search_parameters(df_val, segmentation_class, parameters)

                df_val_summary = pd.DataFrame(alg_summary)

                best_idx = df_val_summary["dice"].idxmax()          
                best_parameters = df_val_summary.loc[best_idx].drop(["dice", "dice_list"]).to_dict()

                # trasform all dictionary parameter inside the summary to string to be able to save it in a csv file
                alg_summary_csv = [flatten_dict(d) for d in alg_summary]

                df_val_summary = pd.DataFrame(alg_summary_csv)
                
                create_csv_file(file_config.summary_file_name(algorithm), df_val_summary, folder=seeds_val_folder_path, dataframe=True, header=True, index=False)

                # evaluate the algorithm on the test set using the best parameters found on the validation set
                test_results = evaluator.test_dataset(df_test, segmentation_class, best_parameters)

                test_results_csv = flatten_dict(test_results)

                df_test_summary_csv = pd.DataFrame([test_results_csv])
                create_csv_file(file_config.summary_file_name(algorithm), df_test_summary_csv, folder=seeds_test_folder_path, dataframe=True, header=True, index=False)

                # mark the run as completed in the log
                log_manager.mark_run_completed(set_name, n_fg_points, n_bg_points, algorithm, enhance)
    return

            
    
            


    