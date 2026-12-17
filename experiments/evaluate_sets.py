



import numpy as np
from itertools import product

from tqdm import tqdm


from profiles.seg_info import ProfileInfo
import abc
from input.take_seeds import get_agent_seeds


class SegmentationEvaluator(abc.ABC):

    def __init__(self, fg_points, bg_points, random_seed=1, enhanced_func=None):
        self.bg_points = bg_points
        self.fg_points = fg_points
        self.random_seed = random_seed
        self.enhanced_func = enhanced_func


    def parameters_combination(self, parameters_dict):
        """
        Generates all the possible combinations of the parameters in the parameters_dict
        """

        keys = parameters_dict.keys()   
        values = parameters_dict.values()

        for combination in product(*values):
            yield dict(zip(keys, combination))



    def dice_coefficient_masks(self, segmentation, ground_truth):
        """
        Calculate the Dice similarity coefficient between the segmentation and ground truth.
        
        """
        if not isinstance(segmentation, np.ndarray) or not isinstance(ground_truth, np.ndarray):
            raise TypeError("Segmentation and ground truth must be numpy arrays.")
        
        if segmentation.shape != ground_truth.shape:
            raise ValueError("Segmentation and ground truth must have the same shape.")


        # Convert the masks to binary (0 and 1) if they are not already binary

        
        segmentation = segmentation > 0
        ground_truth = ground_truth > 0

        denominator = np.sum(segmentation) + np.sum(ground_truth)
        
        # the intersection is given by the sum of the element-wise multiplication of the two masks
        intersection = np.sum(segmentation * ground_truth)
        # the Dice coefficient is calculated as 2 * intersection / (sum of the two masks)
        dice = 2 * intersection / (denominator + 1e-8)  # Adding a small value to avoid division by zero
        
        return dice

    


    def get_grid_search_parameters(self, df, segmentation_class, parameters_dict):

        base_seed = self.random_seed  # Store the base seed to reset for each profile
        # print(f"Validating random seed: {base_seed}")

        # define the all combinations of the parameters
        combinations = list(self.parameters_combination(parameters_dict))

        score_by_parameters = {i: [] for i in range(len(combinations))}
        
        segmentation_instance = segmentation_class()

        # estimate the time
        profile_bar = tqdm(df.iterrows(), total=len(df), desc="Validation Profiles", unit="profile", position=2, leave=False)

        for profile_name, row in profile_bar:

            profile_bar.set_postfix(profile=profile_name)

            # take only the slices with positive tumor mass in the ground truth
            if row["n_positive_slices"] > 0:
    
                # random seed debugging
                # print(f"Using random seed for {profile_name}: {base_seed}")


                info = self.get_profile_info(profile_name)
                profile_score = self.evaluate_profile(info, segmentation_instance, combinations, random_seed=base_seed)

                for index, dice in profile_score.items():
                    score_by_parameters[index].append(dice)

                # NOTE:increment the random seed for each profile to ensure different seeds are used for each evaluation
                base_seed += 100

        # calculate the average dice for each parameter combination
        avg_dice_by_parameters = {index: np.mean(dices) for index, dices in score_by_parameters.items()}
        # map the average dice to the corresponding parameter combination
        summary = []
        for index, avg_dice in avg_dice_by_parameters.items():
            parameters = combinations[index]
            # Convert numpy float to native Python float for JSON serialization
            summary.append({**parameters, "dice": avg_dice, "dice_list": [float(dice) for dice in score_by_parameters[index]]})  

        return summary


    def test_dataset(self, df, segmentation_class, best_parameters):
        """
        Evaluate the segmentation algorithm on the test dataset using the only one combination of parameters.
        """
        score_list = []
        segmentation_instance = segmentation_class()

        base_seed = self.random_seed  # Store the base seed to reset for each profile
        # print(f"Testing random seed: {base_seed}")

        profile_bar = tqdm(df.iterrows(), total=len(df), desc="Test Profiles", unit="profile", position=2, leave=False)

        for profile_name, row in profile_bar:

            profile_bar.set_postfix(profile=profile_name)

            # random seed debugging
            # print(f"Using random seed for {profile_name}: {base_seed}")

            # take only the slices with positive tumor mass in the ground truth
            if row["n_positive_slices"] > 0:
                
                info = self.get_profile_info(profile_name)
                profile_score = self.evaluate_profile(info, segmentation_instance, [best_parameters], random_seed=base_seed)
                score_list.append(profile_score[0])  # since we have only one combination, we take the first element

                # NOTE:increment the random seed for each profile to ensure different seeds are used for each evaluation
                base_seed += 100

        # calculate the average dice for the test dataset
        return {
            **best_parameters,
            "dice": np.mean(score_list),
            # Convert numpy float to native Python float for JSON serialization
            "dice_list": [float(dice) for dice in score_list]
        }
        


    @abc.abstractmethod
    def get_profile_info(self, profile_name):
        """
        take the informations necessary to segment
        """
        pass


    @abc.abstractmethod
    def evaluate_profile(self, info, segmentation_instance, combinations, random_seed = 1):
        """
        Evaluate the segmentation algorithm on a profile (patient) and return the average Dice coefficient.
        """
        pass
                



class SegmentationEvaluator_3D(SegmentationEvaluator):
    def __init__(self, fg_points, bg_points, random_seed=1, enhanced_func=None):
        super().__init__(fg_points, bg_points, random_seed, enhanced_func)


    def get_profile_info(self, profile_name):
        info = ProfileInfo(profile_name)
        return {
            "ground_truth_volume": info.get_ground_truth_volume(),
            "raw_volume": info.get_raw_volume(),
            "spacing": info.get_volume_spacing()
        }


    def evaluate_profile(self, info, segmentation_instance, combinations, random_seed = 1):
        """
        Evaluate the segmentation algorithm on a profile (patient) and return the average Dice coefficient.
        """
        # mappining of the parameters to the results
        dice_by_parameters = {i: [] for i in range(len(combinations))}

        gr_volume = info["ground_truth_volume"]
        real_volume = info["raw_volume"]

        if self.enhanced_func is not None:
            real_volume = self.enhanced_func(real_volume)

        spacing = info["spacing"]

        positive_volume = np.where(np.any(gr_volume, axis=(0, 1)))[0]  # Indices of slices with positive tumor mass
        middle_slice_index = positive_volume[len(positive_volume) // 2]  # Take the middle slice index
        slice_gr = gr_volume[:, :, middle_slice_index]

        # NOTE: Here to set the number of combinations of seeds to be generated for each slice, you can adjust the list_length parameter in get_agent_seeds function.
        points_config = get_agent_seeds(slice_gr, fg_points = self.fg_points, bg_points = self.bg_points, random_seed = random_seed, list_length = 10) 

        # convert the 2D points to 3D by adding the middle slice index as the z-coordinate
        points_config_3D = [(np.column_stack((points, np.full(points.shape[0], middle_slice_index))), labels) for points, labels in points_config] 
        
        for points_3D, labels in tqdm(points_config_3D, desc="3D volumes", unit="volume", position=3, leave=False):
            for index, parameters in enumerate(combinations):

                seg_parameters = parameters.copy()  # Create a copy to avoid modifying the original parameters
                seg_parameters["spacing"] = spacing  # Add the spacing to the parameters
                
                mask = segmentation_instance.segment(real_volume, points_3D, labels, seg_parameters)

                # respect of 2D, here the average is not balanced, the resampling in points_config_3D can generate diffrent number of positive slices
                sampling_dice = []

                for slice_id in range(real_volume.shape[2]):
                    slice = gr_volume[:, :, slice_id]
                    mask_slice = mask[:, :, slice_id]
                    if np.any(slice > 0) or np.any(mask_slice > 0):  # Compute Dice only when GT or prediction has positive pixels
                        dice = self.dice_coefficient_masks(mask_slice, slice)
                        sampling_dice.append(dice)

                if sampling_dice:
                    dice_by_parameters[index].append(np.mean(sampling_dice))  # Average Dice for this parameter combination and this profile

        # calculate the average dice for each parameter combination
        avg_dice_by_parameters = {index: np.mean(dices) for index, dices in dice_by_parameters.items()}
        return avg_dice_by_parameters



class SegmentationEvaluator_2D(SegmentationEvaluator):

    def __init__(self, fg_points, bg_points, random_seed=1, enhanced_func=None):
        super().__init__(fg_points, bg_points, random_seed, enhanced_func)

    def get_profile_info(self, profile_name):
        info = ProfileInfo(profile_name)
        return {
            "ground_truth_volume": info.get_ground_truth_volume(),
            "raw_volume": info.get_raw_volume()
        }

    def evaluate_profile(self, info, segmentation_instance, combinations, random_seed = 1):
        """
        Evaluate the segmentation algorithm on a profile (patient) and return the average Dice coefficient.
        """
        
        base_random_seed = random_seed  # Store the base seed to reset for each profile

        # mappining of the parameters to the results
        dice_by_parameters = {i: [] for i in range(len(combinations))}

        gr_volume = info["ground_truth_volume"]
        real_volume = info["raw_volume"]

        if self.enhanced_func is not None:
            real_volume = self.enhanced_func(real_volume)

        positive_volume = np.where(np.any(gr_volume, axis=(0, 1)))[0]  # Indices of slices with positive tumor mass

        for slice_id in tqdm(positive_volume, desc="2D positive slices", unit="slice", position=3, leave=False):
            slice_gr = gr_volume[:, :, slice_id]
            real_slice = real_volume[:, :, slice_id]

            # random seed debugging
            # print(f"Evaluating slice {slice_id} with random seed: {base_random_seed}")

            # NOTE: Here to set the number of combinations of seeds to be generated for each slice, you can adjust the list_length parameter in get_agent_seeds function.
            points_config = get_agent_seeds(slice_gr, fg_points = self.fg_points, bg_points = self.bg_points, random_seed = base_random_seed, list_length = 10)
            
            base_random_seed += 50  # Increment the random seed for each slice to ensure different seeds are used for each evaluation

            
            for points, labels in points_config:
                for index, parameters in enumerate(combinations):
                    mask = segmentation_instance.segment(real_slice, points, labels, parameters)
                    dice = self.dice_coefficient_masks(mask, slice_gr)
                    dice_by_parameters[index].append(dice)


        # calculate the average dice for each parameter combination
        avg_dice_by_parameters = {index: np.mean(dices) for index, dices in dice_by_parameters.items()}
        return avg_dice_by_parameters
