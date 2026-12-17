
from input.input_utilities import ask_image_path
from input.take_seeds import get_display_seeds
from profiles.seg_info import SegmentationInfo
import regolator.regolator_manager as reg_manager

from segmentation.seg_methods import Segmentation_2D, Segmentation_3D
from config.algorithm_config import no_bg_points_algorithm, selected_algorithms, ALGORITHMS
import matplotlib.pyplot as plt
import numpy as np
from config.file_config import PROFILES_FOLDER

import warnings


def display_masks(display_image, gr_mask, masks):
    n_masks = len(masks)

    fig = plt.figure(figsize=(5 * max(2, n_masks), 10), constrained_layout=True)

    # Create one row for the original and ground truth and one row for the masks
    top_figure, bottom_figure = fig.subfigures(2, 1)

    top_axes = top_figure.subplots(1, 2, sharex=True, sharey=True)

    top_axes[0].imshow(display_image, cmap="gray")
    top_axes[0].set_title("Original", fontsize=18, fontweight="semibold")
    top_axes[0].axis("off")

    top_axes[1].imshow(display_image, cmap="gray")
    overlay_gr = np.ma.masked_where(gr_mask == 0, gr_mask)  # create a masked array where the ground truth mask is zero
    top_axes[1].imshow(overlay_gr, cmap="Reds", alpha=0.6, vmin=0, vmax=1)  # overlay the ground truth mask on the original image
    top_axes[1].set_title("Ground truth overlay", fontsize=18, fontweight="semibold")
    top_axes[1].axis("off")

    bottom_axes = bottom_figure.subplots(1, n_masks, sharex=True, sharey=True)
    bottom_axes = np.atleast_1d(bottom_axes)

    for ax, (algorithm, mask) in zip(bottom_axes, masks.items()):
        ax.imshow(display_image, cmap="gray")
        overlay = np.ma.masked_where(mask == 0, mask)  # create a masked array where the mask is zero
        ax.imshow(overlay, cmap="Blues", alpha=0.6, vmin=0, vmax=1)  # overlay the mask on the original image
        ax.set_title(f"{algorithm}", fontsize=18, fontweight="semibold")
        ax.axis("off")

    plt.show()




def visualize_mode(algorithms, enhance=False, enhance_reset=False):
    """
    This function implements the visualization mode of the application.
    It allows the user to select an image slice and visualize the segmentation results on it.
    """
    # ask for the input image path and load the image
    image_path = ask_image_path()
    if image_path is None:
        print("No image selected. Exiting.")
        return
    # check and load the image and the corresponding segmentation information
    info = SegmentationInfo(image_path)
    display_image = info.get_display_image()
    raw_image = info.get_raw_data()
    gr_mask = info.get_ground_truth_image()

    if enhance:
        # use all profiles in the PROFILES_FOLDER
        profiles_path = PROFILES_FOLDER
        profile_name = info.profile_name
        reg_set = [profile for profile in profiles_path.iterdir() if profile.is_dir() if profile.name != profile_name]
        # Calculate the mean and standard deviation of HU values for the enhancement preprocessing using all profiles
        hu_stats = reg_manager.parameters_main(reg_set, f"{profile_name}_all", reset=enhance_reset)
        center_hu = hu_stats.iloc[0]["mean_hu_95"]
        scale_hu = hu_stats.iloc[0]["dev_hu_95"]

        # Apply the enhancement preprocessing to the raw image
        display_image = reg_manager.enhanced_preprocess(raw_image, center_hu, scale_hu)

    # Call the visualization function
    points, labels = get_display_seeds(display_image)

    selected_algorithms_list = selected_algorithms(algorithms)
    for algorithm in selected_algorithms_list:
        if no_bg_points_algorithm(algorithm):
            if labels[labels != 1].size > 0:  # Ensure that background points are not used:
                warnings.warn(f"{algorithm} algorithm works with foreground points. The background points will be ignored.")
            break  # Only need to check once for region growing algorithm

    generated_masks = {}
    
    for algorithm in selected_algorithms_list:
        input_class, segmentation_class = ALGORITHMS[algorithm]
        input_instance = input_class()
        parameters = input_instance.get_display_parameters()  # get the parameters from the user
        segmentation_instance = segmentation_class()

        if isinstance(segmentation_instance, Segmentation_3D):
            volume = info.get_raw_volume()
            if enhance:
                # Apply the enhancement preprocessing to the volume
                volume = reg_manager.enhanced_preprocess(volume, center_hu, scale_hu)
            parameters["spacing"] = info.get_volume_spacing()
            mask_3D = segmentation_instance.segment(volume, info.get_3D_points(points), labels, parameters)
            mask = mask_3D[:,:,info.slice_id]  # extract the mask for the selected slice
        elif isinstance(segmentation_instance, Segmentation_2D):
            image = raw_image
            if enhance:
                # Apply the enhancement preprocessing to the image
                image = display_image
            mask = segmentation_instance.segment(image, points, labels, parameters)
        else:
            raise ValueError(f"Unsupported segmentation class: {segmentation_class}")
        generated_masks[algorithm] = mask

    display_masks(display_image, gr_mask, generated_masks)
    
    return