"""
Estimate HU-based enhancement parameters from lesion-mask borders
and apply the resulting intensity transformation to CT images.
"""

from config.file_config import REGOLATOR_FILE
import numpy as np

import pandas as pd
from profiles.seg_info import ProfileInfo

def enhanced_preprocess(image: np.ndarray, center_hu: float, scale_hu: float) -> np.ndarray:
        """
        Transform the volume to enhance pleural features using a hyperbolic sine transformation.
        
        """
        volume = image.astype(np.float32)

        normalized = (volume - center_hu) / (scale_hu + 1e-8)
        normalized = np.clip(normalized,-3,3)
        transformed = np.arcsinh(normalized)

        # transformed = np.clip(transformed,-3,3)

        return transformed

def extract_profile_hu(ct_volume, mask_volume):
    """
    Extract HU values from the internal border of the lesion mask.

    Returns a list containing the CT value of each mask pixel
    that has at least one background pixel in its 3x3 neighborhood.
    """
    hu_values = []
    if ct_volume.shape != mask_volume.shape:
        raise ValueError("CT volume and mask volume must have the same shape.")

    for z in range(mask_volume.shape[2]):
        mask_slice = mask_volume[:, :, z]
        ct_slice = ct_volume[:, :, z]

        padded = np.pad(mask_slice, 1, constant_values=0)
        for y,x in np.argwhere(mask_slice):
            window = padded[y:y+3, x:x+3]

            # The center belongs to the mask; select it when at least one neighboring pixel belongs to the background.
            if np.any(window == 0):
                hu_values.append(int(ct_slice[y, x]))

    return hu_values if hu_values else None

def parameters_main(training_data: list, data_name: str, reset = False)-> pd.DataFrame:
    """
    This function calculates the mean and standard deviation of HU values for a given set of profiles.
    """

    # the first step is try to take HU parameters from the regolator file, if it exists
    if REGOLATOR_FILE.exists():
        df = pd.read_csv(REGOLATOR_FILE, index_col=0)
        if not reset and data_name in df.index:
            return df.loc[[data_name]]

    print("Calculating HU parameters for enhancement preprocessing ...")
    profiles_hu = []

    for profile_name in training_data:
        # take profile volumes
        profile = ProfileInfo(profile_name)
        mask_volume = profile.get_ground_truth_volume()
        ct_volume = profile.get_raw_volume()
        hu_values = extract_profile_hu(ct_volume, mask_volume)
        if hu_values is not None:
            profiles_hu.extend(hu_values)


    if not profiles_hu:
        raise ValueError(
            "Nessun HU estratto: controlla i pazienti selezionati e le maschere."
        )


    # Compute the 95th percentile used to exclude the highest HU outliers.
    percentile_95 = float(np.percentile(profiles_hu, 95))

    # filter out values above the 95th percentile to avoid extreme outliers
    hu_percentile = [hu for hu in profiles_hu if hu <= percentile_95]

    mean_hu = float(np.mean(profiles_hu))
    dev_hu = float(np.std(profiles_hu))

    mean_percentile = float(np.mean(hu_percentile))
    dev_percentile = float(np.std(hu_percentile))



    dict_hu = {
        "data_name": data_name,
        "percentile_95": round(percentile_95, 3),
        "mean_hu_95": round(mean_percentile, 3),
        "dev_hu_95": round(dev_percentile, 3),
        "mean_hu_total": round(mean_hu, 3),
        "dev_hu_total": round(dev_hu, 3),
        "list_hu_total": profiles_hu,
    }
    new_row = pd.DataFrame([dict_hu]).set_index("data_name")

    if REGOLATOR_FILE.exists():
        df.loc[data_name] = new_row.iloc[0]
    else:
        df = new_row

    df.to_csv(REGOLATOR_FILE)

    return new_row
        
     
    
