""" 
this module modeule define the patient sets and the corresponding ground truth sets for the segmentation results
in particular, the sets are defined with 80% of the patients for validation and 20% of the patients for testing.
the discrimanation for the sets is based on the quantity of tumor mass in the ground truth in mm3
"""


import config.file_config as file_config
from profiles.seg_info import ProfileInfo
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit



def patient_info(info):

    if not isinstance(info, ProfileInfo):
        raise TypeError("info must be an instance of ProfileInfo")

    gr_volume = info.get_ground_truth_volume()
    raw_volume = info.get_raw_volume()
    spacing = info.get_spacing()
    profile_name = info.profile_name

    if raw_volume.shape != gr_volume.shape:
        raise ValueError(
            f"Geometry mismatch for {profile_name}: "
            f"raw_volume={raw_volume.shape}, ground_truth={gr_volume.shape}"
        )

    # the number of pixels in the ground truth mask
    n_gr_pixels = np.count_nonzero(gr_volume)

    # tumor mass s calculated in mm3 using the spacing values
    tumor_mass_mm3 = n_gr_pixels * spacing[0] * spacing[1] * spacing[2]

    # number of slices in the raw volume
    n_slices = raw_volume.shape[2]

    # number of slices with positive tumor mass in the ground truth
    n_positive_slices = np.count_nonzero(np.any(gr_volume, axis=(0, 1)))

    # take the first and last slice with positive tumor mass in the ground truth
    first_positive_slice = np.min(np.where(np.any(gr_volume, axis=(0, 1)))[0]) if n_positive_slices > 0 else None

    last_positive_slice = np.max(np.where(np.any(gr_volume, axis=(0, 1)))[0]) if n_positive_slices > 0 else None

    # HU average value in the tumor mass in the ground truth
    hu_values = raw_volume[gr_volume > 0]
    average_hu = np.mean(hu_values) if hu_values.size > 0 else None



    return {
        "profile_name": profile_name,
        "tumor_mass_mm3": tumor_mass_mm3,
        "n_slices": n_slices,
        "n_positive_slices": n_positive_slices,
        "first_positive_slice": first_positive_slice,
        "last_positive_slice": last_positive_slice,
        "tumor_average_hu": average_hu
    }


    
def define_patient_sets(random_seed = 1):
    """
    
    Return 10 stratified patient splits based on ground-truth tumor volume in mm3.

    Patients are divided into 3 tumor-volume groups using quantiles of the
    ground-truth tumor volume. A 10-fold stratified cross-validation is then
    applied so that each fold preserves the distribution of the tumor-volume
    groups.

    Each returned split contains a training set and a validation set.

    """
    # define list to take all important information for the patients and the corresponding ground truth
    patients_info = []
    profiles_path = file_config.PROFILES_FOLDER
    for patient in profiles_path.iterdir():

        if not patient.is_dir():
            continue

        # take all the slice images for the patient in order to calculate the total tumor mass in the ground truth for the patient
        patients_info.append(patient_info(ProfileInfo(patient)))


    df =  pd.DataFrame(patients_info)
    df.set_index("profile_name", inplace=True)

    # define the groups based on the tumor mass in the ground truth in mm3
    df["tumor_group"] = pd.qcut(df["tumor_mass_mm3"], q=3, labels=["low", "medium", "high"])

    # define the stratified sets using StratifiedShuffleSplit

    splitter = StratifiedShuffleSplit(n_splits=10, test_size=0.2, random_state=random_seed)

    sets = {}

    for i, (val_index, test_index) in enumerate(splitter.split(df, df["tumor_group"])):
        sets[f"set_{i+1}"] = {
            "val": df.iloc[val_index],
            "test": df.iloc[test_index]
        }

    return sets



    

