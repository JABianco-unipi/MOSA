from pathlib import Path

IMAGES_FOLDER = Path("MES_images")  # name of source folder

PROFILES_FOLDER = Path("MES_PROFILES")  # name of folder destination

PROFILES_RAW_FOLDER = Path("MES_raw_data_profiles")  # name of folder for RAW profiles

EXPERIMENTS_FOLDER = Path("MES_experiments")  # name of folder for experiments

REGOLATOR_FOLDER = Path("regolator")  # path to regolator folder

REGOLATOR_FILE = REGOLATOR_FOLDER / "regolator.csv"  # path to regolator file

VALIDATION_FOLDER = "validation"  # name of folder for validation

TEST_FOLDER = "test"  # name of folder for test

RESULTS_FOLDER = "results"  # name of folder for results

SUMMARY_FILE = "summary.csv"  # name of metadata summary of all inspected files

OR_FOLDER = "Original"  # folder for ORIGINAL file

MASK_FOLDER = "Mask"  # folder for MASK file

SLICE_FOLDER = "Slices"  # subfolder of OR/MASK folders

SLICE_NAME = "slice"  # slice name for original file in metadata info

FILENAME_SEPARATOR = "_"  # type of separator in file name format

SEG_TAG = "seg"  # tag in mask file name

SEG_SUFFIX = f"{FILENAME_SEPARATOR}{SEG_TAG}" # suffix for mask file name

MASK_NAME = "segmentation"  # slice name for mask file in metadata info

OR_NAME = "original"  # slice name for original file in metadata info

SAM_MODELS_FOLDER = Path("models")  # folder for SAM models

SAM_MODELS = {
    "SAM (ViT-B)": {"type": "vit_b", "path": SAM_MODELS_FOLDER / "sam_vit_b_01ec64.pth"},
    "SAM (ViT-L)": {"type": "vit_l", "path": SAM_MODELS_FOLDER / "sam_vit_l_0b3195.pth"},
    "SAM (ViT-H)": {"type": "vit_h", "path": SAM_MODELS_FOLDER / "sam_vit_h_4b8939.pth"}
}

NORMALIZE = 65535

def is_segmentation_name(filename):
    name = Path(filename).stem.lower()
    return name.endswith(SEG_SUFFIX)

def profile_name_from_filename(filename):
    name = Path(filename).stem

    if is_segmentation_name(filename):
        return name[:-len(SEG_SUFFIX)]

    return name

def profile_path(profile_name):
    return PROFILES_FOLDER / profile_name


def original_folder_path(profile_name):
    return profile_path(profile_name) / OR_FOLDER


def mask_folder_path(profile_name):
    return profile_path(profile_name) / MASK_FOLDER


def original_slices_folder_path(profile_name):
    return original_folder_path(profile_name) / SLICE_FOLDER


def mask_slices_folder_path(profile_name):
    return mask_folder_path(profile_name) / SLICE_FOLDER


def raw_profile_path(profile_name):
    return PROFILES_RAW_FOLDER / profile_name


def original_metadata_path(profile_name):
    return original_folder_path(profile_name) / f"{profile_name}.txt"


def mask_metadata_path(profile_name):
    sep = FILENAME_SEPARATOR
    return mask_folder_path(profile_name) / f"{profile_name}{sep}{SEG_TAG}.txt"


def original_slice_filename(profile_name, slice_id):
    sep = FILENAME_SEPARATOR
    return f"{profile_name}{sep}{SLICE_NAME}{sep}{slice_id:04d}.png"


def mask_slice_filename(profile_name, slice_id):
    sep = FILENAME_SEPARATOR
    return f"{profile_name}{sep}{SEG_TAG}{sep}{SLICE_NAME}{sep}{slice_id:04d}.png"


def raw_slice_filename(profile_name, slice_id):
    sep = FILENAME_SEPARATOR
    return f"{profile_name}{sep}{SLICE_NAME}{sep}{slice_id:04d}.csv"


def original_slice_path(profile_name, slice_id):
    return original_slices_folder_path(profile_name) / original_slice_filename(profile_name, slice_id)


def mask_slice_path(profile_name, slice_id):
    return mask_slices_folder_path(profile_name) / mask_slice_filename(profile_name, slice_id)


def raw_slice_path(profile_name, slice_id):
    return raw_profile_path(profile_name) / raw_slice_filename(profile_name, slice_id)

def slice_index_from_filename(path):
    return int(Path(path).stem.rsplit(FILENAME_SEPARATOR, 1)[-1])

def set_experiments_folder_path(set_name):
    return EXPERIMENTS_FOLDER / set_name

def validation_folder_path(set_name):
    return set_experiments_folder_path(set_name) / VALIDATION_FOLDER


def test_folder_path(set_name):
    return set_experiments_folder_path(set_name) / TEST_FOLDER


def validation_results_folder_path(set_name):
    return validation_folder_path(set_name) / RESULTS_FOLDER


def test_results_folder_path(set_name):
    return test_folder_path(set_name) / RESULTS_FOLDER

def seeds_test_folder_path(set_name, fg_points, bg_points):
    sep = FILENAME_SEPARATOR
    return test_results_folder_path(set_name) / f"seeds{sep}fg{fg_points}{sep}bg{bg_points}"

def final_test_original_folder_path(set_name, fg_points, bg_points):
    return seeds_test_folder_path(set_name, fg_points, bg_points) / "raw"

def final_test_enhanced_folder_path(set_name, fg_points, bg_points):
    return seeds_test_folder_path(set_name, fg_points, bg_points) / "enhanced"

def seeds_validation_folder_path(set_name, fg_points, bg_points):
    sep = FILENAME_SEPARATOR
    return validation_results_folder_path(set_name) / f"seeds{sep}fg{fg_points}{sep}bg{bg_points}"

def final_validation_original_folder_path(set_name, fg_points, bg_points):
    return seeds_validation_folder_path(set_name, fg_points, bg_points) / "raw"

def final_validation_enhanced_folder_path(set_name, fg_points, bg_points):
    return seeds_validation_folder_path(set_name, fg_points, bg_points) / "enhanced"

def get_seeds_from_filename(filename):
    name = Path(filename).stem
    parts = name.split(FILENAME_SEPARATOR)
    fg_points = int(parts[-2][2:])  # Assuming format 'fgXX'
    bg_points = int(parts[-1][2:])  # Assuming format 'bgXX'
    return fg_points, bg_points

def summary_file_name(algorithm_name):
    sep = FILENAME_SEPARATOR
    return f"{algorithm_name}{sep}summary.csv"

def get_algorithm_from_filename(filename):
    name = Path(filename).stem
    sep = FILENAME_SEPARATOR
    suffix = f"{sep}summary"
    if not name.endswith(suffix):
        raise ValueError(f"Not an algorithm summary file: {filename}")
    return name[:-len(suffix)]

def experiments_log_file_path():
    return EXPERIMENTS_FOLDER / "experiments_log.json"


