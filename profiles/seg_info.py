"""
    this module is for tracking segmentation informations of a single image
    or for a whole profile (patient) containing multiple slices of images.
    it is used to manage the paths of the original images, the ground truth masks and the raw data of the images and masks.
    it is also used to extract the slice id from the image filename and to get the 3D points from the 2D points of a slice.
"""
import config.file_config as file_config
import re
from pathlib import Path
import numpy as np
from PIL import Image



class ProfileInfo:
    def __init__(self, profile_path):
        self.profile_path = Path(profile_path) # path of the profile folder containing the selected slice image
        self.profile_name = self.profile_path.name # name of the profile folder containing the selected slice image
        self.profile_or_folder = file_config.original_folder_path(self.profile_name) # path of the original folder containing the selected slice image
        self.profile_mask_folder = file_config.mask_folder_path(self.profile_name) # path of the mask folder containing the ground truth mask for the selected slice image

        self.raw_profile_path = file_config.raw_profile_path(self.profile_name) # path of the raw data profile folder containing the raw data for the selected slice image
        

    def get_spacing(self):
        # get the spacing value from the profile name
        metadata_file = self.profile_or_folder / f"{self.profile_name}.txt"
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file} in profile: {self.profile_name}")
        with open(metadata_file, "r") as f:
            for line in f:
                if line.startswith("spacing"):
                    tuple_str = line.split(":")[1].strip()
                    tuple_str = tuple_str.strip("()")
                    tuple_values = tuple(value for value in (float(x) for x in tuple_str.split(",")) if not np.isnan(value))
                    if len(tuple_values) != 3:
                        raise ValueError(
                            f"Expected 3 spatial spacing values, got {len(tuple_values)}: {tuple_values}"
                        )
                    return tuple_values

        raise ValueError(f"Spacing information not found in metadata file: {metadata_file} in profile: {self.profile_name}")

    def get_volume_spacing(self):
        spacing = self.get_spacing()
        # Convert metadata spacing (x, y, z) to NumPy volume spacing (y, x, z)
        return (spacing[1], spacing[0], spacing[2])

    def get_origin(self):
        # get the origin value from the profile name
        metadata_file = self.profile_or_folder / f"{self.profile_name}.txt"
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file} in profile: {self.profile_name}")
        with open(metadata_file, "r") as f:
            for line in f:
                if line.startswith("origin"):
                    tuple_str = line.split(":")[1].strip()
                    tuple_str = tuple_str.strip("()")
                    tuple_values = tuple(value for value in (float(x) for x in tuple_str.split(",")) if not np.isnan(value))
                    if len(tuple_values) != 3:
                        raise ValueError(
                            f"Expected 3 origin values, got {len(tuple_values)}: {tuple_values}"
                        )
                    return tuple_values

        raise ValueError(f"Origin information not found in metadata file: {metadata_file} in profile: {self.profile_name}")


    def get_raw_volume(self):
        if not self.raw_profile_path.exists():
            raise FileNotFoundError(f"Raw profile folder not found: {self.raw_profile_path} in profile: {self.profile_name}")
        if not self.raw_profile_path.is_dir():
            raise NotADirectoryError(f"Raw profile path is not a directory: {self.raw_profile_path} in profile: {self.profile_name}")
        csv_files = sorted(
            self.raw_profile_path.glob("*.csv"),
            key=file_config.slice_index_from_filename,
        )
        if not csv_files:
            raise FileNotFoundError(f"No raw CSV files found in: {self.raw_profile_path}")
        slices = []
        for file in csv_files:
            slices.append(np.loadtxt(file, delimiter=",", dtype=np.int16))
        # Stack the slices along the third dimension to create a 3D volume
        volume = np.stack(slices, axis=2)
        return volume
    
    def get_ground_truth_volume(self):
        mask_folder = file_config.mask_slices_folder_path(self.profile_name)
        if not mask_folder.exists():
            raise FileNotFoundError(f"Mask folder not found: {mask_folder}")
        if not mask_folder.is_dir():
            raise NotADirectoryError(f"Mask path is not a directory: {mask_folder}")
        png_files = sorted(
            mask_folder.glob("*.png"),
            key=file_config.slice_index_from_filename,
        )
        if not png_files:
            raise FileNotFoundError(f"No ground truth PNG files found in: {mask_folder}")
        slices = []
        for file in png_files:
            slices.append(np.array(Image.open(file)))
        # Stack the slices along the third dimension to create a 3D volume
        volume = np.stack(slices, axis=2)
        return volume


    
class SegmentationInfo(ProfileInfo):
    def __init__(self, image_path):
        self.image_path = Path(image_path) # path of the selected slice image
        self.image_file = self.image_path.name # name of the selected slice image
        self.image_name = self.image_path.stem # name of the selected slice image without extension
        self.slice_id = self.extract_slice_id()
        profile_path = self.find_profile_path() # path of the profile folder containing the selected slice image   

        super().__init__(profile_path) # initialize the ProfileInfo class with the profile path
        self.raw_file_path = file_config.raw_slice_path(self.profile_name, self.slice_id)  # path of the raw data file for the slice
        self.ground_truth_path = file_config.mask_slice_path(self.profile_name, self.slice_id)  # path of the ground truth mask file for the slice

    def find_profile_path(self):
        # find the profile folder from the image path
        if self.image_path.parent.name != file_config.SLICE_FOLDER:
            raise ValueError(f"Expected parent folder {file_config.SLICE_FOLDER}: {self.image_path}")

        if self.image_path.parents[1].name != file_config.OR_FOLDER:
            raise ValueError(f"Expected folder {file_config.OR_FOLDER}: {self.image_path}")

        if self.image_path.parents[3].name != file_config.PROFILES_FOLDER.name:
            raise ValueError(f"Expected folder {file_config.PROFILES_FOLDER}: {self.image_path}")

        return self.image_path.parents[2]
    

    def extract_slice_id(self):
        sep = file_config.FILENAME_SEPARATOR
        pattern = rf"{sep}{file_config.SLICE_NAME}{sep}(\d+)$"
        match = re.search(pattern, self.image_name)

        if match is None:
            raise ValueError(f"Cannot extract slice id from filename: {self.image_path.name}")

        return int(match.group(1))

    
    def get_display_image(self):
        if not self.image_path.exists():
            raise FileNotFoundError(f"Original image file not found: {self.image_name} in profile: {self.profile_name}")
        return np.array(Image.open(self.image_path))

    def get_ground_truth_image(self):
        if not self.ground_truth_path.exists():
            raise FileNotFoundError(f"Ground truth mask file not found: {self.ground_truth_path} in profile: {self.profile_name}")
        return np.array(Image.open(self.ground_truth_path))

    def get_raw_data(self):
        if not self.raw_file_path.exists():
            raise FileNotFoundError(f"Raw data file not found: {self.raw_file_path} in profile: {self.profile_name}")
        return np.loadtxt(self.raw_file_path, delimiter=",", dtype=np.int16)
    

    def get_3D_points(self, points_2D):
        """
        Convert 2D numpy points to 3D numpy points by adding the slice index as the z-coordinate.
        """
        if not isinstance(points_2D, np.ndarray):
            raise ValueError("The 'points_2D' parameter must be a numpy array.")
        if points_2D.ndim != 2:
            raise ValueError("The 'points_2D' parameter must be a 2D array.")
        if points_2D.shape[0] == 0:
            raise ValueError("At least one point must be provided.")
        
        points_3D = np.column_stack((points_2D, np.full(points_2D.shape[0], self.slice_id))) # add z column with the slice index
        return points_3D

    
