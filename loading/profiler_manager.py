from pathlib import Path
import config.file_config as file_config

import loading.loader_utilities as loader
import loading.create_files as file_creator


""" profiler manager to manage the creation of files and folders for profiles and masks """

class Pair_ProfilerManager:
    def __init__(self, source_or_path, source_mask_path):

        self.source_or_path = Path(source_or_path) # Path object for the source file
        self.source_mask_path = Path(source_mask_path) # Path object for the source file
        self.file_or_name = self.source_or_path.name # File name with extension
        self.file_mask_name = self.source_mask_path.name # File name with extension

        mask_profile_name = file_config.profile_name_from_filename(self.file_mask_name) # Profile name derived from the file name
        or_profile_name = file_config.profile_name_from_filename(self.file_or_name) # Profile name

        if mask_profile_name != or_profile_name:
            raise ValueError(f"Profile names derived from the original and mask files do not match: {or_profile_name} vs {mask_profile_name}")

        # Profile name derived from the file name
        self.profile_name = or_profile_name


        # Create the profile folder path based on the profile name
        self.profile_folder = file_config.profile_path(self.profile_name)


        # Create mask folder path of a profile
        self.mask_folder = file_config.mask_folder_path(self.profile_name)
               
        # Create slice folder path of a profile
        self.slice_mask_folder = file_config.mask_slices_folder_path(self.profile_name)

        # Create original folder path of a profile
        self.or_folder = file_config.original_folder_path(self.profile_name)

        # Create slice folder path of a profile
        self.slice_or_folder = file_config.original_slices_folder_path(self.profile_name)

        # create the raw data profile folder path based on the profile name
        self.raw_data_profile_folder = file_config.raw_profile_path(self.profile_name)

        self.or_volume, self.or_metadata = self.load(self.source_or_path)  # Load original file content

        self.mask_volume, self.mask_metadata = self.load(self.source_mask_path)  # Load mask file content
        
        self.mask_aligned, self.mask_metadata = loader.align_mask_to_original(
            self.mask_volume,
            self.mask_metadata,
            self.or_volume,
            self.or_metadata     
        )  # Align mask to original

        # Normalize the original volume for visualization
        self.or_display_volume, self.or_metadata = loader.normalize_volume(
            self.or_volume,
            self.or_metadata,
            file_config.NORMALIZE
        )  # Create a copy to avoid modifying the original metadata


        

    def load(self, path):
        volume, metadata = loader.load_volume(path)

        return volume, metadata

    

    

    @property
    def or_spacing(self):

        return self.or_metadata["spacing"]

    @property
    def or_origin(self):

        return self.or_metadata["origin"]

    @property
    def or_directions(self):

        return self.or_metadata["directions"]


    

    @property
    def mask_spacing(self):

        return self.mask_metadata["spacing"]

    @property
    def mask_origin(self):

        return self.mask_metadata["origin"]

    @property
    def mask_directions(self):

        return self.mask_metadata["directions"]


    
    def create_profile_folder(self):
        self.profile_folder.mkdir(exist_ok=True)

    def create_raw_data_profile_folder(self):
        self.raw_data_profile_folder.mkdir(exist_ok=True)
   

    def create_metadata_files(self):

        file_creator.create_txt_file(
            self.file_mask_name,
            self.mask_metadata,
            folder=str(self.mask_folder),
        )
        
        file_creator.create_txt_file(
            self.file_or_name,
            self.or_metadata,
            folder=str(self.or_folder),
        )

    def create_png_files(self):
    
        for z in range(self.or_volume.shape[2]):
            slice_data = loader.set_volume_slice(self.mask_aligned, z)
            slice_name = file_config.mask_slice_filename(self.profile_name, z)

            file_creator.create_png_mask_file(
                slice_name,
                slice_data,
                folder=str(self.slice_mask_folder),
            )

            slice_data = loader.set_volume_slice(self.or_display_volume, z)
            slice_name = file_config.original_slice_filename(self.profile_name, z)

            file_creator.create_png_or_file(
                slice_name,
                slice_data,
                folder=str(self.slice_or_folder),
            )


    def create_raw_csv_file(self):
        for z in range(self.or_volume.shape[2]):
            slice_data = loader.set_volume_slice(self.or_volume, z)
            slice_name = file_config.raw_slice_filename(self.profile_name, z)

            file_creator.create_csv_file(
                slice_name,
                slice_data,
                folder=str(self.raw_data_profile_folder),
                dataframe=False,
                header=False,
                index=False
            )

    def process(self):
        self.create_raw_data_profile_folder()
        self.create_profile_folder()
        self.create_metadata_files()
        self.create_png_files()
        self.create_raw_csv_file()