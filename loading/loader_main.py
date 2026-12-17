import shutil

from loading.create_files import create_csv_file
import warnings as w
import config.file_config as file_config
import loading.profiler_manager as pm
import pandas as pd



def main():
    
    if not file_config.IMAGES_FOLDER.is_dir():
        print(f"Error: Images folder '{file_config.IMAGES_FOLDER}' does not exist.")
        return

    # clear the profiles folder and create it again
    for folder in [file_config.PROFILES_FOLDER, file_config.PROFILES_RAW_FOLDER]:
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)

    pairs = {}
    
    for path in file_config.IMAGES_FOLDER.iterdir():
        
        if path.is_dir():
            w.warn("this folder is only for files")
            continue

        
        profile_name = file_config.profile_name_from_filename(path)
        if profile_name not in pairs:
            pairs[profile_name] = {"original": None, "mask": None}

        if file_config.is_segmentation_name(path):
            if pairs[profile_name]["mask"] is not None:
                print(f"Multiple segmentation files found for profile '{profile_name}'")
                return
            pairs[profile_name]["mask"] = path
        else:
            if pairs[profile_name]["original"] is not None:
                print(f"Multiple original files found for profile '{profile_name}'")
                return
            pairs[profile_name]["original"] = path


    or_list = []
    mask_list = []
    
    for profile_name, paths in pairs.items():
        try:

            if paths["original"] is None or paths["mask"] is None:
                print(f"Missing original or segmentation file for profile '{profile_name}'")
                return

            manager = pm.Pair_ProfilerManager(paths["original"], paths["mask"])

            # Create the profile folder and process the file
            manager.process()

            or_list.append(manager.or_metadata)
            mask_list.append(manager.mask_metadata)


        except ValueError as e:
            print(f"Error loading {profile_name}: {e}")
        except Exception as e:
            print(f"Unexpected error processing {profile_name}: {e}")


    if not or_list or not mask_list:
        print("Missing original or segmentation volumes.")
        return

    # create a DataFrame for both original and mask slices
    or_df = pd.DataFrame(or_list)[["name", "dimension", "sizes", "space", "origin", "spacing", "normalizing", "warnings"]]

    mask_df = pd.DataFrame(mask_list)[["name", "dimension", "sizes", "space", "origin", "spacing", "normalizing", "warnings"]]

    
    # merge the two DataFrames on the 'name' column
    merged_df = pd.merge(or_df, mask_df, how = "inner" , validate = "one_to_one", on="name", suffixes=("_img", "_seg"))

    # number of unique value to compare
    if merged_df.empty:
        print("No data to process.")
        return
    
    if merged_df.shape[0] != or_df.shape[0] or merged_df.shape[0] != mask_df.shape[0]:
        print("The number of unique names in the original and mask slices do not match.")
        return


    # CSV summary file with only the required fields
    create_csv_file(file_config.SUMMARY_FILE, merged_df, folder = file_config.PROFILES_FOLDER, dataframe =True , header = True, index = False)





if __name__ == "__main__":
    main()