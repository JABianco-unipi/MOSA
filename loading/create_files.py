
import os
import pandas as pd
from PIL import Image
from PIL import PngImagePlugin

""" 
This module define all type of files that can be created from the NRRD file.
"""



def create_txt_file(file_name, data, folder=None):
    if folder:
        os.makedirs(folder, exist_ok=True)

    name = os.path.splitext(os.path.basename(file_name))[0]
    file_path = os.path.join(folder or ".", f"{name}.txt")

    with open(file_path, "w", encoding="utf-8") as txt_file:
        for key, value in data.items():
            txt_file.write(f"{key}: {value}\n")



def create_csv_file(file_name, data, folder=None, dataframe=False, header=True, index=False):
    if folder:
        os.makedirs(folder, exist_ok=True)

    name = os.path.splitext(os.path.basename(file_name))[0]
    file_path = os.path.join(folder or ".", f"{name}.csv")
    if dataframe:
        df = data
    else:
        df = pd.DataFrame(data)
    df.to_csv(file_path, index=index, header=header)



def create_png_mask_file(file_name, data, folder=None):
    if folder:
        os.makedirs(folder, exist_ok=True)

    name = os.path.splitext(os.path.basename(file_name))[0]
    file_path = os.path.join(folder or ".", f"{name}.png")

    data = data.astype("uint8") # format for PIL image

    # Convert the mask array to a palette-indexed PIL image
    image = Image.fromarray(data, mode="P")


    palette = [0] * 768
    palette[0:3] = [0, 0, 0]        # Index 0: black
    palette[3:6] = [255, 255, 255]  # Index 1: white

    image.putpalette(palette)

    # Create a PngInfo object to store metadata
    png_info = PngImagePlugin.PngInfo()

    # Add metadata to the PngInfo object
    png_info.add_text("Description", "This is an indexed PNG image created from NRRD file.")

    # Save the image with metadata
    image.save(file_path, "PNG", pnginfo=png_info)



def create_png_or_file(file_name, data, folder=None):
    if folder:
        os.makedirs(folder, exist_ok=True)

    name = os.path.splitext(os.path.basename(file_name))[0]
    file_path = os.path.join(folder or ".", f"{name}.png")

    # Convert the data to a PIL Image
    image = Image.fromarray(data)


    # Create a PngInfo object to store metadata
    png_info = PngImagePlugin.PngInfo()

    # Add metadata to the PngInfo object
    png_info.add_text("Description", "This is a PNG image created from NRRD file.")

    # Save the image with metadata
    image.save(file_path, "PNG", pnginfo=png_info)
    