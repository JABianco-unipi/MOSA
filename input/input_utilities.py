
from tkinter import Tk, filedialog
from pathlib import Path
import config.file_config as file_config
import matplotlib.pyplot as plt
import numpy as np




def ask_image_path():
    root = Tk()
    root.withdraw()

    base_folder = file_config.PROFILES_FOLDER.resolve()


    path = filedialog.askopenfilename(
        title="Select image from MES_PROFILES",
        initialdir=base_folder,
        filetypes=[
            ("PNG images", "*.png"),
            ("All files", "*.*"),
        ],
    )

    root.destroy()

    if not path:
        return None

    selected_path = Path(path).resolve()

    if base_folder not in selected_path.parents:
        raise ValueError("Selected file must be inside MES_PROFILES.")

    return selected_path



def parse_probability(value): # function to parse probability values between 0 and 1
    value = float(value)

    if not 0 <= value <= 1:
        raise ValueError(
            "the value must be between 0 and 1."
        )

    return value




def parse_bool(value): # function to parse boolean values
    if value.lower() == "t":
        return True
    elif value.lower() == "f":
        return False
    else:
        raise ValueError(
            "the value must be either 't' or 'f'."
        )
    


    
def parse_choice(value, choices): # function to parse choice values

    if len(choices) == 0:
        raise ValueError("No choices available to select from.")
    
    value = int(value)

    if not 0 <= value < len(choices):
        raise ValueError(
            f"the number must be between 0 and {len(choices)-1}."
        )
    else:
        return choices[value]





def ask_value(prompt, parse_func, default=None): # function to ask for input values
    while True:
        user_input = input(f"{prompt}" + (f"\n in case of no response, default: {default}\n" if default is not None else "\n"))
        if not user_input and default is not None:
            return default
        try:
            return parse_func(user_input)
        except Exception as e:
            print(f"Invalid input: {e}. Please try again.")
















