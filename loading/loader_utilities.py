"""
medical volume loader for medical immages segmentation
Supported: 
    - NRRD (.nrrd / .nhdr)

Returns:
    metadata (dict)
    spacing (dx, dy, dz)
    volume (3D numpy array)
"""

#%% Basic Libraries
import numpy as np

import SimpleITK as sitk

#%% Medical libraries
import nrrd           # NRRD

from pathlib import Path
import config.file_config as file_config




def load_volume(path):
    
    path = Path(path)
    lower = path.name.lower()

    # file check
    if lower.endswith(".nrrd") or lower.endswith(".nhdr"):
        return load_NRRD(path)
    else:
        raise ValueError(f"Unsupported file format: {path}")



# NRRD Utilities
def get_space_NRRD(header,warnings_list):

    if "space directions" in header:

        dirs = header["space directions"]

        spacing = []
        directions = []

        for i in range(len(dirs)):

            if dirs[i] is None:
                spacing.append(1.0)
                # Create a zero vector with a 1 in the i-th position to represent the default direction for that axis
                zero_vector = np.zeros(3)
                zero_vector[i] = 1.0
                directions.extend(zero_vector.tolist())
                warnings_list.append("One space direction is None. Using default direction of [0, 0, 0] with spacing of 1.0.")

            else:
                norm = float(np.linalg.norm(dirs[i]))
                for element in dirs[i]:
                    # avoid division by zero, if norm is zero, append 0.0 to directions
                    if np.isclose(norm, 0.0):
                        directions.append(0.0)
                    else:
                        directions.append(float(element) / norm)

                spacing.append(norm)

        return tuple(spacing), tuple(directions)

    elif "spacings" in header:

        s = header["spacings"]

        spacing = tuple(float(x) for x in s)
        directions = tuple(np.eye(len(spacing)).ravel())  # Identity matrix for directions
        return spacing, directions
    else:
        warnings_list.append("Spacing information missing. Using default (1.0, 1.0, 1.0).")
        return (1.0, 1.0, 1.0), tuple(np.eye(3).ravel())  # Default spacing and identity directions
    
# NRRD Utilities
def get_origin_NRRD(header,warnings_list):
    if "space origin" in header:
        origin = header["space origin"]

        final_origin = []
        for o in origin:
            if o is None:
                final_origin.append(0.0)
                warnings_list.append("One space origin is None. Using default origin of 0.0.")
            else:
                final_origin.append(float(o))

        return tuple(final_origin[:3])
    else:
        warnings_list.append("Origin information missing. Using default (0.0, 0.0, 0.0).")
        return (0.0, 0.0, 0.0)
    

def print_volume_info(path):
    header = nrrd.read_header(path)
    for key, value in header.items():
        print(f"{key}: {value}")


# LOAD NRRD
def load_NRRD(path):

    path = Path(path)
    volume, header = nrrd.read(path)
    returned_volume = volume.copy()  # Create a copy to avoid modifying the original volume

    warnings_list = []

    # Ensure 3D
    if volume.ndim == 2:
        returned_volume = returned_volume[:, :, np.newaxis]
        warnings_list.append("2D image expanded to 3D image")

    if volume.ndim == 4:
        # take the first component in the 4D image (assuming the first axis is the component/channel axis)
        component = 0
        returned_volume = returned_volume[component, :, :, :]
        warnings_list.append("4D image reduced to 3D image by selecting component 0")
        
    returned_volume = np.transpose(returned_volume, (1, 0, 2))  # Transpose to y, x, z order
    
    spacing, directions = get_space_NRRD(header,warnings_list)
    origin = get_origin_NRRD(header,warnings_list)
    
    profile_name = file_config.profile_name_from_filename(path)
    is_mask = file_config.is_segmentation_name(path)

    metadata = {
        "name": profile_name,
        "slice type": file_config.MASK_NAME if is_mask else file_config.OR_NAME,
        "format": "NRRD",
        "type": str(header.get("type", "")),
        "dimension": int(header.get("dimension", volume.ndim)),
        "sizes": tuple(int(value) for value in header.get("sizes", volume.shape)),
        "origin": origin,
        "encoding": str(header.get("encoding", "")),
        "space": str(header.get("space", "")),
        "normalizing": "",
        "spacing": spacing,
        "directions": directions,
        "warnings": ";".join(warnings_list) if warnings_list else "",
    }

    return returned_volume, metadata




def normalize_volume(volume, metadata, norm_value):
    """
    Normalize the volume  for visualization.
    """
    data = volume.astype(np.float32, copy=True)  # Create a copy to avoid modifying the original volume
    min_val = np.min(data)
    max_val = np.max(data)
    # print(f"Normalizing volume: min={min_val}, max={max_val}")
    # print (f"{volume.dtype}")
    
    # volume normalization
    normalized = (data - min_val) / (max_val - min_val + 1e-8)
    normalized = (normalized * norm_value).astype(np.uint16)
    
    metadata["normalizing"] = f"[0, {norm_value}]"

    return normalized, metadata




def set_volume_slice(volume, z):
    if volume.ndim != 3:
        raise ValueError("Volume must be 3D")
    if z < 0 or z >= volume.shape[2]:
        raise ValueError(f"Slice index {z} is out of bounds for volume with shape {volume.shape}")
    img = volume[:, :, z]
    return img


def volume_to_sitk_image(volume, metadata):
    # my volume: y, x, z
    # SimpleITK: z, y, x
    sitk_array = np.transpose(volume, (2, 0, 1))

    directions = tuple(float(x) for x in metadata["directions"] if not np.isnan(x))
    spacing = tuple(float(x) for x in metadata["spacing"] if not np.isnan(x))
    origin = tuple(float(x) for x in metadata["origin"])

    direction_dim = int(np.sqrt(len(directions)))

    # Check if the length of directions is a perfect square
    if direction_dim * direction_dim != len(directions):
        raise ValueError(f"Invalid directions length: {len(directions)}")

    # Check if the length of origin matches the direction dimension
    if len(origin) != direction_dim:
        raise ValueError(
            f"Origin length {len(origin)} does not match direction dimension {direction_dim}"
        )


    if metadata["space"].lower() == "right-anterior-superior":
        ras_to_lps = np.eye(direction_dim)
        ras_to_lps[0, 0] = -1.0
        ras_to_lps[1, 1] = -1.0

        origin = tuple(ras_to_lps @ np.array(origin))

        direction_matrix = np.array(directions).reshape(direction_dim, direction_dim)
        directions = tuple((ras_to_lps @ direction_matrix).ravel())

    image = sitk.GetImageFromArray(sitk_array)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    image.SetDirection(directions)

    

    return image

    

def align_mask_to_original(mask_volume, mask_metadata, original_volume, original_metadata):
    """
    Align the mask volume to the original volume using SimpleITK.
    """
    
    # Load original and mask volumes using SimpleITK
    original_image = volume_to_sitk_image(original_volume, original_metadata)
    mask_image = volume_to_sitk_image(mask_volume, mask_metadata)
    # Check if the mask is already aligned with the original with a tolerance of 1e-5
    if original_image.IsCongruentImageGeometry(mask_image, 1e-5, 1e-5):
        # Convert the mask back to a numpy array and return it
        mask_image = sitk.GetArrayFromImage(mask_image).transpose(1, 2, 0)
        return mask_image, mask_metadata # Already aligned, return as is


    # Resample the mask to match the original volume
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(original_image)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)  # Use nearest neighbor for masks
    resampler.SetDefaultPixelValue(0)  # Set default value for areas outside the mask
    aligned_mask_image = resampler.Execute(mask_image)

    warning = "Mask aligned to original volume"
    mask_aligned_metadata = mask_metadata.copy()
    if mask_aligned_metadata["warnings"]:
        mask_aligned_metadata["warnings"] += f"; {warning}"
    else:
        mask_aligned_metadata["warnings"] = warning

    # Convert the aligned mask back to a numpy array
    aligned_mask_volume = sitk.GetArrayFromImage(aligned_mask_image)

    # array from SimpleITK is in z, y, x order, so we need to transpose it to y, x, z order to match numpy array convention
    aligned_mask_volume = np.transpose(aligned_mask_volume, (1, 2, 0))

    return aligned_mask_volume, mask_aligned_metadata
