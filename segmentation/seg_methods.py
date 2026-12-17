""" 
2D and 3D Segmentation methods for NRRD files. 
    This module provides functions to perform segmentation on NRRD files:

    - Region Growing Algorithm
    - Random Walk algorithm
    - U_Net based segmentation

"""


import numpy as np
from scipy import ndimage
from scipy.special import expit # sigmoid

from skimage.segmentation import random_walker
from segment_anything import SamPredictor, sam_model_registry

import abc

import torch
from segmentation.check_utilities import Regiongrowing_check, SAM_check, Randomwalk_check_2D, Randomwalk_check_3D
    
    


class SegmentationMethod(abc.ABC):

    def __init__(self):
        self.image = None
        self.preprocessing = None


    @abc.abstractmethod
    def segment(self, image: np.ndarray, points: np.ndarray, labels: np.ndarray, parameters: dict) -> np.ndarray:
        """
        Arguments
        ---------
        image : numpy.ndarray
            2D: shape (H, W), axis order (y, x).
            3D: shape (H, W, D), axis order (y, x, z).

        points : numpy.ndarray
            2D: shape (N, 2), coordinates (y, x).
            3D: shape (N, 3), coordinates (y, x, z).
            N = number of seed points.

        labels : numpy.ndarray
            Shape: (N,), one label per seed point.
            Foreground: 1.
            Background: 2.

        parameters : dict
            Method-specific parameters.

        Returns
        -------
        numpy.ndarray
            Binary mask with the same shape and axis order as `image`.
            
        """
        pass


class Segmentation_2D(SegmentationMethod):

    def __init__(self):
        super().__init__()


class Segmentation_3D(SegmentationMethod):

    def __init__(self):
        super().__init__()
        self.spacing = None



class RegionGrowingSegmentation(Segmentation_2D):

    def __init__(self):
        super().__init__()

        
    def preprocess(self, image):
        # REGION GROWING (need 0-255 matrices BUT with float dtype)
        img_gray = image.astype(np.float32)
        # edge detection (computed on grayscale)
        gx = ndimage.sobel(img_gray, axis=1)
        gy = ndimage.sobel(img_gray, axis=0)
        img_grad = np.hypot(gx, gy)
        # normalize gradient matrix to [0,1] for stability
        p = np.percentile(img_grad, 99)
        img_grad = np.clip(img_grad / (p + 1e-8), 0, 1)
        return {"gray": img_gray, "edge": img_grad}

    


    def segment(self, image, points, labels, parameters):
        """
        Interactive region growing segmentation with optional RGB/grayscale similarity,
        robust seed estimation, edge-aware filtering, morphological cleanup, and
        selective hole filling.
        
        Parameters keys expected
        ------------------------

        threshold : float
            threshold that represents HU values.
        
        robust : bool
            Uses robust 3×3 trimmed mean seed estimation to reduce noise sensitivity.
        
        use_edges : bool
            Adds gradient-based edge stopping constraint.
        
        grad_edge : float (0–1)
            Maximum normalized gradient allowed for region growing (lower = stricter).
        
        erosion : bool
            Applies morphological opening to break thin connections before labeling.
        
        fill_hole : bool
            Enables selective filling of small internal holes.
        
        max_hole_size : int
            Maximum pixel area of holes to fill.
        """
        

        # default values if parameters does not contain those
        thres = parameters.get("threshold", 50)
        robust = parameters.get("robust", True)
        use_edges = parameters.get("use_edges", True)
        max_grad_edge = parameters.get("grad_edge", 0.5)
        erosion = parameters.get("erosion", False)
        fill_hole = parameters.get("fill_hole", True)
        max_hole_size = parameters.get("max_hole_size", 100)

        Regiongrowing_check(image, points, labels)

        result = np.zeros_like(image, dtype=np.uint8)  # Initialize mask with zeros

        points = points[labels == 1]  # Assuming label '1' is for foreground

        for point in points:

            y = int(point[0])
            x = int(point[1])


            if image is not self.image:
                self.image = image
                self.preprocessing = self.preprocess(image)

            # select the seed value
            if robust:
                # grayscale
                patch_gray = self.preprocessing["gray"][
                    max(0, y-1):min(self.preprocessing["gray"].shape[0], y+2),
                    max(0, x-1):min(self.preprocessing["gray"].shape[1], x+2)
                ].astype(np.float32)
                vals_gray = patch_gray.flatten()
                med_gray = np.median(vals_gray)
                dist_gray = np.abs(vals_gray - med_gray)
                keep_idx = np.argsort(dist_gray)[:5]
                seed_val_gray = vals_gray[keep_idx].mean()
            else:
                # pixel-perfect estimator
                seed_val_gray = self.preprocessing["gray"][y, x]

            diff = np.abs(self.preprocessing["gray"] - seed_val_gray) # in FLOAT 32
            
            # apply region growing
            mask = diff <= thres
            
            # post-processing: integrate edge information
            if use_edges:
                # integrates edges by removing all area with grad greater thatn max_grad_edge
                mask = mask & (self.preprocessing["edge"] <= max_grad_edge)
            
            # post-processing: small erosion+dilation to break small connections between zones
            if erosion:
                mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)))
                
            # extraction of single connected component
            labeled, _ = ndimage.label(mask)
            seed_label = labeled[y, x]
            if seed_label == 0:
                continue  # Skip if the seed point is not in any region
            region = (labeled == seed_label)
            
            # post-processing: fill small holes
            if fill_hole:
                # holes = internal background of the region
                holes = ndimage.binary_fill_holes(region) & (~region)
                # label holes
                hole_labels, _ = ndimage.label(holes)
                # compute hole sizes
                hole_sizes = np.bincount(hole_labels.ravel())
                # keep only small holes
                small_idx = np.where(hole_sizes <= max_hole_size)[0]
                small_idx = small_idx[small_idx!=0]
                # skip label 0 (not-holes) in the remote case that it is small too
                small_holes = np.isin(
                    hole_labels,
                    small_idx
                )
                # fill only small holes
                region = region | small_holes

            result = result | region

        return result

class SAMSegmentation(Segmentation_2D): # usare un parametro per preprocessing
    def __init__(self):
        super().__init__()
        self.model_path = None
        self.model_type = None
        self.predictor = None
        self.sam = None
        self.points = None
        self.labels = None
        self.probabilities = None
        self.sam_device = "cuda" if torch.cuda.is_available() else "cpu"

    def preprocess(self, image, predictor):
    
        sam_image = self.prepare_sam_image(image)
        predictor.set_image(sam_image)

    
    def prepare_sam_image(self, image):
        if image.dtype == np.uint8:
            sam_image = image
        else:
            image = image.astype(np.float32)
            # normalize to 0-1
            image = (image - image.min()) / (image.max() - image.min() + 1e-8)

            # convert to 0-255 and uint8
            sam_image = (image * 255).astype(np.uint8)

        # convert to 3-channel if needed
        if sam_image.ndim == 2:
            sam_image = np.stack([sam_image, sam_image, sam_image], axis=-1)

        return sam_image

    def segment(self, image, points, labels, parameters): # model_inference mandatory kwarg (not used for SAM)
        """
        Segment the image using the SAM model.
        point is the seed. image must be implemented as a numpy array
        Parameters keys expected
        ------------------------
        threshold : float (0–1)
            Similarity threshold for SAM (0 = strict, 1 = permissive).

        pt_labels : numpy array
            Labels for the points.
        
        model : dict
            Dictionary containing the SAM model information:
                - 'type': type of the SAM model (e.g., 'vit_b', 'vit_l', 'vit_h')
                - 'path': path to the SAM model checkpoint file
        """
        # default values if parameters does not contain those
        thres = parameters.get("threshold", 0.5)
        model = parameters.get("model", None)
        if model is None:
            raise ValueError("SAM model must be provided in parameters with key 'model'.")

        labels = np.where(labels == 2, 0, labels) # convert label 2 to 0 for SAM (background)

        SAM_check(image, points, labels)

                
        sam_points = points[:,[1,0]] # convert (y,x) to (x,y) for SAM

        model_changed = (
            self.model_path != model["path"]
            or self.model_type != model["type"]
        )

        image_changed = self.image is not image

        points_changed = self.points is None or not np.array_equal(self.points, points)

        labels_changed = self.labels is None or not np.array_equal(self.labels, labels)

        need_set_image = image_changed or model_changed

        need_predict = need_set_image or points_changed or labels_changed

        if model_changed:
            self.model_path = model["path"]
            self.model_type = model["type"]
            self.sam = sam_model_registry[self.model_type](checkpoint=self.model_path)
            self.sam.to(self.sam_device).eval()
            self.predictor = SamPredictor(self.sam)


        if need_set_image:
            self.image = image
            self.preprocess(image, self.predictor)

        if need_predict:
            masks, _, _ = self.predictor.predict(
                sam_points,
                labels,
                multimask_output=False,
                return_logits=True
            )

            self.probabilities = expit(masks[0])
            self.points = points.copy()
            self.labels = labels.copy()

        mask = self.probabilities >= thres
        return mask

class RandomWalkSegmentation(Segmentation_2D):
    def __init__(self):
        super().__init__()
        self.points = None
        self.labels = None
        self.beta = None
        self.mode = None
        self.probabilities = None



    def segment(self, image, points, labels, parameters):
        """
        random walk algorithm: 2d images segmentation.
        point is the seed. image must be implemented as a numpy array
        of the same size of the image. 
        

        Parameters keys expected
        ------------------------
        threshold : float (0–1)
            Similarity threshold for random walk (0 = strict, 1 = permissive).

        beta : float
            Controls the sensitivity of the random walker to intensity differences (higher = more sensitive).

        mode : str
            The mode of the Random Walk algorithm:
                - 'bf' (brute force)
                - 'cg' (conjugate gradient)
                - 'cg_j' (conjugate gradient with Jacobi preconditioner)
                - 'cg_mg' (conjugate gradient with multigrid preconditioner)
        """

        
        # default value if parameters does not contain those
        thre = parameters.get("threshold", 0.5)
        b = parameters.get("beta", 0.1)
        m = parameters.get("mode", "bf")

        labels = np.where(labels == 0, 2, labels) # convert label 0 to 2 for Random Walker (background)

        Randomwalk_check_2D(image, points, labels)


        # points_changed
        points_changed = self.points is None or not np.array_equal(self.points, points)

        # labels_changed
        labels_changed = self.labels is None or not np.array_equal(self.labels, labels)

        # image_changed
        image_changed = self.image is not image

        # parameters_changed
        parameters_changed = self.beta != b or self.mode != m

        cache_invalid = (
            image_changed
            or points_changed
            or labels_changed
            or parameters_changed
        )

        if cache_invalid:
            self.image = image
            self.beta = b
            self.mode = m
            
            self.points = points.copy()
            self.labels = labels.copy()

            markers = np.zeros_like(image, dtype=np.uint8)
            for label, (y, x) in zip(labels, points):
                markers[y, x] = label
            
            self.probabilities = random_walker(image, markers, beta=b, mode=m, return_full_prob=True)


        foreground_prob = self.probabilities[0]  # Assuming label 1 is the foreground
        mask = foreground_prob >= thre

        return mask




class RandomWalkSegmentation3D(Segmentation_3D):

    def __init__(self):
        super().__init__()
        self.points = None
        self.labels = None
        self.beta = None
        self.mode = None
        self.probabilities = None




    def segment(self, image, points, labels, parameters):
        """
        random walk algorithm: 3d images segmentation.
        point is the seed. image must be implemented as a numpy array
        of the same size of the volume. 

        Parameters keys expected
        ------------------------
        threshold : float (0–1)
            Similarity threshold for random walk (0 = strict, 1 = permissive).

        beta : float
            Controls the sensitivity of the random walker to intensity differences (higher = more sensitive).
        
        mode : str
            The mode of the Random Walk algorithm:
                - 'bf' (brute force)
                - 'cg' (conjugate gradient)
                - 'cg_j' (conjugate gradient with Jacobi preconditioner)
                - 'cg_mg' (conjugate gradient with multigrid preconditioner)

        spacing : tuple of floats
            The voxel spacing along each axis (y, x, z) for 3D images
        """

        
        
        # default value if parameters does not contain those
        thre = parameters.get("threshold", 0.5)
        b = parameters.get("beta", 0.1)
        m = parameters.get("mode", "bf")
        spacing = parameters.get("spacing", (1.0, 1.0, 1.0))

        labels = np.where(labels == 0, 2, labels) # convert label 0 to 2 for Random Walker (background)

        if not isinstance(spacing, (tuple, list)) or len(spacing) != 3:
            raise ValueError("The 'spacing' parameter must be a tuple or list of three floats for 3D images.")
        
        Randomwalk_check_3D(image, points, labels)


        # points_changed
        points_changed = self.points is None or not np.array_equal(self.points, points)

        # labels_changed
        labels_changed = self.labels is None or not np.array_equal(self.labels, labels)

        # image_changed
        image_changed = self.image is not image

        # spacing_changed
        spacing_changed = self.spacing != spacing

        # parameters_changed
        parameters_changed = self.beta != b or self.mode != m

        cache_invalid = (
            image_changed
            or points_changed
            or labels_changed
            or spacing_changed
            or parameters_changed
        )

        if cache_invalid:
            self.image = image
            self.beta = b
            self.mode = m
            self.points = points.copy()
            self.labels = labels.copy()
            self.spacing = spacing

            markers = np.zeros_like(image, dtype=np.uint8)
            for label, (y, x, z) in zip(labels, points):
                markers[y, x, z] = label

            self.probabilities = random_walker(image, markers, spacing=spacing, beta=b, mode=m, return_full_prob=True)
        
        

        foreground_prob = self.probabilities[0]  # Assuming label 1 is the foreground
        mask = foreground_prob >= thre

        return mask