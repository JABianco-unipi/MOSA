
import numpy as np




    
def Regiongrowing_check(image, points, labels):
    """
    - image: 2D numpy array representing the image to be segmented
    - points: only one point (y, x) as a tuple representing the seed point for region growing
    - points: 2D numpy array
    """
    if not isinstance(image, np.ndarray):
        raise ValueError("The 'image' parameter must be a numpy array.")

    if not isinstance(points, np.ndarray):
        raise ValueError("The 'points' parameter must be a numpy array.")

    if not isinstance(labels, np.ndarray):
        raise ValueError("The 'labels' parameter must be a numpy array.")

    if image.ndim != 2:
        raise ValueError("The 'image' parameter must be a 2D array.")

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("The 'points' parameter must have shape (N, 2).")

    if labels.ndim != 1 or labels.shape[0] != points.shape[0]:
        raise ValueError("The 'labels' parameter must be a 1D array with the same length as 'points'.")
    
    if not np.any(labels == 1):
        raise ValueError("At least one foreground point (label 1) must be provided for region growing.")

    


def SAM_check(image, points, labels):
    """
    - image: 2D numpy array representing the image to be segmented
    - points: 2D numpy array representing the seed points for SAM
    - labels: 1D numpy array representing the labels for each seed point
    """

    if not isinstance(image, np.ndarray):
        raise ValueError("The 'image' parameter must be a numpy array.")
    if not isinstance(points, np.ndarray):
        raise ValueError("The 'points' parameter must be a numpy array.")
    if not isinstance(labels, np.ndarray):
        raise ValueError("The 'labels' parameter must be a numpy array.")
    if image.ndim != 2:
        raise ValueError("The 'image' parameter must be a 2D array.")

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("The 'points' parameter must have shape (N, 2).")
    if labels.ndim != 1 or labels.shape[0] != points.shape[0]:
        raise ValueError("The 'labels' parameter must be a 1D array with the same length as 'points'.")
    if points.shape[0] == 0 or labels.shape[0] == 0:
        raise ValueError("At least one point and label must be provided.")
    if not np.all(np.isin(labels, [1, 0])):
        raise ValueError("Labels must be only 1 foreground or 0 background.")


    


def Randomwalk_check_2D (image, points, labels):
    """
    - image: 2D numpy array representing the image to be segmented
    - points: 2D numpy array representing the seed points for random walk
    - labels: 1D numpy array representing the labels for each seed point
    """

    if not isinstance(image, np.ndarray):
        raise ValueError("The 'image' parameter must be a numpy array.")
    if not isinstance(points, np.ndarray):
        raise ValueError("The 'points' parameter must be a numpy array.")
    if not isinstance(labels, np.ndarray):
        raise ValueError("The 'labels' parameter must be a numpy array.")
    if image.ndim != 2:
        raise ValueError("The 'image' parameter must be a 2D array.")

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("The 'points' parameter must have shape (N, 2).")
    if labels.ndim != 1 or labels.shape[0] != points.shape[0]:
        raise ValueError("The 'labels' parameter must be a 1D array with the same length as 'points'.")
    if points.shape[0] == 0 or labels.shape[0] == 0:
        raise ValueError("At least one point and label must be provided.")
    if not np.all(np.isin(labels, [1, 2])):
        raise ValueError("Labels must be only 1 foreground or 2 background.")

    if not np.all(np.isin([1, 2], labels)):
        raise ValueError("Random Walk requires at least one foreground and one background seed.")
    

def Randomwalk_check_3D (image, points, labels):
    """
    - image: 3D numpy array representing the image to be segmented
    - points: 3D numpy array representing the seed points for random walk
    - labels: 1D numpy array representing the labels for each seed point
    """

    if not isinstance(image, np.ndarray):
        raise ValueError("The 'image' parameter must be a numpy array.")
    if not isinstance(points, np.ndarray):
        raise ValueError("The 'points' parameter must be a numpy array.")
    if not isinstance(labels, np.ndarray):
        raise ValueError("The 'labels' parameter must be a numpy array.")
    if image.ndim != 3:
        raise ValueError("The 'image' parameter must be a 3D array.")
    
    if not np.all(np.isin(labels, [1, 2])):
        raise ValueError("Labels must be only 1 foreground or 2 background.")

    if not np.all(np.isin([1, 2], labels)):
        raise ValueError("Random Walk requires at least one foreground and one background seed.")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("The 'points' parameter must have shape (N, 3).")
    if labels.ndim != 1 or labels.shape[0] != points.shape[0]:
        raise ValueError("The 'labels' parameter must be a 1D array with the same length as 'points'.")
    if points.shape[0] == 0 or labels.shape[0] == 0:
        raise ValueError("At least one point and label must be provided.")
    