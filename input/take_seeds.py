"""
this module contains the class to take automatic and non-automatic seeds for the segmentation algorithms
it is used to simulate the interaction of the user with the image and the ground truth mask to get the seeds for the segmentation algorithm.
the function will return a list of the selected points' coordinates with labels.

"""

import warnings

import numpy as np
import matplotlib.pyplot as plt




def get_display_seeds(image):
    # function to display the image and get the seeds from the user
    """
    Display the image to take the input seeds from the user.
    The user can click on the image to select points, 
    and the function will return a list of the selected points' coordinates with labels.

    labels:
    - 1: foreground
    - 2: background

    """

    if not isinstance(image, np.ndarray):
        raise ValueError("The 'image' parameter must be a numpy array.")
    
    if image.ndim != 2:
        raise ValueError("The 'image' parameter must be a 2D array (grayscale image).")
    
    seeds = []
    labels = []
    fig, ax = plt.subplots()
    fig.set_size_inches(10, 10)
    ax.imshow(image, cmap='gray')
    ax.set_title("Select seed points", fontsize=14, pad=10)

    ax.set_xlabel("Left click: foreground | Shift + click: background | Enter: confirm | Backspace/Delete: undo | Escape: clear", fontsize=10)

    manager = plt.get_current_fig_manager()
    manager.window.state("zoomed")

    
    circles = []
    
    def on_click(event):

        if event.inaxes != ax:
            return

        x = int(event.xdata)
        y = int(event.ydata)
        if event.key == "shift":
            label = 2  # background
            color = "blue"
        else:
            label = 1  # foreground
            color = "red"

        seeds.append((y, x))  # Store as (row, col) for consistency with numpy array indexing
        labels.append(label)
        circle = plt.Circle((x, y), radius=3, color=color, fill=False, linewidth=2)
        ax.add_patch(circle)
        circles.append(circle)
        fig.canvas.draw()
    
    def on_key(event):
        if event.key == 'enter':
            plt.close(fig)

        elif event.key in ("backspace", "delete"):
            if seeds:
                seeds.pop()
                labels.pop()
                if circles:
                    circle = circles.pop()
                    circle.remove()
                    fig.canvas.draw()
        elif event.key == 'escape':
            seeds.clear()
            labels.clear()
            plt.close(fig)
    
    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key)

    plt.show()
    
    np_seeds = np.array(seeds)
    np_labels = np.array(labels)

    return np_seeds, np_labels



    
def get_agent_seeds(mask: np.ndarray, fg_points = 1, bg_points = 1, random_seed = 1, list_length = 1)-> list[tuple[np.ndarray, np.ndarray]]:

    if not isinstance(mask, np.ndarray):
        raise ValueError("The 'mask' parameter must be a numpy array.")

    if mask.ndim != 2:
        raise ValueError("The 'mask' parameter must be a 2D array (binary mask).")

    # take the coordinates of the foreground and background pixels in the mask
    avaiable_fg_points = np.argwhere(mask > 0)
    avaiable_bg_points = np.argwhere(mask == 0)

    # randomly select fg_points from the available foreground points
    if fg_points > len(avaiable_fg_points):
        warnings.warn(f"Requested {fg_points} foreground points, but only {len(avaiable_fg_points)} available.")

    if bg_points > len(avaiable_bg_points):
        warnings.warn(f"Requested {bg_points} background points, but only {len(avaiable_bg_points)} available.")

    seed_config = []

    for i in range(list_length):

        np.random.seed(random_seed + i)
        # random seed debugging
        # print(f"Random seed for configuration {i}: {random_seed + i}")

        # random selection of the foreground and background points 
        selected_fg_indices = np.random.choice(len(avaiable_fg_points), size=min(fg_points, len(avaiable_fg_points)), replace=False)
        selected_bg_indices = np.random.choice(len(avaiable_bg_points), size=min(bg_points, len(avaiable_bg_points)), replace=False)

        selected_fg_points = avaiable_fg_points[selected_fg_indices]
        selected_bg_points = avaiable_bg_points[selected_bg_indices]

        # random seed debugging
        # print(f"for configuration {i}: selected foreground points: {selected_fg_points}, selected background points: {selected_bg_points}")
        
        points = [point for point in selected_fg_points] + [point for point in selected_bg_points]
        labels = [1 for _ in selected_fg_points] + [2 for _ in selected_bg_points]

        np_points = np.array(points)
        np_labels = np.array(labels)

        seed_config.append((np_points, np_labels))



    return seed_config