

from input.input_manager import (
    RegionGrowingInputType,
    SAMInputType,
    RandomWalk_2D_3D_InputType,
)

from segmentation.seg_methods import (
    RegionGrowingSegmentation,
    SAMSegmentation,
    RandomWalkSegmentation,
    RandomWalkSegmentation3D,
)


ALGORITHMS = {
    "region_growing": (RegionGrowingInputType, RegionGrowingSegmentation),
    "sam": (SAMInputType, SAMSegmentation),
    "random_walk_2D": (RandomWalk_2D_3D_InputType, RandomWalkSegmentation),
    "random_walk_3D": (RandomWalk_2D_3D_InputType, RandomWalkSegmentation3D),
}


def no_bg_points_algorithm(algorithm):
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Invalid algorithm: {algorithm}")

    return ALGORITHMS[algorithm][1] == RegionGrowingSegmentation

def selected_algorithms(algorithm):
    if algorithm == "all":
        return ALGORITHMS.keys()

    if algorithm not in ALGORITHMS:
        raise ValueError(f"Invalid algorithm: {algorithm}")

    return [algorithm]