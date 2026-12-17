""" 
    this module contains the main function to execute the program for:
    - visualizing the segmentattion results
    - simulating the segmentation algorithms to take the best hyperparameters for each algorithm
"""
import argparse
from modes.experiment_mode import experiment_mode
from modes.visualize_mode import visualize_mode
from config.algorithm_config import ALGORITHMS



    

def main(args):
    try:
        if args.mode == "visualize":
            # Call the visualize function
            visualize_mode(
                args.algorithm,
                enhance=args.enhance,
                enhance_reset=args.enhance_reset,
            )
            

        elif args.mode == "experiment":
            # Call the experiment function
            experiment_mode(
                args.algorithm,
                enhance=args.enhance,
                enhance_reset=args.enhance_reset
            )

            print("Best hyperparameters for each algorithm: saved in the experiments folder.")

        return
    
    except Exception as e:
        print(f"An error occurred: {e}")
        return

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description = "select the mode and the algorithm to run",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--mode", type=str, choices=["visualize", "experiment"], required=True, 
                        help="\n Mode of the program:\n" \
                        "\n 'visualize' to visualize segmentation results" \
                        "\n 'experiment' to simulate segmentation algorithms."
    )
    
    algorithm_names = "\n ".join(ALGORITHMS.keys())

    parser.add_argument("--algorithm", type=str, choices=[*ALGORITHMS.keys(), "all"], required=True, 
                        help="\n Segmentation algorithm to use:\n" \
                        f"\n{algorithm_names}\n'all' to run all algorithms."
    )
    parser.add_argument(
        "-en",
        "--enhance",
        dest="enhance",
        action="store_true",
        help="Apply enhanced CT preprocessing before segmentation.",
    )

    parser.add_argument(
        "-r",
        "--reset-enhance",
        dest="enhance_reset",
        action="store_true",
        help="Recalculate and overwrite the enhancement parameters.",
    )
    
    args = parser.parse_args()

    if args.enhance_reset and not args.enhance:
        parser.error("-r requires -en")
    main(args)
