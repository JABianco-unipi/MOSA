"""
this module contains the managment for save the experiments procedure and save the current progress JSON.
it is used to manage the warm start of the experiments,
in case of interruption of the process, the experiments can be resumed from the last saved state.

"""
from experiments.define_sets import define_patient_sets
import pandas as pd
import json


from itertools import product
import config.experiments_config as experiments_config
from config.file_config import experiments_log_file_path


class ExperimentsLogManager:

    def __init__(self):
        self.log_file_path = experiments_log_file_path()
        self.state = None
        self.snapshot_config = self.get_snapshot()


    def get_snapshot(self):

        return {
            "N_SETS_TO_EXPERIMENT": experiments_config.N_SETS_TO_EXPERIMENT,
            "USE_COMBO_POINTS": experiments_config.USE_COMBO_POINTS,
            "N_FG_POINTS": experiments_config.N_FG_POINTS,
            "N_BG_POINTS": experiments_config.N_BG_POINTS,
            "SET_SPLIT_RANDOM": experiments_config.SET_SPLIT_RANDOM,
            "SET_POINTS_RANDOM": experiments_config.SET_POINTS_RANDOM,
            "region_growing_parameters": experiments_config.region_growing_parameters,
            "sam_parameters": experiments_config.sam_parameters,
            "random_walker_parameters": experiments_config.random_walker_parameters,
        }

    def equal_snapshots(self, snapshot1, snapshot2):
        """
        Compare two snapshots for equality. It's used a JSON method to compare efficently the two snapshots,
        with a normalized form.
        """
        snapshot1_json = json.dumps(snapshot1, sort_keys=True, default=str)
        snapshot2_json = json.dumps(snapshot2, sort_keys=True, default=str)

        return snapshot1_json == snapshot2_json


    def load_or_create_log(self):
        """
        Load the log file if it exists, otherwise create a new log file.
        """

        if not self.log_file_path.exists():
            print("Log file does not exist. Creating a new log file.")
            self.state = self.create_new_log(self.snapshot_config)
            self.save_log()
            return self.state

        # after the exists control, load the json file
        with open(self.log_file_path, "r", encoding="utf-8") as f:
            old_state = json.load(f)

        old_snapshot = old_state["config_snapshot"]

        if not self.equal_snapshots(self.snapshot_config, old_snapshot):
            print("experiments_config changed. Restarting the experiments simulation")
            self.state = self.create_new_log(self.snapshot_config)
            self.save_log()
            return self.state
        
        print("experiments log found. resuming from previus experiment")
        self.state = old_state

        return self.state

    def create_new_log(self, snapshot):
        """
        Create a new state for the experiments log.
        """

        sets = define_patient_sets(snapshot["SET_SPLIT_RANDOM"])

        return {
            "config_snapshot": snapshot,
            "sets": self.serialize_sets(sets),
            "pending_seed_configs": self.create_seed_configs(snapshot),
            "completed_runs": [],
        }

    def create_seed_configs(self, snapshot):
        n_fg_points = snapshot["N_FG_POINTS"]
        n_bg_points = snapshot["N_BG_POINTS"]
        if snapshot["USE_COMBO_POINTS"]:
            return [
                {"n_fg_points": fg, "n_bg_points": bg}
                for fg, bg in product(snapshot["N_FG_POINTS"], snapshot["N_BG_POINTS"])
            ]

        # if not using combinations, return the common values between the two lists
        common_points = [fg for fg in n_fg_points if fg in n_bg_points]
        return [
            {"n_fg_points": n, "n_bg_points": n}
            for n in common_points
        ]

    def delete_enhanced_runs(self):
        """
        Remove all completed runs performed with enhancement enabled.
        """
        if self.state is None:
            raise RuntimeError(
                "Log not loaded. Call load_or_create_log() first."
            )

        self.state["completed_runs"] = [
            run_key
            for run_key in self.state["completed_runs"]
            if "|enhanced=True" not in run_key
        ]

        self.save_log()


    def run_key(self, set_name, n_fg_points, n_bg_points, algorithm, enhanced):
        return f"{set_name}|fg={n_fg_points}|bg={n_bg_points}|algorithm={algorithm}|enhanced={enhanced}"

    def is_run_completed(self, set_name, n_fg_points, n_bg_points, algorithm, enhanced):
        if self.state is None:
            raise RuntimeError("Log not loaded. Call load_or_create_log() first.")
        key = self.run_key(set_name, n_fg_points, n_bg_points, algorithm, enhanced)
        return key in self.state["completed_runs"]

    def mark_run_completed(self, set_name, n_fg_points, n_bg_points, algorithm, enhanced):
        if self.state is None:
            raise RuntimeError("Log not loaded. Call load_or_create_log() first.")
        key = self.run_key(set_name, n_fg_points, n_bg_points, algorithm, enhanced)

        if key not in self.state["completed_runs"]:
            self.state["completed_runs"].append(key)

        self.save_log()


    def serialize_sets(self, sets):
        serialized = {}

        for set_name, patients in sets.items():
            serialized[set_name] = {
                # reset index to ensure all columns are included in the serialization
                "val": patients["val"].reset_index().to_dict(orient="records"),
                "test": patients["test"].reset_index().to_dict(orient="records"),
            }

        return serialized


    def get_sets_as_dataframes(self):

        if self.state is None:
            raise RuntimeError("Log not loaded. Call load_or_create_log() first.")
        sets = {}

        for set_name, patients in self.state["sets"].items():
            sets[set_name] = {
                "val": pd.DataFrame(patients["val"]).set_index("profile_name"),
                "test": pd.DataFrame(patients["test"]).set_index("profile_name"),
            }

        return sets

    def save_log(self):
        """
        Save the current state to the log file.
        """
        if self.state is None:
            raise RuntimeError("Log not loaded. Call load_or_create_log() first.")
        
        self.log_file_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.log_file_path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=4, default=str)
    

        
