# MOSA

**Modular Operator-guided Segmentation and Assessment**

MOSA is an extensible research framework for segmenting lesions in CT scans. It supports interactive seed placement on CT slices and reproducible experiments that compare predicted masks with reference masks using the Dice similarity coefficient. The framework uses the same visualization and evaluation workflows for its integrated methods and [newly registered algorithms](#extending-mosa).

![Animated comparison of Random Walker, Region Growing, and SAM ViT-L on the same CT slice](docs/media/segmentation-methods.gif)

The demo shows reference masks, seed placement, and segmentation outputs on the same CT slice. Region Growing uses foreground seeds. Random Walker and SAM also accept background seeds.

## Integrated segmentation methods

| Integrated method | Input | `ALGORITHM` |
| --- | --- | --- |
| Region Growing | CT slice | `region_growing` |
| Random Walker 2D | CT slice | `random_walk_2D` |
| Random Walker 3D | CT volume | `random_walk_3D` |
| Segment Anything Model (SAM) | CT slice | `sam` |

To add another method, see [Extending MOSA](#extending-mosa).

## Set up the project

Clone MOSA and run the commands below from the repository root. If you already have the project open in VS Code, use the integrated terminal in that folder and start with the virtual environment.

```bash
git clone https://github.com/JABianco-unipi/MOSA.git
cd MOSA

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy==2.3.1 scipy==1.17.0 pillow==12.0.0 pynrrd==1.1.3 \
  pandas scikit-image scikit-learn pyamg matplotlib SimpleITK tqdm
```

Python 3.12 and the shared dependency versions follow SLImTAG. The remaining packages support MOSA's CT loading, segmentation, and experiment workflows. Interactive visualization needs a desktop session and a Python installation with Tk support. [SLImTAG requirements](https://github.com/GDelCorso/SLImTAG#requirements) · [Core dependencies](https://github.com/GDelCorso/SLImTAG/blob/main/requirements-core.txt) · [Biomedical dependencies](https://github.com/GDelCorso/SLImTAG/blob/main/requirements-biomedical.txt)

### PyTorch and SAM

Install the PyTorch build for your platform. The CLI imports PyTorch and SAM at startup for all methods. [SLImTAG SAM dependencies](https://github.com/GDelCorso/SLImTAG/blob/main/requirements-sam.txt) · [PyTorch 2.5.1 installation commands](https://pytorch.org/get-started/previous-versions/#v251)

**macOS on Apple silicon**

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1
```

**Linux or Windows with a compatible NVIDIA GPU (CUDA 12.1)**

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

**Linux or Windows, CPU build**

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

Then install Segment Anything in the same environment. MOSA uses CUDA for SAM when PyTorch detects a compatible GPU and uses the CPU otherwise.

```bash
python -m pip install segment-anything==1.0
```

### SAM checkpoints

Download the checkpoint for the SAM model you want to run and place it in `models/` with its original filename. The default experiment configuration uses ViT-B. Other models can be selected interactively or configured in `sam_parameters["model_names"]`. [Official SAM checkpoints](https://github.com/facebookresearch/segment-anything#model-checkpoints) · [Experiment settings](config/experiments_config.py)

| Model | Checkpoint file |
| --- | --- |
| ViT-B | `sam_vit_b_01ec64.pth` |
| ViT-L | `sam_vit_l_0b3195.pth` |
| ViT-H | `sam_vit_h_4b8939.pth` |

## Load the CT data

Put each CT volume and its reference lesion mask directly in `MES_images/`. Use the same case name for both files and add `_seg` to the mask filename. Move the empty `put_nrrd_here` placeholder and any other non-NRRD files out of `MES_images/` before running the loader.

```text
MES_images/
├── case_001.nrrd
├── case_001_seg.nrrd
├── case_002.nrrd
└── case_002_seg.nrrd
```

```bash
python -m loading.loader_main
```

The loader aligns each mask to its CT volume and rebuilds `MES_PROFILES/` and `MES_raw_data_profiles/`. The first directory contains display slices, masks, and `summary.csv`. The second contains the raw CT values. Supply your own dataset and model weights locally.

## Run MOSA from the terminal

```text
python seg_main.py --mode {visualize,experiment}
                   --algorithm {ALGORITHM,all}
                   [-en [-r]]
```

Choose one mode and use a name from [Integrated segmentation methods](#integrated-segmentation-methods) or `all` to run every registered method. `all` is available in both modes. Square brackets indicate optional arguments. The examples below are ready to copy into Bash or Zsh.

| Accepted options | Effect |
| --- | --- |
| `-en` or `--enhance` | Apply HU-based enhancement |
| `-r` or `--reset-enhance` | Recalculate the HU parameters. Requires enhancement to be enabled. |

### Interactive segmentation

```bash
MPLBACKEND=TkAgg python seg_main.py \
  --mode visualize --algorithm random_walk_2D
```

1. In the file picker, open a PNG from `MES_PROFILES/<case>/Original/Slices/`.
2. Click to place a foreground seed or Shift-click for a background seed. Press Enter to confirm or Backspace/Delete to undo the last seed.
3. Enter the algorithm parameters in the terminal. The result window shows the reference overlay and the predicted masks.

### Automated experiments

```bash
# Use the original CT intensities
python seg_main.py --mode experiment --algorithm random_walk_2D

# Apply HU-based enhancement
python seg_main.py --mode experiment \
  --algorithm random_walk_2D -en
```

In experiment mode, MOSA generates seeds from the reference masks, evaluates the parameter grid on the validation patients, and tests the highest-scoring configuration on a separate patient subset. Configure the number of splits, foreground/background seed counts, random seeds, and parameter grids in the [experiment settings](config/experiments_config.py). Keep `USE_COMBO_POINTS = False` when running Region Growing or `all` in experiment mode.

Run all registered methods on the same splits and seed configurations, then compare their Dice scores in the [analysis notebook](#analyze-the-results).

```bash
python seg_main.py --mode experiment --algorithm all
```

Raw and enhanced runs can coexist. Each saves CSV summaries under `MES_experiments/<set>/<validation-or-test>/results/seeds_fg<N>_bg<M>/`, in the `raw/` or `enhanced/` subdirectory. `experiments_log.json` records completed runs so you can resume an interrupted experiment.

## HU-based enhancement

![Animated demonstration of sampling CT values from the inner lesion border with a 3×3 window](docs/media/lesion-border-hu-sampling.gif)

MOSA samples Hounsfield units (HU) from mask pixels with at least one background pixel in their 3×3 neighborhood. It uses those samples to estimate the center and scale of an intensity transform applied before segmentation. In experiment mode, those parameters are estimated from the validation patients and reused for the corresponding test patients.

Use `-en` in either mode to apply the transform. MOSA reuses matching HU parameters from `regolator/regolator.csv` when they are available and estimates them from the reference masks on the first run.

### Recalculate enhancement parameters

Use `-en -r` to estimate the HU parameters again, for example after updating the reference masks used for sampling. The new parameters replace the cached values for the profiles or splits processed by the command.

```bash
python seg_main.py --mode experiment \
  --algorithm random_walk_2D -en -r
```

In experiment mode, the reset clears the completion records for enhanced runs. The selected algorithm runs again for the configured splits and seed counts, overwriting their summaries in `enhanced/`.

## Analyze the results

```bash
python -m pip install jupyterlab seaborn
python -m jupyterlab
```

Open [analysis.ipynb](analysis.ipynb) and select **Run All**. The notebook reads the CSVs in `MES_experiments/`, shows summaries for each condition, and compares raw and enhanced runs when both have results for the selected split, method, and seed counts. Set `comparison_points` in **Raw and enhanced comparisons** to choose the foreground/background pair. It defaults to `(1, 1)`.

## Extending MOSA

The `ALGORITHMS` registry pairs each CLI name with an `InputType` and a segmentation class. `SegmentationMethod` defines the common `segment()` interface. Its abstract subclasses `Segmentation_2D` and `Segmentation_3D` identify whether the method operates on a slice or a volume. Both modes use the same registry, and experiment mode chooses the evaluator from the segmentation class.

```mermaid
flowchart TB
    cli["CLI · --algorithm"] --> registry["ALGORITHMS registry"]
    registry --> method["InputType + Segmentation_2D or Segmentation_3D"]
    method --> interactive["Visualize · interactive parameters and mask overlays"]
    method --> experiment["Experiment · validation grid search and test Dice"]
```

1. **Implement the segmentation class.** Subclass `Segmentation_2D` or `Segmentation_3D` and implement `segment(image, points, labels, parameters)`. Return a binary NumPy mask with the same shape and axis order as `image`. The coordinates are `(y, x)` for slices and `(y, x, z)` for volumes, with labels `1` for foreground and `2` for background. For 3D methods, both modes supply voxel spacing through `parameters["spacing"]`. [Segmentation interface](segmentation/seg_methods.py)
2. **Provide the parameters.** Implement `get_display_parameters()` for one interactive parameter set and `get_agent_parameters()` for the grid explored in experiments. The grid maps parameter names to lists of candidate values. You can reuse an existing `InputType` when its parameters match, as Random Walker 2D and 3D do. If you add a new grid to the experiment configuration, include it in `ExperimentsLogManager.get_snapshot()` so changes to the grid invalidate the saved experiment state. [Input classes](input/input_manager.py) · [Experiment settings](config/experiments_config.py) · [Experiment logging](experiments/experiments_log_manager.py)
3. **Register and run the method.** Import both classes in `config/algorithm_config.py` and add a unique name to `ALGORITHMS`, for example `"my_method": (MyMethodInput, MyMethodSegmentation)`. For a foreground-only method, handle the seed labels in `segment()` and update `no_bg_points_algorithm()` so both modes recognize the constraint. The registered name becomes available to both modes through `--algorithm`. [Algorithm registry](config/algorithm_config.py)

```bash
python seg_main.py --mode experiment --algorithm my_method
```

## License

[MIT](LICENSE)
