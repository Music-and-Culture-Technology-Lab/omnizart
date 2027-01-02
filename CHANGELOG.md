# Changelog

## Unreleased

### Features
- `omnizart download-checkpoints` can now be run again to continue after a failure. Finished files are verified with SHA-256 and skipped, and failed downloads are tried 3 times ([#39](https://github.com/Music-and-Culture-Technology-Lab/omnizart/issues/39), requested by @songww).
- It now asks before replacing a local checkpoint that differs from the official one. Use `--overwrite` to replace without asking.

### Removed
- Ext-Su and CMedia can no longer be downloaded, since their sources are gone. `omnizart download-dataset` shows an error message for them. Existing copies still work.

### Security
- Fixed code execution through a crafted `configurations.yaml` in a custom model folder ([#118](https://github.com/Music-and-Culture-Technology-Lab/omnizart/issues/118), reported by @r3vpwnx). YAML files are now loaded and written as plain data only. Only use model folders you trust: the TensorFlow model itself can still run code when loaded.
- The vocal separation model archive is now extracted with the `data` filter, which refuses files that would be written outside the target folder.

### Bugs
- Fixed interrupted downloads being reported as finished and leaving broken files behind.
- Fixed checkpoints and the default soundfont being downloaded twice each time.
- Updated the McGill BillBoard dataset to the folder layout of the official 2.0 release ([#91](https://github.com/Music-and-Culture-Technology-Lab/omnizart/issues/91), reported by @juldou). Song 0974 is now skipped, since its official label has wrong timestamps.
- Fixed chord feature extraction crashing on songs with audio frames that have no label.
- Fixed downloading large files from Google Drive, which changed its confirmation page.
- Fixed `omnizart download-dataset` failing to remove the zip file when `--output` is not the current folder.
- Replaced the dead download links of MusicNet (now on Zenodo), BPS-FH (the author's GitHub repository) and MIR-1K (an unofficial copy on Hugging Face).
- `omnizart download-dataset` now also extracts tar files, which MusicNet uses. If a dataset can't be downloaded automatically, e.g. the source requires signing in, it shows the link to the download page and quits.
- Fixed chord transcription on Apple Silicon by adding an arm64 slice to the bundled NNLS Chroma Vamp plugin. The x86_64 and i386 slices are unchanged, so Intel machines are unaffected.

### Build & Dependencies
- Added `scripts/build_vamp_plugin.sh` to rebuild the bundled Vamp plugin from its pinned upstream source, on macOS and Linux.
- Raised the minimum PyYAML version to 6.0.1.
- Updated the Replicate setup to the current Cog version. It now returns the MIDI file, and csv for chord and vocal-contour. The rendered audio is optional ([#103](https://github.com/Music-and-Culture-Technology-Lab/omnizart/pull/103), by @e7mac).
- Removed Poetry. The package metadata now follows the standard `pyproject.toml` format, and development tools are installed with `pip install -e ".[dev,docs]"`.
- Fixed the setuptools license deprecation warnings.
- Fixed `make install` installing into the current environment instead of creating `.venv`.
- Replaced flake8, Black and yapf with Ruff, configured in `pyproject.toml`.

---

## 0.6.3 - 2026-05-31

**Source separation and CLI speed optimization release.** Includes native in-code `sherpa-onnx` source separation backend integration and CLI startup optimization.

### Features
- Replaced the heavy PyTorch-based external CLI dependencies on Spleeter/Demucs with a lightweight, in-code `sherpa-onnx` backend.
- Added automated downloading and extraction of Spleeter ONNX models from `sherpa-onnx` releases.

### Optimization
- Optimized CLI loading speed by lazy loading sub-commands and lazy monkeypatching `madmom` to prevent slow library imports at CLI startup.

---

## 0.6.0 - 2026-05-30

**Major compatibility upgrade supporting Python versions up to 3.14.** Includes various environment compatibility improvements, dependency modernization, CLI-based vocal separation upgrades, and transition to a modern PEP 517 setuptools build backend.

### Features
- Added CLI-based vocal separation with fallback sequence: uses `demucs` CLI if available (recommended for Python 3.10+ where Spleeter is incompatible), falls back to `spleeter` CLI, and outputs clear guidance if neither is installed.

### Compatibility
- Added compatibility patches for Python 3.10+ collections legacy aliases, NumPy 2.0+ removed float/int/bool aliases, and madmom inhomogeneous arrays.
- Added support for modern Keras 2.6+ model loading by removing deprecated YAML serialization helpers.
- Replaced `tqdm` inside the core training loop with a clean custom `SimpleProgressBar` to prevent pipeline log pollution.
- Broadened audio loading exception catching for robust fallback behavior.

### Build & Dependencies
- Modernized dependencies to support up to Python 3.14.
- Transitioned build-system backend in `pyproject.toml` to PEP 517 standard `setuptools` and `wheel`.
- Added PEP 517 build-time dependency pre-installation checks in `setup.py` (Cython, NumPy, madmom, vamp) and `pyaudio` dynamic installation compilation guides (checking for system portaudio).
- Removed redundant `tqdm` from `environment.yml` and deleted obsolete locked `requirements.txt`.
- Modernized GitHub Actions workflow pipelines (`general-check`, `docs`, `Publish`) to support matrix tests up to Python 3.14, upgrading checkout/setup-python/caching actions and dynamically installing `portaudio19-dev`.

---

## 0.5.0 - 2021-12-09

Official Open JOSS reviewed version.

## Bugs
- Fix bug of name conflict while loading chord model.


## 0.4.2 - 2021-11-16

Accumulated release. Various improvements and bug fix. See details below.

## Feature
- Migrate checkpoints from private Google Drive to Github release. 
See [here](https://github.com/Music-and-Culture-Technology-Lab/omnizart/releases/tag/checkpoints-20211001)
- Replace opencv 

## Dependency
- Upgrade Tensorflow version to 2.5.0 for Nvidia 30 series GPU compatibility.
- Upgrade Spleeter version to 2.3.0 for new TF version compatibility.
- Replace Opencv with PIL for drum feature resizing and remove opencv from the dependency.

## Enhancement
- Simplify model loading mechanism by unifying the all checkpoint format to use TF format.
- Lazy import extraction functions to boost loading time.
- Change the order of Dockerfile commands for better utilizing cache.

## Documentation
- Add notice about compatibility issue of running on certain CPU architecture.
- Add explaination about enabling auto completion.
- Rephrase sentences in paper according to JOSS review feedback.
- Add explaination about installing development dependencies.
- Use pepy as the alternative source for 'download' state badge.


## Bugs
- Fix bug of unable to find vocal contour checkpoint.
- Fix bug of fail to custom layers of chord module.
- Fix various unit tests bugs.
- Fix minor linter errors.



## 0.4.1 - 2021-06-04
Hotfix version according to issue [#23](https://github.com/Music-and-Culture-Technology-Lab/omnizart/issues/23)

## Feature
- Add a new piano transcription model and set it as the default model while using `music` module.

## Bugs
- Fix bug while parsing weight files in the checkpoint folder.

---

## 0.4.0 - 2021-05-31
Various improvements on music module and some critical bug fixes.

## Enhancement
- Improve the peak finding and thresholding strategy for more stable and better performance.
- Modify the feeding strategy of feature slices with adjustable overlapping rate while making predictions.
- Apply learning rate scheduler for music module.
- Replace the usage of custom training loop of music module with the built-in TF `.fit()` function.

## Bugs
- Fix a critical bug of inference of music module that would lead to missing onsets.
- Fix generation of pertubation of vocal module while training.

## Documentation
- Merge the demo page into master from `build_doc` branch.

---

## 0.3.4 - 2021-05-10
Hotifx version according to issue #19.

## Bugs
- Fix bug of treating numpy array as list while appending elements.

---

## 0.3.3 - 2021-05-07
Hotfix version according to issue #19.

## Bugs
- Fix column inconsistency of `aggregate_f0_info` and `write_agg_f0_results`.
- Update version of dependencies according to the security alert.

---

## 0.3.2 - 2021-02-13

### Enhancement
- Move `load_label` functions of different datasets into dataset structure classes.
- Add custom exception on fail downloading GD file due to access limit.
- Add unit tests on parsing label files into shared intermediate format.

### Bugs
- Fix wrong access name of the dict in vocal midi inference function.
- Fix bug of generating beat module training labels.

---

## 0.3.1 - 2021-01-18

Hotfix release of spleeter error.

### Bugs
- Call Spleeter in CLI mode instead of using python class.

---

## 0.3.0 - 2021-01-17

Release the `beat` module for symbolic domain beat transcription.

### Features
- Release `beat` module.
- Add an example `patch-cnn` module for demonstrating the implementation progress.

### Enhancement
- Refactor the flow of chord module for parsing the feature and label files.
- Modularize F0 information aggragation functions to *utils.py* and *io.py*.
- Improve verbosity on fail to open hdf files.

### Documentation
- Re-arrange the side bar with an additional group of CLI.
- Add custom CSS style for adjusting the width of audio and video elements.

### Bugs
- Fix Spleeter import errors after upgrading to v2.1.2.

---

## 0.2.0 - 2020-12-13

### Vocal melody transcription in both frame- and note-level are live!
We release the modules for vocal melody transcription after a decent amount of effort. 
Now you can transcribe your favorite singing voice.

### Features
- Release `vocal` and `vocal-contour` submodules.

### Enhancement
- Improve chord transcription results by filtering out chord predictions with short duration.
- Resolve the path for transcription output in a consistent way.

### Documentation
- Re-organize Quick Start and Tutorial pages to improve accessibility.
- Move the section for development from README.md to CONTRIBUTING.md.

### Bug Fix
- Fix bugs of passing the wrong parameter to vamp for chroma feature extraction.

---

## 0.1.1 - 2020-12-01
### Features
- Add more supported datasets for download and process.
- Supports to save checkpoints in .pb format with customized model checkpoint callback.

### Enhancement
- Huge refactor of constants.dataset. Improves reusability and add more useful common utilities.
- Modularize common parts of app classes.
- Construct base class of loading dataset samples. Reduce duplicate code and reuse the same functionalities.
- Filter out messy Tensorflow warnings when using CLI.

### Bug Fix
- Resolved bugs of some function parameters not actually being used inside functions.
- Fix CFP extraction down_fs don't actually work.

---

## 0.1.0 - 2020-11-16
### Features
- Add command for synthesizing MIDI file.
- Provides colab for quick start now!

### Enhancement
- Lazy import application instance for avoiding pulling large amount of dependencies.
- Group sub-commands into different sections when showing help message.

---

## 0.1.0-beta.2 - 2020-11-10

### Enhancement
- Better dealing with the input model path.
- Better approach for resolving dataset path when given with "./".
- Add documentation for Conda user for manually install omnizart.

### Bug Fix
- Fix wrong save path of checkpoints.
- Fix installation script for not upgrading pip after activating virtual environment.

---

## 0.1.0-beta.1 - 2020-11-08

First release of `omnizart` CLI tool, as well as a python package.

### Features
- Multi-instrument transcription
- Drum transcription
- Chord transcription
- Download datasets
- Extract feature of datasets for each module
- Train models for each module

---
