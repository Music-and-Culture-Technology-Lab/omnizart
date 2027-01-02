<div align="center">

<img src="https://raw.githubusercontent.com/Music-and-Culture-Technology-Lab/omnizart/main/docs/source/_static/omnizart.svg" alt="Omnizart icon" width="160">

# OMNIZART

[![build](https://github.com/Music-and-Culture-Technology-Lab/omnizart/workflows/general-check/badge.svg)](https://github.com/Music-and-Culture-Technology-Lab/omnizart/actions?query=workflow%3Ageneral-check)
[![docs](https://github.com/Music-and-Culture-Technology-Lab/omnizart/workflows/docs/badge.svg?branch=build_doc)](https://music-and-culture-technology-lab.github.io/omnizart-doc/)
[![PyPI Version](https://img.shields.io/pypi/v/omnizart?color=blue)](https://pypi.org/project/omnizart/)
![PyPI License](https://img.shields.io/pypi/l/omnizart?color=orange)
[![PyPI Downloads](https://img.shields.io/pypi/dm/omnizart?color=c588f7)](https://pypistats.org/packages/omnizart)
[![Docker Pulls](https://img.shields.io/docker/pulls/mctlab/omnizart?color=36fcff)](https://hub.docker.com/r/mctlab/omnizart)

[![DOI](https://joss.theoj.org/papers/10.21105/joss.03391/status.svg)](https://doi.org/10.21105/joss.03391)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.5769022.svg)](https://doi.org/10.5281/zenodo.5769022)

</div>

Omnizart is a Python library that aims for democratizing automatic music transcription.
Given polyphonic music, it is able to transcribe pitched instruments, vocal melody, chords, drum events, and beat.
This is powered by the research outcomes from [Music and Culture Technology (MCT) Lab](https://sites.google.com/view/mctl/home). The paper has been published to [Journal of Open Source Software (JOSS)](https://doi.org/10.21105/joss.03391).

### Transcribe your favorite songs now in Colab [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Music-and-Culture-Technology-Lab/omnizart/blob/master/colab.ipynb) or [![Replicate](https://replicate.com/breezewhite/omnizart/badge)](https://replicate.ai/breezewhite/omnizart)

# Quick start

Visit the [complete document](https://music-and-culture-technology-lab.github.io/omnizart-doc/) for detailed guidance.

## Pip

```bash
# Install omnizart
pip install omnizart

# Download the checkpoints
omnizart download-checkpoints

# Transcribe your songs
omnizart drum transcribe <path/to/audio.wav>
omnizart chord transcribe <path/to/audio.wav>
omnizart music transcribe <path/to/audio.wav>
```

## Docker

```bash
docker pull mctlab/omnizart:latest
docker run -it mctlab/omnizart:latest bash
```

## uv

Supports Python version from 3.8 to 3.14.

```bash
git clone https://github.com/Music-and-Culture-Technology-Lab/omnizart
cd omnizart
uv venv --python 3.14
source .venv/bin/activate
# Adding flag '-e' is much faster once the checkpoints are downloaded.
uv pip install -e .
omnizart download-checkpoints
```

## Conda (install from source)

```bash
git clone https://github.com/Music-and-Culture-Technology-Lab/omnizart
cd omnizart
# Create a new conda environment
conda env create -f environment.yml
conda activate omnizart
# Install omnizart
pip install .
omnizart download-checkpoints
```

## Checkpoints

If `omnizart download-checkpoints` is interrupted, run it again: finished files are verified and skipped.
It asks before replacing a local checkpoint that differs from the official one, such as your own fine-tuned model.
Add `--overwrite` to replace them without asking.

# Supported applications

| Application   | Transcription      | Training           | Evaluation | Description                                      |
| ------------- | ------------------ | ------------------ | ---------- | ------------------------------------------------ |
| music         | :heavy_check_mark: | :heavy_check_mark: |            | Transcribe musical notes of pitched instruments. |
| drum          | :heavy_check_mark: | :interrobang:      |            | Transcribe events of percussive instruments.     |
| vocal         | :heavy_check_mark: | :heavy_check_mark: |            | Transcribe note-level vocal melody.              |
| vocal-contour | :heavy_check_mark: | :heavy_check_mark: |            | Transcribe frame-level vocal melody (F0).        |
| chord         | :heavy_check_mark: | :heavy_check_mark: |            | Transcribe chord progressions.                   |
| beat          | :heavy_check_mark: | :heavy_check_mark: |            | Transcribe beat position.                        |

**NOTES**
The current implementation for the drum model has unknown bugs, preventing loss convergence when training from scratch.
Fortunately, you can still enjoy drum transcription with the provided checkpoints.

## Using models from other people

Only pass model folders you trust to `--model-path`. Settings files are loaded safely, but the
TensorFlow model inside the folder can still run code on your machine when it is loaded.

## Platform notes

**Apple Silicon (macOS arm64) is supported.** The bundled NNLS Chroma Vamp plugin used by
`omnizart chord` now ships an arm64 slice next to the existing x86_64 one. Earlier releases
shipped an x86_64-only plugin, which made chord transcription fail on these machines with
`TypeError: Failed to load plugin: nnls-chroma:nnls-chroma`. See
[issue #38](https://github.com/Music-and-Culture-Technology-Lab/omnizart/issues/38) for the history.

**Linux on arm64 is not supported yet.** The bundled `nnls-chroma.so` is x86-64 only, so chord
transcription fails there for the same reason. Running `scripts/build_vamp_plugin.sh` on an
arm64 Linux host rebuilds the plugin natively as a workaround.

## Citation

If you use this software in your work, please cite:

```
@article{Wu2021,
  doi = {10.21105/joss.03391},
  url = {https://doi.org/10.21105/joss.03391},
  year = {2021},
  publisher = {The Open Journal},
  volume = {6},
  number = {68},
  pages = {3391},
  author = {Yu-Te Wu and Yin-Jyun Luo and Tsung-Ping Chen and I-Chieh Wei and Jui-Yang Hsu and Yi-Chin Chuang and Li Su},
  title = {Omnizart: A General Toolbox for Automatic Music Transcription},
  journal = {Journal of Open Source Software}
}
```
