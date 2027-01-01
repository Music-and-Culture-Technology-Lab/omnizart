Quick Start
===========

Colab
#####

Play with the `Colab notebook <https://bit.ly/omnizart-colab>`_  to transcribe your favorite song without hassles.
You can also follow the installation below to enjoy Omnizart locally.

Installation
############

Using pip
*********

Omnizart is under development and will be updated regularly on PyPI.
Use ``pip`` to install the latest stable version.

.. code-block:: bash

    # Install the prerequisites manually since there are some dependencies can't be
    # resolved automatically.
    pip install numpy Cython

    # Additional system packages are required to fully use Omnizart.
    sudo apt-get install libsndfile-dev fluidsynth ffmpeg

    # Install Omnizart
    pip install omnizart

    # Then download the checkpoints
    omnizart download-checkpoints


Using uv
********

`uv <https://docs.astral.sh/uv/getting-started/installation/>`_ installs Omnizart from source,
and sets up the Python version for you. Python 3.8 to 3.14 are supported.
The system packages listed above are needed as well.

.. code-block:: bash

    # Clone the omnizart repository from GitHub
    git clone https://github.com/Music-and-Culture-Technology-Lab/omnizart.git
    cd omnizart

    # Create and activate a virtual environment
    uv venv --python 3.14
    source .venv/bin/activate

    # Install Omnizart. The flag '-e' makes it much faster once the checkpoints are downloaded.
    uv pip install -e .

    # Then download the checkpoints
    omnizart download-checkpoints

For development, install with ``uv pip install -e ".[dev,docs]"`` instead.


Downloading checkpoints
***********************

If ``omnizart download-checkpoints`` is interrupted, run it again: finished files are verified and skipped.
It asks before replacing a local checkpoint that differs from the official one, such as your own fine-tuned
model. Add ``--overwrite`` to replace them without asking.


Development installation
************************

For the development installation, clone the git repo and the installation
creates a virtual environment under the directory *omnizart/* by default.

.. code-block:: bash

    # Clone the omnizart repository from GitHub
    git clone https://github.com/Music-and-Culture-Technology-Lab/omnizart.git

    # Install dependencies, with checkpoints automatically downloaded
    cd omnizart
    make install

    # Install Dev dependencies, since they will not be installed by default
    source .venv/bin/activate
    pip install -e ".[dev,docs]"


CLI
###

Below is an example usage of pitched instrument transcription with the command-line interface,
first transcribing a piece of music and then synthesizing the results.
For more details and other types of transcription, refer to :doc:`tutorial`.

Transcription
*************

The example transcribes a piece of music, being monophonic or polyphonic,
to a MIDI file of the transcribed pitched notes and a CSV file with more information.

.. code-block:: bash

    omnizart music transcribe <path/to/example.wav>


Sonification
************

Omnizart renders the transcribed MIDI file with default soundfonts,
synthesizing an audio in WAV by the command below.
For the first-time execution, it is expected to take a bit for downloading the free-licensed soundfonts.

.. code-block:: bash

    omnizart synth example.mid


Auto Completion
***************

To enable auto completion, type the following according to your environment type.

.. code-block:: bash

    # For bash
    _OMNIZART_COMPLETE=source_bash omnizart > omnizart-complete.sh

    # For zsh
    _OMNIZART_COMPLETE=source_zsh omnizart > omnizart-complete.sh

    # Source the generated script to enable
    source omnizart-complete.sh
