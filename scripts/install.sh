#!/bin/bash

set -e

# Script for installing the 'omnizart' command and the required packages.
#
# By default, everything is installed into the current environment. With the 'venv' argument
# (`scripts/install.sh venv`), a virtual environment is first created with 'python -m venv .venv',
# and everything is installed there. As the installation finished, just activate the environment
# and enjoy~.


USE_VENV=false
if [ ! -z "$1" ] && [ "$1" = "venv"  ]; then
    USE_VENV=true
fi


upgrade_pkg() {
    python3 -m pip install --upgrade pip
    pip install --upgrade setuptools
    pip install wheel
}


activate_venv_with_venv() {
    python3 -m venv .venv
    source .venv/bin/activate
}

install_with_pip() {
    # Install using setuptools build backend. setup.py will handle
    # build-time pre-installation of Cython, numpy, madmom, and vamp.
    pip install .
}


check_if_venv_activated() {
    # Check if virtual environment was successfully activated.
    if [ -z $VIRTUAL_ENV ]; then
        >&2 echo "Fail to activate virtualenv..."
        exit 1
    else
        echo "Successfully activate virtualenv";
    fi
}


# ------------ Start Installation ------------ #
if [ "$USE_VENV" = "true" ]; then
    activate_venv_with_venv
    check_if_venv_activated
fi

# Need to upgrade pip first, or latter installation may fail.
upgrade_pkg
install_with_pip

omnizart download-checkpoints

if [ "$USE_VENV" = "true" ]; then
    echo -e "\nTo activate the environment, run the following command:\n source .venv/bin/activate"
fi
