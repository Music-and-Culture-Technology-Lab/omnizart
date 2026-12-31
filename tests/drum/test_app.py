import sys

import numpy as np
import pytest

from omnizart.drum import app


@pytest.mark.parametrize("mode", [None, "Keras"])
def test_load_model(mode):
    app._load_model(mode, custom_objects=app.custom_objects)


@pytest.mark.parametrize("options, expected", [
    ({}, (3, 3)),
    ({"beat_tracker_num_threads": 1, "beat_tracker_parallel_workers": 0}, (1, 0)),
])
def test_transcribe_passes_beat_tracker_options(mocker, options, expected):
    # `omnizart.drum.app` resolves to the app instance, so get the module from `sys.modules`.
    module = sys.modules["omnizart.drum.app"]
    # `autospec` makes the mock reject arguments that the real function does not accept.
    extract = mocker.patch.object(
        module, "extract_patch_cqt", autospec=True, return_value=(np.zeros((1, 120, 120)), np.zeros(1))
    )
    mocker.patch.object(module, "predict")
    mocker.patch.object(module, "inference")
    mocker.patch.object(app, "_load_model", return_value=(mocker.MagicMock(), mocker.MagicMock()))
    mocker.patch.object(app, "_output_midi")

    app.transcribe(__file__, **options)

    kwargs = extract.call_args[1]
    assert (kwargs["beat_tracker_num_threads"], kwargs["beat_tracker_parallel_workers"]) == expected
