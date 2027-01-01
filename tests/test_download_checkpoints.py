import hashlib
import importlib

import pytest
from click.testing import CliRunner

from omnizart import remote


cli = importlib.import_module("omnizart.cli.cli")
CONTENTS = {"first": b"first weights", "second": b"second weights"}


@pytest.fixture
def downloads(mocker):
    """Use two small checkpoints, and replace the network access with their contents.

    Returns the list of requested names. Put a name in `downloads.broken` to serve wrong data for it.
    """
    class Requests(list):
        def __init__(self):
            super().__init__()
            self.broken = set()

    requests = Requests()
    mocker.patch.object(cli, "CHECKPOINTS", {
        name: {
            "url": name,
            "save_as": f"checkpoints/{name}/weights",
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        for name, content in CONTENTS.items()
    })

    def fake_download_once(url, out_path, sha256=None, **kwargs):
        requests.append(url)
        with open(out_path, "wb") as out:
            out.write(b"broken" if url in requests.broken else CONTENTS[url])
        if remote.sha256sum(out_path) != sha256:
            raise remote.DownloadError("SHA-256 mismatch")

    mocker.patch.object(remote, "_download_once", side_effect=fake_download_once)
    return requests


def _run(tmp_path, *args, **kwargs):
    return CliRunner().invoke(cli.entry, ["download-checkpoints", "--output-path", str(tmp_path), *args], **kwargs)


def _weights(tmp_path, name):
    return tmp_path / "omnizart" / "checkpoints" / name / "weights"


def _write_local(tmp_path, name, content):
    path = _weights(tmp_path, name)
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    return path


def test_finished_checkpoints_are_skipped(tmp_path, downloads):
    assert _run(tmp_path).exit_code == 0
    assert downloads == ["first", "second"]
    assert _weights(tmp_path, "second").read_bytes() == CONTENTS["second"]

    result = _run(tmp_path)
    assert result.exit_code == 0
    assert "Warning" not in result.output
    assert downloads == ["first", "second"]


def test_continue_from_failed_checkpoint(tmp_path, downloads):
    downloads.broken.add("second")
    result = _run(tmp_path)
    assert result.exit_code == 1
    assert "second" in result.output
    assert downloads == ["first", "second", "second", "second"]
    assert list(_weights(tmp_path, "second").parent.iterdir()) == []

    downloads.clear()
    downloads.broken.clear()
    assert _run(tmp_path).exit_code == 0
    assert downloads == ["second"]


@pytest.mark.parametrize("answer, overwritten", [("y\n", True), ("n\n", False), ("\n", False)])
def test_ask_before_overwriting_different_checkpoint(tmp_path, downloads, mocker, answer, overwritten):
    mocker.patch.object(cli, "_is_interactive", return_value=True)
    path = _write_local(tmp_path, "first", b"fine-tuned")
    result = _run(tmp_path, input=answer)
    assert result.exit_code == 0
    assert result.output.count("Warning") == 1
    assert path.read_bytes() == (CONTENTS["first"] if overwritten else b"fine-tuned")
    assert downloads == (["first", "second"] if overwritten else ["second"])


def test_ask_only_once_and_keep_local_file_when_retries_fail(tmp_path, downloads, mocker):
    mocker.patch.object(cli, "_is_interactive", return_value=True)
    downloads.broken.add("first")
    path = _write_local(tmp_path, "first", b"fine-tuned")
    result = _run(tmp_path, input="y\n")
    assert result.exit_code == 1
    assert result.output.count("Warning") == 1
    assert downloads == ["first"] * 3
    assert path.read_bytes() == b"fine-tuned"


def test_keep_different_checkpoint_when_nobody_can_answer(tmp_path, downloads):
    path = _write_local(tmp_path, "first", b"fine-tuned")
    result = _run(tmp_path)
    assert result.exit_code == 0
    assert "Warning" in result.output and "--overwrite" in result.output
    assert path.read_bytes() == b"fine-tuned"
    assert downloads == ["second"]


def test_overwrite_option_does_not_ask(tmp_path, downloads):
    path = _write_local(tmp_path, "first", b"fine-tuned")
    result = _run(tmp_path, "--overwrite")
    assert result.exit_code == 0
    assert "Warning" not in result.output
    assert path.read_bytes() == CONTENTS["first"]
