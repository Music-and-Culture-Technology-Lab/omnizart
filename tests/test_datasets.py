import io
import tarfile
import zipfile
from urllib.error import URLError

import pytest
from click.testing import CliRunner

from omnizart import remote
from omnizart.cli.cli import entry
from omnizart.constants import datasets as dset


def test_download_removes_zip_in_save_path(tmp_path, monkeypatch):
    def fake_download(url, save_path, save_name, unzip):  # pylint: disable=W0613
        with zipfile.ZipFile(f"{save_path}/{save_name}", "w") as zip_ref:
            zip_ref.writestr("dataset/", "")
        return f"{save_path}/dataset", True

    monkeypatch.setattr(dset, "download_large_file_from_google_drive", fake_download)
    dset.McGillBillBoard.download(save_path=str(tmp_path / "data"))
    assert not list((tmp_path / "data").glob("*.zip"))


def test_mcgill_data_pair(tmp_path):
    index = "id,chart_date,target_rank,actual_rank,title,artist,peak_rank,weeks_on_chart\n"
    index += "1,1987-07-11,82,,,,,\n"
    index += "3,1961-07-03,56,57,I Don't Mind,James Brown,47,8\n"
    index += "1001,1971-08-07,32,31,Some Title,Some Artist,29,12\n"
    (tmp_path / "billboard-2.0-index.csv").write_text(index)
    for song_id in ["0003", "1001"]:
        for folder, name in [("billboard-2.0-chordino", "bothchroma.csv"), ("billboard-2.0.1-mirex", "majmin.lab")]:
            (tmp_path / folder / song_id).mkdir(parents=True)
            (tmp_path / folder / song_id / name).touch()

    def expected(song_id):
        return [(
            str(tmp_path / "billboard-2.0-chordino" / song_id / "bothchroma.csv"),
            str(tmp_path / "billboard-2.0.1-mirex" / song_id / "majmin.lab"),
        )]

    assert dset.McGillBillBoard.get_train_data_pair(str(tmp_path)) == expected("0003")
    assert dset.McGillBillBoard.get_test_data_pair(str(tmp_path)) == expected("1001")


@pytest.mark.parametrize("name", ["Ext-Su", "CMedia"])
def test_unavailable_dataset(name, tmp_path):
    result = CliRunner().invoke(entry, ["download-dataset", name, "-o", str(tmp_path)])
    assert result.exit_code == 1
    assert f"The {name} dataset is no longer available." in result.output


def _serve(monkeypatch, content):
    def fake_download_once(url, out_path, **kwargs):  # pylint: disable=W0613
        with open(out_path, "wb") as out:
            out.write(content)

    monkeypatch.setattr(remote, "_download_once", fake_download_once)


def test_download_tar_dataset(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar_ref:
        info = tarfile.TarInfo("musicnet/train_labels/1727.csv")
        info.size = 4
        tar_ref.addfile(info, io.BytesIO(b"data"))
    _serve(monkeypatch, buffer.getvalue())

    result = CliRunner().invoke(entry, ["download-dataset", "MusicNet", "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "musicnet" / "train_labels" / "1727.csv").read_bytes() == b"data"
    assert [path.name for path in tmp_path.iterdir()] == ["musicnet"]


def test_download_zip_without_folder_entries(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zip_ref:
        for idx in range(10):
            zip_ref.writestr(f"MIR-1K/Wavfile/{idx}.wav", "")
    _serve(monkeypatch, buffer.getvalue())

    dset.MIR1KStructure.download(save_path=str(tmp_path))
    assert len(list((tmp_path / "MIR-1K" / "train_data").iterdir())) == 9
    assert len(list((tmp_path / "MIR-1K" / "test_data").iterdir())) == 1


@pytest.mark.parametrize("error", [None, OSError("HTTP Error 403: Forbidden")])
def test_source_requires_verification(tmp_path, monkeypatch, error):
    _serve(monkeypatch, b"<html>Please sign in</html>")
    if error is not None:
        def refuse(*args, **kwargs):
            raise error

        monkeypatch.setattr(remote, "_download_once", refuse)

    result = CliRunner().invoke(entry, ["download-dataset", "MusicNet", "-o", str(tmp_path)])
    assert result.exit_code == 1
    assert "https://zenodo.org/records/5120004" in result.output


def test_broken_google_drive_link(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise URLError("Not Found")

    monkeypatch.setattr(dset, "download_large_file_from_google_drive", fail)
    result = CliRunner().invoke(entry, ["download-dataset", "McGill", "-o", str(tmp_path)])
    assert result.exit_code == 1
    assert dset.McGillBillBoard.page_url in result.output
