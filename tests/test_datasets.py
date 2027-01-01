import zipfile

from omnizart.constants import datasets as dset


def test_download_removes_zip_in_save_path(tmp_path, monkeypatch):
    def fake_download(url, save_path, save_name, unzip):  # pylint: disable=W0613
        with zipfile.ZipFile(f"{save_path}/{save_name}", "w") as zip_ref:
            zip_ref.writestr("dataset/", "")
        return f"{save_path}/dataset", True

    monkeypatch.setattr(dset, "download_large_file_from_google_drive", fake_download)
    dset.McGillBillBoard.download(save_path=str(tmp_path / "data"))
    assert not list((tmp_path / "data").glob("*.zip"))
