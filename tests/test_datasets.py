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
