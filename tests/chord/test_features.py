from omnizart.chord.features import load_feature, load_label
from omnizart.constants.feature import CHORD_INT_MAPPING


def test_frames_after_last_label_have_no_chord(tmp_path):
    lab_path = tmp_path / "majmin.lab"
    lab_path.write_text("0.0\t1.0\tBb:min\n1.0\t2.0\tX\n\n")
    feat_path = tmp_path / "bothchroma.csv"
    chroma = ",".join(["0.5"] * 24)
    feat_path.write_text("".join(f",{onset},{chroma}\n" for onset in [0.5, 1.5, 2.5]))

    feature = load_feature(feat_path, load_label(lab_path))
    assert feature["chord"] == [CHORD_INT_MAPPING[name] for name in ["A#:min", "X", "N"]]
