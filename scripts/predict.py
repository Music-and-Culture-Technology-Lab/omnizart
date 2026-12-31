"""
To push this model to replicate.com, first run `omnizart download-checkpoints --output-path ./` in the root of
this repository, to save the checkpoints to omnizart/checkpoints. Then run `cog push`.
Further documentation can be found at https://replicate.com/docs and https://github.com/replicate/cog
"""

import os
import shutil
import subprocess
import tempfile
from typing import Optional

import scipy.io.wavfile as wave
from cog import BaseModel, BaseRunner, Input, Path

from omnizart.remote import download_large_file_from_google_drive
from omnizart.beat import app as bapp
from omnizart.chord import app as capp
from omnizart.drum import app as dapp
from omnizart.music import app as mapp
from omnizart.vocal import app as vapp
from omnizart.vocal_contour import app as vcapp


class Output(BaseModel):
    # Not available for the vocal-contour mode
    midi: Optional[Path] = None
    # The rendered audio in mp3 format, only when render_audio is set
    wav: Optional[Path] = None
    # Only for the chord and vocal-contour modes
    csv: Optional[Path] = None


class Runner(BaseRunner):
    def setup(self):
        self.SF2_FILE = "general_soundfont.sf2"
        if not os.path.exists(self.SF2_FILE):
            print("Downloading soundfont...")
            download_large_file_from_google_drive(
                "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2",
                file_length=215614036,
                save_name=self.SF2_FILE,
            )
        self.app = {"music": mapp, "chord": capp, "drum": dapp, "vocal": vapp, "vocal-contour": vcapp, "beat": bapp}
        self.model_path = {"piano": "Piano", "piano-v2": "PianoV2", "assemble": "Stream", "pop-song": "Pop", "": None}

    def run(
        self,
        audio: Path = Input(description="Path to the input music. Supports mp3 and wav format."),
        mode: str = Input(
            default="music-piano-v2",
            description="Transcription mode",
            choices=[
                "music-piano", "music-piano-v2", "music-assemble", "chord", "drum", "vocal", "vocal-contour", "beat"
            ],
        ),
        render_audio: bool = Input(default=False, description="Whether to also render the transcription to mp3"),
    ) -> Output:
        """Transcribe the given music"""
        model = ""
        if mode.startswith("music"):
            mode, model = mode.split("-", 1)

        # The returned files have to exist after this function returns, thus are stored outside of the temporary folder.
        out_dir = tempfile.mkdtemp()
        output = Output()
        with tempfile.TemporaryDirectory() as temp_dir:
            wav_file_path = str(audio)
            if not wav_file_path.endswith(".wav"):
                # Don't rely on the extension: files given as data URI may have another one or none, even if it is wav.
                wav_file_path = os.path.join(temp_dir, "input.wav")
                subprocess.run(["ffmpeg", "-y", "-i", str(audio), wav_file_path], check=True)

            midi_path = os.path.join(temp_dir, "out.mid")
            result = self.app[mode].transcribe(wav_file_path, model_path=self.model_path[model], output=midi_path)

            if mode == "vocal-contour":
                # Returns the pitch contour instead of MIDI, and writes it as csv and rendered audio.
                rendered_path = f"{midi_path}_trans.wav"
                output.csv = Path(shutil.copy(f"{midi_path}_f0.csv", os.path.join(out_dir, "out.csv")))
            else:
                rendered_path = os.path.join(temp_dir, "out_synth.wav")
                output.midi = Path(shutil.copy(midi_path, out_dir))
                if mode == "chord":
                    output.csv = Path(shutil.copy(os.path.join(temp_dir, "out.csv"), out_dir))
                if render_audio:
                    print("Synthesizing MIDI...")
                    wave.write(rendered_path, 44100, result.fluidsynth(fs=44100, sf2_path=self.SF2_FILE))

            if render_audio:
                mp3_path = os.path.join(out_dir, "out.mp3")
                subprocess.run(["ffmpeg", "-y", "-i", rendered_path, mp3_path], check=True)
                output.wav = Path(mp3_path)
        return output
