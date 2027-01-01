"""The entry point of the ``omnizart`` command.

Sub-commands are also added here.

Examples
--------
.. code-block:: bash

    omnizart --help
    omnizart music --help
"""

import os
import sys

import click

LAZY_COMMANDS = {
    "music": ("omnizart.cli.music", "music", "Transcribe instruments and corresponding pitch in the audio."),
    "drum": ("omnizart.cli.drum", "drum", "Transcribe drum percussions."),
    "chord": ("omnizart.cli.chord", "chord", "Transcribe chord progression"),
    "vocal": ("omnizart.cli.vocal", "vocal", "Transcribe vocal notes in the audio."),
    "vocal-contour": (
        "omnizart.cli.vocal_contour",
        "vocal_contour",
        "Transcribe vocal melody (frame-based) in the audio.",
    ),
    "beat": ("omnizart.cli.beat", "beat", "Beat tracking on symbolic domain."),
    "patch-cnn": ("omnizart.cli.patch_cnn", "patch_cnn", "Trancribes vocal melody (frame-based) in the audio."),
    "transcribe": ("omnizart.cli.transcribe", "transcribe", "Transcribe a single audio."),
}


SUB_COMMAND_GROUP = [
    {"Transcription": ["music", "chord", "drum", "vocal", "vocal-contour", "beat", "patch-cnn", "transcribe"]},
    {"Utilities": ["download-checkpoints", "download-dataset", "synth"]},
]


RELEASE_URL = "https://github.com/Music-and-Culture-Technology-Lab/omnizart/releases/download/checkpoints-20211001"

#: Files of the built-in checkpoints. The size (in bytes) is only shown to the users, while sha256 is for verification.
CHECKPOINTS = {
    "chord_v1": {
        "url": f"{RELEASE_URL}/chord_v1@variables.data-00000-of-00001",
        "save_as": "checkpoints/chord/chord_v1/variables/variables.data-00000-of-00001",
        "size": 44242072,
        "sha256": "ba35defa2a043c3cf9d3ef9512a83a6fe6bb62cd247026de50f58bdc0e71317d",
    },
    "drum_keras": {
        "url": f"{RELEASE_URL}/drum_keras@variables.data-00000-of-00001",
        "save_as": "checkpoints/drum/drum_keras/variables/variables.data-00000-of-00001",
        "size": 31090686,
        "sha256": "9e5105215ec8bdee5ebba57c2eef8655a310de99da9f3169b3f857e2185ab464",
    },
    "music_pop": {
        "url": f"{RELEASE_URL}/music_pop@variables.data-00000-of-00001",
        "save_as": "checkpoints/music/music_pop/variables/variables.data-00000-of-00001",
        "size": 33498559,
        "sha256": "7cf77d6b5e95f4034d824049104cc93830a8a2c40399eb45dc8488ad072aeeb4",
    },
    "music_piano": {
        "url": f"{RELEASE_URL}/music_piano@variables.data-00000-of-00001",
        "save_as": "checkpoints/music/music_piano/variables/variables.data-00000-of-00001",
        "size": 50407445,
        "sha256": "bd93da1d0b4e2a59f8c473580380d2388df7ec86d0c8d7803a2863c530d005bf",
    },
    "music_piano-v2": {
        "url": f"{RELEASE_URL}/music_piano-v2@variables.data-00000-of-00001",
        "save_as": "checkpoints/music/music_piano-v2/variables/variables.data-00000-of-00001",
        "size": 84656908,
        "sha256": "a3316d5fed8054bb7f6aa18021d6787484808894a1eceacea0f9a9f2fe1fb684",
    },
    "music_note_stream": {
        "url": f"{RELEASE_URL}/music_note_stream@variables.data-00000-of-00001",
        "save_as": "checkpoints/music/music_note_stream/variables/variables.data-00000-of-00001",
        "size": 33495027,
        "sha256": "a3f1dce36c255b2e34d69e1faba1e0822723240880b5fdd444613fdb2f29eb15",
    },
    "vocal_semi": {
        "url": f"{RELEASE_URL}/vocal_semi@variables.data-00000-of-00001",
        "save_as": "checkpoints/vocal/vocal_semi/variables/variables.data-00000-of-00001",
        "size": 114617623,
        "sha256": "c60c2e441adbe00f7c8c204a1b923e16bb35efa364ed76320bd70356496a9cc3",
    },
    "vocal_contour": {
        "url": f"{RELEASE_URL}/contour@variables.data-00000-of-00001",
        "save_as": "checkpoints/vocal/vocal_contour/variables/variables.data-00000-of-00001",
        "size": 50401019,
        "sha256": "6b5c76f749ab552d7735fdcd472ebf29dd31d41609fe8b1160b9c037d6919339",
    },
    "beat": {
        "url": f"{RELEASE_URL}/beat_blstm@variables.data-00000-of-00001",
        "save_as": "checkpoints/beat/beat_blstm/variables/variables.data-00000-of-00001",
        "size": 400241555,
        "sha256": "673692c2d4cff145bcaad5396d61e480aa442c86f1ac928be2da18568a306057",
    },
    "patch_cnn_melody": {
        "url": f"{RELEASE_URL}/patch_cnn_melody@variables.data-00000-of-00001",
        "save_as": "checkpoints/patch_cnn/patch_cnn_melody/variables/variables.data-00000-of-00001",
        "size": 708098,
        "sha256": "bbbd11fc0b60a5f3986c39f7bb3985205d719031f70f916edc560f8b4d01b51a",
    },
}


class GroupSubCommandHelpMsg(click.Group):
    """Group different types of sub-commands when showing help message."""

    def format_commands(self, ctx, formatter):
        all_commands = self.list_commands(ctx)
        limit = formatter.width - 6 - max(len(cmd) for cmd in all_commands)

        for group in SUB_COMMAND_GROUP:
            grp_name = list(group.keys())[0]
            subcommands = list(group.values())[0]
            rows = []
            for subcommand in subcommands:
                if subcommand in LAZY_COMMANDS:
                    help_msg = LAZY_COMMANDS[subcommand][2]
                else:
                    cmd = self.get_command(ctx, subcommand)
                    help_msg = cmd.get_short_help_str(limit) if cmd else ""
                rows.append((subcommand, help_msg))
                if subcommand in all_commands:
                    all_commands.remove(subcommand)

            with formatter.section(grp_name):
                formatter.write_dl(rows)

        other_cmd = []
        for subcommand in all_commands:
            if subcommand in LAZY_COMMANDS:
                help_msg = LAZY_COMMANDS[subcommand][2]
            else:
                cmd = self.get_command(ctx, subcommand)
                if cmd is None:
                    continue
                if cmd.hidden:
                    continue
                help_msg = cmd.get_short_help_str(limit)
            other_cmd.append((subcommand, help_msg))

        if len(other_cmd) > 0:
            with formatter.section("Others"):
                formatter.write_dl(other_cmd)

    def get_command(self, ctx, name):
        cmd = self.commands.get(name)
        if cmd is not None:
            return cmd

        if name in LAZY_COMMANDS:
            import importlib

            mod_path, var_name, _ = LAZY_COMMANDS[name]
            mod = importlib.import_module(mod_path)
            cmd = getattr(mod, var_name)
            self.add_command(cmd, name)
            return cmd

        return None

    def list_commands(self, ctx):
        return sorted(list(set(LAZY_COMMANDS.keys()).union(self.commands.keys())))


@click.group(cls=GroupSubCommandHelpMsg)
def entry():
    pass


@click.command()
@click.argument(
    "dataset",
    type=click.Choice(["Maestro", "MusicNet", "McGill", "BPS-FH", "Ext-Su", "MIR1K", "CMedia"], case_sensitive=False),
)
@click.option(
    "-o", "--output", default="./", help="Path for saving the downloaded dataset.", type=click.Path(writable=True)
)
def download_dataset(dataset, output):
    """A quick command for downloading datasets.

    Ext-Su and CMedia are no longer available.
    """
    from urllib.error import URLError

    import omnizart.constants.datasets as dset
    from omnizart.remote import DownloadError, GDFileAccessLimited

    struct = {
        "maestro": dset.MaestroStructure,
        "musicnet": dset.MusicNetStructure,
        "mcgill": dset.McGillBillBoard,
        "bps-fh": dset.BeethovenSonatasStructure,
        "ext-su": dset.ExtSuStructure,
        "mir1k": dset.MIR1KStructure,
        "cmedia": dset.CMediaStructure,
    }[dataset.lower()]
    if struct.url is None:
        raise click.ClickException(f"The {dataset} dataset is no longer available.")

    click.echo(f"Downloading {dataset} dataset and save to {output}")
    try:
        struct.download(save_path=output)
    except (DownloadError, GDFileAccessLimited, URLError) as exp:
        click.secho(f"Warning: the {dataset} dataset can't be downloaded automatically.", fg="yellow", err=True)
        click.echo("The link may be broken, or the source requires signing in or another verification.", err=True)
        click.echo(f"Please download it manually from: {struct.page_url}", err=True)
        raise click.ClickException(str(exp)) from exp


def _is_interactive():
    return sys.stdin.isatty()


def _confirm_overwrite(name, path, official_size):
    """Warn about a local checkpoint that differs from the official one, and decide whether to replace it."""
    click.secho(f"Warning: the local checkpoint '{name}' differs from the official release.", fg="yellow")
    click.echo("It may be your own fine-tuned model, or an incomplete download.")
    click.echo(f"  File: {path}")
    click.echo(f"  Size: {os.path.getsize(path)} bytes (official: {official_size})")
    if not _is_interactive():
        click.echo("Keeping the local file. Use --overwrite to replace it.")
        return False
    return click.confirm("Overwrite it?", default=False)


@click.command()
@click.option("--output-path", help="Explicitly specify the path to the omnizart project for storing checkpoints.")
@click.option("--overwrite", is_flag=True, help="Replace local checkpoints that differ from the official ones.")
def download_checkpoints(output_path, overwrite):
    """Download the archived checkpoints of different models.

    Checkpoints that are already downloaded are skipped, so run this again to continue after a failure.
    """
    from omnizart import MODULE_PATH
    from omnizart.remote import DownloadError, download, sha256sum

    if output_path is not None:
        abs_path = os.path.abspath(output_path)
        output_path = os.path.join(abs_path, "omnizart")
    else:
        output_path = MODULE_PATH

    for checkpoint, info in CHECKPOINTS.items():
        file_path = os.path.join(output_path, info["save_as"])
        if os.path.exists(file_path):
            if sha256sum(file_path) == info["sha256"]:
                click.echo(f"Already downloaded: {checkpoint}")
                continue
            if not overwrite and not _confirm_overwrite(checkpoint, file_path, info["size"]):
                click.echo(f"Skipped: {checkpoint}")
                continue

        click.echo(f"Downloading checkpoints: {checkpoint}")
        save_path, save_name = os.path.split(file_path)
        try:
            download(info["url"], save_path=save_path, save_name=save_name, sha256=info["sha256"])
        except DownloadError as exp:
            raise click.ClickException(
                f"Checkpoint '{checkpoint}': {exp}\nRun the command again to continue from this checkpoint."
            ) from exp


@click.command()
@click.argument("input_midi", type=click.Path(exists=True))
@click.option(
    "-o", "--output-path", help="Output path of the synthesized midi.", type=click.Path(writable=True), default="./"
)
@click.option("--sf2-path", help="Path to your own soundfont file.", type=click.Path(exists=True))
def synth(input_midi, output_path, sf2_path):
    """Synthesize the MIDI into wav file.

    If --sf2-path is not specified, will use the default soundfont file same as used by MuseScore."
    """
    from omnizart.constants.midi import SOUNDFONT_PATH
    from omnizart.remote import download_large_file_from_google_drive
    from omnizart.utils import ensure_path_exists, synth_midi

    f_name, _ = os.path.splitext(os.path.basename(input_midi))
    out_name = f"{f_name}_synth.wav"
    if os.path.isdir(output_path):
        # Specifies only directory without file name.
        # Use the default file name.
        ensure_path_exists(output_path)
        output_file = os.path.join(output_path, out_name)
    else:
        # Already specified the output file name.
        f_dir = os.path.dirname(os.path.abspath(output_path))
        ensure_path_exists(f_dir)
        output_file = output_path
    click.echo(f"Output file as: {output_file}")

    if sf2_path is None:
        if not os.path.exists(SOUNDFONT_PATH):
            # Download the default soundfont file.
            click.echo("Downloading default sondfont file...")
            download_large_file_from_google_drive(
                url="https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2",
                file_length=215614036,
                save_path=os.path.dirname(SOUNDFONT_PATH),
                save_name=os.path.basename(SOUNDFONT_PATH),
            )
        sf2_path = SOUNDFONT_PATH

    click.echo("Synthesizing MIDI...")
    synth_midi(input_midi, output_path=output_file, sf2_path=sf2_path)
    click.echo("Synthesize finished")


entry.add_command(download_dataset)
entry.add_command(download_checkpoints)
entry.add_command(synth)
