"""Functions related to networking.

Containing functions to download files from the internet. Supports
download *zipped* files from Google Drive.

"""

# pylint: disable=R0914,R0915,W0612
import hashlib
import html.parser
import http.client
import http.cookiejar
import os
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile

#: Mapping bytes to human-readable size unit.
SIZE_MAPPING = [(1, "B"), (2**10, "KB"), (2**20, "MB"), (2**30, "GB"), (2**40, "TB")]

#: Seconds to wait for a stalled connection before giving up.
TIMEOUT = 30


class GDFileAccessLimited(Exception):
    """Custom exception on failing to download GD file.

    This exception is raised when the GD file is overly accessed during a certain
    period.
    """

    pass


class DownloadError(Exception):
    """Raised when a file can't be downloaded completely and correctly."""


def sha256sum(path):
    """Compute the SHA-256 value of a file, as a hex string."""
    digest = hashlib.sha256()
    with open(path, "rb") as inp:
        for chunk in iter(lambda: inp.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_byte(size, digit=2):
    """Format the given byte size into human-readable string."""
    rounding = f".{digit}f"
    for idx, (bound, unit) in enumerate(SIZE_MAPPING):
        if size <= bound:
            bound, unit = SIZE_MAPPING[idx - 1]
            return f"{size / bound:{rounding}}{unit}"
    return str(size)


def _download_once(url, out_path, file_length=None, cookie_file=None, sha256=None):
    """Download the url to the given path, and raise an exception if the result is incomplete or incorrect."""
    total_size = 0
    if cookie_file is None:
        resp = urllib.request.urlopen(url, timeout=TIMEOUT)
    else:
        cookie_jar = http.cookiejar.MozillaCookieJar()
        cookie_jar.load(cookie_file)
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))
        resp = opener.open(url, timeout=TIMEOUT)
        if "text/html" in resp.getheader("Content-Type", ""):
            # Google Drive answers with a web page instead of the file, e.g. when the download quota is exceeded.
            resp.close()
            raise GDFileAccessLimited("The resource is temporarily unavailable due to file being overly accessed")

    expected_size = int(resp.getheader("Content-Length", -1))
    length = expected_size
    if length == -1 and file_length is not None:
        length = file_length
    print(f"Total size: {format_byte(length)}")

    init_chunk_size_mb = 0.1
    chunk_size = round(init_chunk_size_mb * 2**20)
    diff_t = 1
    speed_history = [chunk_size]
    avg_speed = sum(speed_history) / len(speed_history)
    with resp, open(out_path, "wb") as out:
        start_t = time.time()
        while True:
            percent = f"{(total_size / length * 100):.2f}" if length > 0 else "?"
            print(f"Progress: {percent}%, {format_byte(total_size)}, {format_byte(avg_speed)}/s" + " " * 6, end="\r")
            data = resp.read(chunk_size)
            if not data:
                break
            size = out.write(data)
            total_size += size

            diff_t = time.time() - start_t
            if diff_t > 0.2:
                chunk_size /= 1.5
            else:
                chunk_size *= 1.1
            chunk_size = round(chunk_size)
            speed_history.append(chunk_size)
            speed_history = speed_history[-40:]  # Keep only 40 records
            avg_speed = sum(speed_history) / len(speed_history)
            start_t = time.time()

        # A dropped connection looks the same as the end of the file, so check the size explicitly.
        if expected_size not in (-1, total_size):
            raise DownloadError(f"Connection closed early, received {total_size} of {expected_size} bytes")

        sys.stdout.write("\033[2K\033[1G")
        print(f"Progress: 100%, {format_byte(total_size)}, {format_byte(avg_speed)}/s")

    if sha256 is not None:
        actual = sha256sum(out_path)
        if actual != sha256:
            raise DownloadError(f"SHA-256 mismatch, expected {sha256} but got {actual}")


def _extract(archive_path, save_path):
    """Extract a zip or tar file, and return the path to its root folder, or None if it's not such a file."""
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zip_ref:
            members = zip_ref.infolist()
            for idx, member in enumerate(members):
                sys.stdout.write("\033[2K\033[1G")
                print(f"Progress: {(idx + 1) / len(members) * 100:.2f}% - {member.filename}", end="\r")
                zip_ref.extract(member, path=save_path)
            first_name = members[0].filename
    elif tarfile.is_tarfile(archive_path):
        # Refuses files outside the target folder. Not available in the early patch versions of Python 3.8 to 3.11.
        filter_args = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        first_name = None
        with tarfile.open(archive_path) as tar_ref:
            # Listing all the members first means decompressing the whole file twice, thus no percentage here.
            for member in tar_ref:
                sys.stdout.write("\033[2K\033[1G")
                print(f"Extracting: {member.name}", end="\r")
                tar_ref.extract(member, path=save_path, **filter_args)
                first_name = first_name or member.name
    else:
        return None
    print("")

    # All the files are assumed to be in a single root folder.
    root_folder = os.path.normpath(first_name).split(os.sep)[0]
    return os.path.abspath(os.path.join(save_path, root_folder))


def download(
    url, file_length=None, save_path="./", save_name=None, cookie_file=None, unzip=False, sha256=None, max_attempts=3
):
    """Download file from the internet.

    Download file from the remote URL, with progress visualization and dynamic downloading
    rate adjustment. Uses pure python built-in packages, no additional package requirement.

    The data is written to a temporary ``.part`` file, which replaces the output file only
    after being verified. The ``.part`` file is always removed on failure, and an already
    existing output file is then left untouched.

    Parameters
    ----------
    url: URL
        The file download url.
    file_length: float
        In bytes. If the length can't be retrieved from the response header, but can be
        obtained by other approaches, you can explicitly specify the length for progress
        visualization.
    save_path: Path
        The path to store the donwloaded file.
    save_name: str
        Explicitly specify the file name to be stored. If not given, default to parse the
        name from the given url.
    cookie_file: Path
        Path to the cookie file. Suitable for stateful download (e.g. Google Drive).
    unzip: bool
        Whether to extract the downloaded file (zip or tar, e.g. ``.tar.gz``). Will not delete
        the original downloaded file.
    sha256: str
        Expected SHA-256 value of the file. If not given, only the file size is verified,
        given that the server reports it.
    max_attempts: int
        Number of times to try before raising the exception.

    Returns
    -------
    path: Path
        The absolute path to the downloaded/extracted folder/file.

    Raises
    ------
    DownloadError
        If all the attempts failed.
    """
    filename = os.path.basename(url) if save_name is None else save_name
    out_path = os.path.join(save_path, filename)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"Output path: {out_path}")

    part_path = out_path + ".part"
    for attempt in range(1, max_attempts + 1):
        try:
            _download_once(url, part_path, file_length=file_length, cookie_file=cookie_file, sha256=sha256)
            os.replace(part_path, out_path)
            break
        except (OSError, http.client.HTTPException, DownloadError) as exp:
            print(f"\nDownload failed (attempt {attempt}/{max_attempts}): {exp}")
            if attempt == max_attempts:
                raise DownloadError(f"Failed to download {url} after {max_attempts} attempts: {exp}") from exp
        finally:
            # Also covers interruptions like Ctrl+C.
            if os.path.exists(part_path):
                os.remove(part_path)

    if not unzip:
        return os.path.abspath(out_path), True

    print("Extracting files...")
    extracted_path = _extract(out_path, save_path)
    if extracted_path is None:
        print("File is not a zip or tar file, do nothing...")
        return os.path.abspath(out_path), False
    return extracted_path, True


class _ConfirmFormParser(html.parser.HTMLParser):
    """Collect the address and the hidden fields of the download form on Google Drive's warning page."""

    def __init__(self):
        super().__init__()
        self.action = None
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form" and attrs.get("id") == "download-form":
            self.action = attrs.get("action")
        elif tag == "input" and attrs.get("type") == "hidden" and self.action is not None:
            self.fields[attrs.get("name")] = attrs.get("value")


def _parse_confirmed_url(page):
    """Get the url behind the "Download anyway" button, or None if the page has no such button."""
    parser = _ConfirmFormParser()
    parser.feed(page)
    if parser.action is None:
        return None
    return f"{parser.action}?{urllib.parse.urlencode(parser.fields)}"


def download_large_file_from_google_drive(url, file_length=None, save_path="./", save_name=None, unzip=False):
    """Google Drive file downloader.

    Download function dedicated for Google Drive files. Mainly to deal with download
    large files and the confirmation page.

    Parameters
    ----------
    url: URL
        Could be a full google drive download url or the file ID.
    file_length: float
        In bytes. If the length can't be retrieved from the response header, but can be
        obtained by other approaches, you can explicitly specify the length for progress
        visualization.
    save_path: Path
        Path to store the downloaded file.
    save_name: str
        Explicitly specify the file name to be stored. If not given, default to parse the
        name from the given url.
    unzip: bool
        Whether to extract the downloaded file (zip or tar, e.g. ``.tar.gz``). Will not delete
        the original downloaded file.

    Returns
    -------
    path: Path
        The absolute path to the downloaded/extracted folder/file.
    """
    if not (url.startswith("https://") or url.startswith("http://")):
        # The given 'url' is actually a file ID.
        assert len(url) == 33
        url = f"https://drive.google.com/uc?export=download&id={url}"

    if urllib.parse.urlparse(url).hostname not in ("drive.google.com", "docs.google.com"):
        # Only Google Drive has the confirmation page. Looking for it means fetching the whole file once.
        return download(url, file_length=file_length, save_path=save_path, save_name=save_name, unzip=unzip)

    cookie_jar = http.cookiejar.MozillaCookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))
    with opener.open(url, timeout=TIMEOUT) as resp:
        if "text/html" not in resp.getheader("Content-Type", ""):
            # Actually a small file, without download confirmation.
            return download(url, file_length=file_length, save_path=save_path, save_name=save_name, unzip=unzip)
        page = resp.read().decode("UTF-8")
    cookie_jar.save("./.cookie")

    confirmed_url = _parse_confirmed_url(page)
    if confirmed_url is None:
        raise GDFileAccessLimited("The resource is temporarily unavailable due to file being overly accessed")

    if file_length is None:
        # Parse the file size from the returned page content.
        hack_idx_start = page.find("(") + 1
        hack_idx_end = page.find(")")
        file_size = page[hack_idx_start:hack_idx_end]

        # Parse file size as byte
        mapping = {"M": 2**20, "G": 2**30}
        for key, val in mapping.items():
            idx = file_size.find(key)
            if idx != -1:
                file_length = float(file_size[:idx]) * val
                break

    return download(
        confirmed_url,
        file_length=file_length,
        save_path=save_path,
        save_name=save_name,
        cookie_file="./.cookie",
        unzip=unzip,
    )
