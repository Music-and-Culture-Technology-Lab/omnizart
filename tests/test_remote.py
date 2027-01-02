import hashlib
import http.server
import threading

import pytest

from omnizart import remote


CONTENT = bytes(range(256)) * 2000
SHA256 = hashlib.sha256(CONTENT).hexdigest()


class FileServer:
    """Serve one planned response for each request: 'good', 'corrupted', 'cut' or 'error'.

    The last one is repeated when there are more requests than planned.
    """
    def __init__(self):
        self.plan = ["good"]
        self.requests = 0
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # pylint: disable=C0103
                kind = outer.plan[min(outer.requests, len(outer.plan) - 1)]
                outer.requests += 1
                if kind == "error":
                    self.send_error(500)
                    return
                body = CONTENT[::-1] if kind == "corrupted" else CONTENT
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body[:len(body) // 3] if kind == "cut" else body)

            def log_message(self, *args):  # pylint: disable=W0221
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/file"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def server():
    file_server = FileServer()
    yield file_server
    file_server.close()


def _names(path):
    return sorted(item.name for item in path.iterdir())


def test_download(server, tmp_path):
    out_path, _ = remote.download(server.url, save_path=str(tmp_path), save_name="out", sha256=SHA256)
    assert out_path == str(tmp_path / "out")
    assert (tmp_path / "out").read_bytes() == CONTENT
    assert _names(tmp_path) == ["out"]
    assert server.requests == 1


@pytest.mark.parametrize("failure", ["corrupted", "cut", "error"])
def test_download_retries_after_failure(server, tmp_path, failure):
    server.plan = [failure, failure, "good"]
    remote.download(server.url, save_path=str(tmp_path), save_name="out", sha256=SHA256)
    assert (tmp_path / "out").read_bytes() == CONTENT
    assert _names(tmp_path) == ["out"]
    assert server.requests == 3


@pytest.mark.parametrize("failure", ["corrupted", "cut", "error"])
def test_download_gives_up_and_removes_partial_file(server, tmp_path, failure):
    server.plan = [failure]
    with pytest.raises(remote.DownloadError):
        remote.download(server.url, save_path=str(tmp_path), save_name="out", sha256=SHA256)
    assert _names(tmp_path) == []
    assert server.requests == 3


def test_failed_download_keeps_existing_file(server, tmp_path):
    (tmp_path / "out").write_bytes(b"existing")
    server.plan = ["cut"]
    with pytest.raises(remote.DownloadError):
        remote.download(server.url, save_path=str(tmp_path), save_name="out")
    assert (tmp_path / "out").read_bytes() == b"existing"
    assert _names(tmp_path) == ["out"]


def test_interrupted_download_removes_partial_file(server, tmp_path, mocker):
    mocker.patch("omnizart.remote.sha256sum", side_effect=KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        remote.download(server.url, save_path=str(tmp_path), save_name="out", sha256=SHA256)
    assert _names(tmp_path) == []
    assert server.requests == 1


def test_non_google_drive_file_is_fetched_once(server, tmp_path):
    remote.download_large_file_from_google_drive(server.url, save_path=str(tmp_path), save_name="out")
    assert (tmp_path / "out").read_bytes() == CONTENT
    assert server.requests == 1


def test_google_drive_warning_page():
    page = """
    <html><head><title>Google Drive - Virus scan warning</title></head><body>
    <form id="download-form" action="https://drive.usercontent.google.com/download" method="get">
    <input type="submit" id="uc-download-link" value="Download anyway"/>
    <input type="hidden" name="id" value="some_id"><input type="hidden" name="export" value="download">
    <input type="hidden" name="confirm" value="t"><input type="hidden" name="uuid" value="12-ab"></form></body></html>
    """
    expected = "https://drive.usercontent.google.com/download?id=some_id&export=download&confirm=t&uuid=12-ab"
    assert remote._parse_confirmed_url(page) == expected
    assert remote._parse_confirmed_url("<html><body>Too many users have viewed this file</body></html>") is None
