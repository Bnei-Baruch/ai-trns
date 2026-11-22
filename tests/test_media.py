"""A job's media with audio: the unit's other files when kmedia lists a file without audio (ai_trns.media)"""
import subprocess

import pytest

from ai_trns import audio, media

CDN = "https://cdn.kabbalahmedia.info"
# unit 1jRIkhEj as kmedia lists it (2026-11-22): VFXwZMm1 is "audio/mpeg" but a .jpg
UNIT = {"id": "1jRIkhEj", "original_language": "he", "files": [
    {"id": "ItYiERiU", "name": "pic2.jpg", "type": "image", "language": "he", "mimetype": "image/jpeg"},
    {"id": "VFXwZMm1", "name": "pic4.jpg", "type": "audio", "language": "he", "mimetype": "audio/mpeg"},
    {"id": "VUS6YEUg", "name": "eng.mp3", "type": "audio", "language": "en", "mimetype": "audio/mpeg"},
    {"id": "NbLq4cdi", "name": "heb.mp3", "type": "audio", "language": "he", "mimetype": "audio/mpeg"},
    {"id": "u5YC6xKE", "name": "heb_hd.mp4", "type": "video", "language": "he", "mimetype": "video/mp4",
     "video_size": "HD"},
    {"id": "XUHEp3oO", "name": "heb.mp4", "type": "video", "language": "he", "mimetype": "video/mp4",
     "video_size": "nHD"},
    {"id": "hlsHLSxx", "name": "heb.m3u8", "type": "video", "language": "he", "is_hls": True},
]}


def probe_of(good):
    tried = []

    def probe(url):
        tried.append(url.rsplit("/", 1)[1])
        return 60.0 if url.rsplit("/", 1)[1] in good else 0.0
    return probe, tried


def test_a_file_with_audio_is_kept():
    probe, tried = probe_of({"VFXwZMm1"})
    assert media.playable(f"{CDN}/VFXwZMm1", "1jRIkhEj", "he", probe, lambda uid: 1 / 0) == (f"{CDN}/VFXwZMm1", 60.0)
    assert tried == ["VFXwZMm1"]


def test_another_audio_of_the_unit_then_its_lightest_video():
    probe, tried = probe_of({"NbLq4cdi"})
    assert media.playable(f"{CDN}/VFXwZMm1", "1jRIkhEj", "he", probe, lambda uid: UNIT)[0] == f"{CDN}/NbLq4cdi"
    assert tried == ["VFXwZMm1", "NbLq4cdi"]
    probe, tried = probe_of({"u5YC6xKE"})
    assert media.playable(f"{CDN}/VFXwZMm1", "1jRIkhEj", "he", probe, lambda uid: UNIT)[0] == f"{CDN}/u5YC6xKE"
    # other languages, images, HLS: not tried
    assert tried == ["VFXwZMm1", "NbLq4cdi", "XUHEp3oO", "u5YC6xKE"]


def test_no_audio_anywhere_says_what_was_tried():
    probe, _ = probe_of(set())
    with pytest.raises(media.NoAudio, match="heb.mp3, heb.mp4, heb_hd.mp4"):
        media.playable(f"{CDN}/VFXwZMm1", "1jRIkhEj", "he", probe, lambda uid: UNIT)
    # no unit id, another host: nothing else to try
    with pytest.raises(media.NoAudio, match="no kmedia unit id"):
        media.playable(f"{CDN}/VFXwZMm1", None, "he", probe, lambda uid: UNIT)
    with pytest.raises(media.NoAudio, match="no audio in the media https://cdn.example.org/a.mp3$"):
        media.playable("https://cdn.example.org/a.mp3", "1jRIkhEj", "he", probe, lambda uid: UNIT)

    def down(uid):
        raise OSError("kmedia is down")
    with pytest.raises(media.NoAudio, match="kmedia is down"):
        media.playable(f"{CDN}/VFXwZMm1", "1jRIkhEj", "he", probe, down)


def test_file_id():
    assert media.file_id(f"{CDN}/VFXwZMm1") == "VFXwZMm1"
    assert media.file_id("https://cdn.example.org/VFXwZMm1") is None
    assert media.file_id(f"{CDN}/a/b.mp3") is None


def test_audio_duration_of_an_image_is_zero(tmp_path, audio_file):
    image = tmp_path / "pic.jpg"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=32x32", "-frames:v", "1",
                    "-y", str(image)], check=True)
    assert audio.audio_duration(str(image)) == 0.0
    assert audio.audio_duration(str(tmp_path / "missing.mp3")) == 0.0
    assert audio.audio_duration(str(audio_file)) == pytest.approx(4.0, abs=0.1)


def test_a_job_keeps_its_unit_id(client):
    from tests.conftest import H
    assert client.post("/jobs", headers=H, data={"url": "https://cdn.example.org/a.mp3", "uid": "bad"}).status_code \
        == 422
    r = client.post("/jobs", headers=H, data={"url": "https://cdn.example.org/a.mp3", "uid": "1jRIkhEj"})
    assert r.status_code == 202 and r.json()["params"]["uid"] == "1jRIkhEj"
