"""
A job's media with an audio track. kmedia sometimes lists a file as a lesson's audio that has none: VFXwZMm1 in
unit 1jRIkhEj is an "audio/mpeg" that is a .jpg (heb_RAV_..._pic4.jpg), and the job failed with "could not
determine audio duration". With the unit's id (the job's `uid`) the unit's other files are tried: first its other
audio files, then its videos (the lightest first); the first one with audio is transcribed.
kmedia cannot find a file's unit by the file id, so without `uid` a bad file only fails early with a clear message.
"""
import json
import logging
import re
import urllib.parse
import urllib.request
from typing import Callable, Optional

from . import audio

log = logging.getLogger("ai-trns")

BACKEND = "https://kabbalahmedia.info/backend"
CDN = "https://cdn.kabbalahmedia.info"
CDN_HOST = "cdn.kabbalahmedia.info"
UID_RE = re.compile(r"^[A-Za-z0-9]{8}$")
TIMEOUT = 15
VIDEO_SIZES = ["nHD", "HD", "FHD"]


class NoAudio(RuntimeError):
    """Neither the job's media nor the unit's other files have an audio track"""


def file_id(url: str) -> Optional[str]:
    """https://cdn.kabbalahmedia.info/<file id> -> the file id; None for other URLs"""
    parsed = urllib.parse.urlparse(url)
    fid = parsed.path.strip("/")
    return fid if (parsed.hostname or "").lower() == CDN_HOST and UID_RE.match(fid) else None


def unit(uid: str, timeout: float = TIMEOUT) -> dict:
    """The kmedia content unit with its files; raises OSError / ValueError / LookupError"""
    url = f"{BACKEND}/content_units?id={urllib.parse.quote(uid)}&with_files=true"
    req = urllib.request.Request(url, headers={"User-Agent": "ai-trns"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        units = json.load(r).get("content_units") or []
    if not units:
        raise LookupError(f"no kmedia unit {uid}")
    return units[0]


def alternatives(content_unit: dict, lang: Optional[str], skip: set) -> list[dict]:
    """The unit's files to try instead, in order: audio, then video (lightest first), in the job's language
    (else the unit's original language); HLS and the files in `skip` left out"""
    langs = {lang} if lang and lang != "auto" else set()
    langs.add(content_unit.get("original_language") or "he")
    files = [f for f in content_unit.get("files") or [] if f.get("language") in langs and f.get("id") not in skip
             and not f.get("is_hls")]
    kind = lambda f: f.get("type") or (f.get("mimetype") or "").split("/")[0]
    audios = [f for f in files if kind(f) == "audio"]
    videos = sorted((f for f in files if kind(f) == "video"),
                    key=lambda f: VIDEO_SIZES.index(f["video_size"]) if f.get("video_size") in VIDEO_SIZES
                    else len(VIDEO_SIZES))
    return audios + videos


def playable(url: str, uid: Optional[str] = None, lang: Optional[str] = None,
             probe: Callable[[str], float] = None, fetch_unit: Callable[[str], dict] = unit) -> tuple[str, float]:
    """The URL to transcribe and its audio duration: `url` if it has audio, else the first of the unit's other files
    that has (with `uid`, for a kmedia CDN URL); raises NoAudio"""
    probe = probe or audio.audio_duration
    duration = probe(url)
    if duration > 0:
        return url, duration
    fid = file_id(url)
    if not uid or not fid:
        raise NoAudio(f"no audio in the media {url}" + ("" if uid else " (no kmedia unit id to try its other files)"))
    try:
        files = alternatives(fetch_unit(uid), lang, {fid})
    except Exception as e:
        raise NoAudio(f"no audio in the media {url}; kmedia unit {uid}: {e}") from None
    tried = []
    for f in files:
        other = f"{CDN}/{f['id']}"
        duration = probe(other)
        if duration > 0:
            log.warning("no audio in %s: transcribing %s (%s, %s) of unit %s instead", url, f.get("name"), f["id"],
                        f.get("type"), uid)
            return other, duration
        tried.append(f.get("name") or f["id"])
    raise NoAudio(f"no audio in the media {url} nor in the other files of unit {uid}"
                  + (f": {', '.join(tried)}" if tried else " (it has no other audio or video)"))
