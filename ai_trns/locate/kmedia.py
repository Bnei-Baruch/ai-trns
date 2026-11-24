"""
The lessons of a date in kmedia and the media file of each; a clip's file name against their file names.

kmedia file names: <lang>_o_<rav|norav>_<date>_<type>_<title>_<n1>_<p1>.mp3; a clip cut from a lesson is named
like it: [<index>_]<date>_<type>_<title>_<n1>_<p1>[_hd].mp4. name_score compares the parts after the speaker.
"""
import json
import os
import re
import urllib.parse
import urllib.request
from typing import Optional

from .. import media

BACKEND = media.BACKEND
CDN = media.CDN
SITE = "https://kabbalahmedia.info"
TIMEOUT = 15
LESSON_TYPES = ("LESSON_PART",)
DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
# what a file name has before the date: "heb_o_rav_", "01_"; after the title: quality / format marks
_PREFIX_RE = re.compile(r"^.*?(?=\d{4}-\d{2}-\d{2})")
_NOISE = {"hd", "nhd", "fhd", "sd", "mp4", "mp3", "m4a", "wav", "final", "v1", "v2", "v3"}


def date_of(name: str) -> Optional[str]:
    """The first YYYY-MM-DD in a file name"""
    m = DATE_RE.search(name or "")
    return m.group(1) if m else None


def tokens(name: str) -> list[str]:
    """A file name -> its parts from the date on, without the extension and quality marks"""
    stem = os.path.splitext(os.path.basename(name or ""))[0].lower()
    stem = _PREFIX_RE.sub("", stem, count=1)
    return [t for t in re.split(r"[_\-\s.]+", stem) if t and t not in _NOISE]


def name_score(clip_name: str, file_name: str) -> float:
    """0..1: how much of the two names' parts are the same (1: the same lesson name)"""
    a, b = tokens(clip_name), tokens(file_name)
    if not a or not b:
        return 0.0
    common = sum(min(a.count(t), b.count(t)) for t in set(a))
    return round(2 * common / (len(a) + len(b)), 3)


def _json(url: str, timeout: float):
    req = urllib.request.Request(url, headers={"User-Agent": "ai-trns"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def units_on(date: str, types=LESSON_TYPES, timeout: float = TIMEOUT) -> list[dict]:
    """The content units filmed on that date (YYYY-MM-DD), with their files"""
    query = [("start_date", date), ("end_date", date), ("with_files", "true"), ("page_size", "100")]
    query += [("content_type", t) for t in types]
    return _json(f"{BACKEND}/content_units?{urllib.parse.urlencode(query)}", timeout).get("content_units") or []


def media_file(unit: dict, lang: str) -> Optional[dict]:
    """The unit's file to take the sound from: its audio in the language, else its lightest video"""
    files = media.alternatives(unit, lang, set())
    return files[0] if files else None


def link(uid: str, start: float, end: Optional[float], lang: str = "he") -> str:
    """The unit's page on kabbalahmedia.info, playing from start to end"""
    def hms(t: float) -> str:
        t = int(round(t))
        h, m, s = t // 3600, t % 3600 // 60, t % 60
        return (f"{h}h" if h else "") + (f"{m}m" if h or m else "") + f"{s}s"
    query = {"sstart": hms(start)}
    if end is not None:
        query["send"] = hms(end)
    return f"{SITE}/{lang}/lessons/cu/{uid}?{urllib.parse.urlencode(query)}"


def candidates(date: str, lang: str = "he", clip_name: Optional[str] = None, uid: Optional[str] = None,
               fetch=units_on, fetch_unit=media.unit) -> list[dict]:
    """The media to look in: [{"uid", "unit_name", "content_type", "file_id", "file_name", "url", "duration_s",
    "name_score"}], the best named first (then kmedia's order). uid: only that unit (any type, any date)"""
    units = [fetch_unit(uid)] if uid else fetch(date)
    out = []
    for u in units:
        f = media_file(u, lang)
        if not f:
            continue
        out.append({"uid": u["id"], "unit_name": u.get("name") or "", "content_type": u.get("content_type"),
                    "file_id": f["id"], "file_name": f.get("name") or "", "url": f"{CDN}/{f['id']}",
                    "duration_s": f.get("duration") or u.get("duration"),
                    "name_score": name_score(clip_name, f.get("name") or "") if clip_name else 0.0})
    order = {c["uid"]: i for i, c in enumerate(out)}
    out.sort(key=lambda c: (-c["name_score"], order[c["uid"]]))
    return out
