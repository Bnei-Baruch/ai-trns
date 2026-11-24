"""
/locate: where a clip or a quoted text is in a kmedia lesson (ai_trns.locate). A job of kind "locate", run by a
transcribe worker of the job's language; its result: GET /jobs/{id}/result (JSON, ai_trns.locate.engine).
"""
import os
import re
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from .. import media
from ..locate import kmedia
from . import results
from .auth import Principal, principal
from .submit import create_job, job_view

router = APIRouter(prefix="/locate", tags=["locate"])

Lang = Literal["he", "en", "ru"]
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MAX_TEXT_CHARS = 200_000


def _query(date: Optional[str], uid: Optional[str], name: Optional[str] = None) -> dict:
    date, uid = (date or "").strip() or None, (uid or "").strip() or None
    if date and not DATE_RE.match(date):
        raise HTTPException(422, "date: YYYY-MM-DD")
    if uid and not media.UID_RE.match(uid):
        raise HTTPException(422, "uid: a kmedia content unit id (8 letters and digits)")
    if not (date or uid or kmedia.date_of(name or "")):
        raise HTTPException(422, "give `date` (YYYY-MM-DD), `uid`, or a clip file name with the date in it")
    return {"date": date, "uid": uid}


def _job(request: Request, who: Principal, params: dict, file, url, inputs=None, media_needed=True):
    store = request.app.state.store
    params = {"kind": "locate", "formats": ["json"], "profile": None, "fix_rtl": False, **params}
    return job_view(store, store.get(create_job(store, who, params, file, url, inputs, media_needed=media_needed)))


# POST /locate/clip  multipart: file=<the clip> or url=<its media URL>, name (the clip's file name; default: the
#   uploaded file's), date (YYYY-MM-DD; default: from the name), uid (only this kmedia unit), lang (default he)
# -> 202 + job. The lessons of the date are tried, the one whose file name is nearest to the clip's first: the
# clip's sound against theirs, then (no lesson sounds the same) its words against their transcripts.
@router.post("/clip", status_code=202)
def locate_clip(request: Request, who: Principal = Depends(principal), file: Optional[UploadFile] = File(None),
                url: Optional[str] = Form(None), name: Optional[str] = Form(None), date: Optional[str] = Form(None),
                uid: Optional[str] = Form(None), lang: Lang = Form("he")):
    name = (name or "").strip() or (os.path.basename(file.filename or "") if file else "") or \
        os.path.basename((url or "").split("?")[0])
    params = {"mode": "clip", "lang": lang, "name": name or None, **_query(date, uid, name)}
    return _job(request, who, params, file, url)


# POST /locate/text  multipart: text=<str>, date (YYYY-MM-DD) or uid (only this kmedia unit), lang (default he)
# -> 202 + job. The text is looked for in the transcripts of that date's lessons (kept by file id: a date asked
# again is not transcribed again); the result has the place and the diff of the text against what was said.
@router.post("/text", status_code=202)
def locate_text(request: Request, who: Principal = Depends(principal), text: str = Form(...),
                date: Optional[str] = Form(None), uid: Optional[str] = Form(None), lang: Lang = Form("he")):
    if not text.strip():
        raise HTTPException(422, "Provide text")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(413, f"text is longer than {MAX_TEXT_CHARS} characters")
    params = {"mode": "text", "lang": lang, **_query(date, uid)}
    return _job(request, who, params, None, None, {results.TEXT: text.encode("utf-8")}, media_needed=False)
