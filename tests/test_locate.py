"""ai_trns.locate: kmedia names, sound and text matching, the engine with fakes, the /locate API"""
import numpy as np
import pytest

from ai_trns.locate import audiomatch, engine, kmedia, textmatch
from ai_trns.textdiff import Word
from tests.conftest import H, W

SR = audiomatch.SR


# --- kmedia names ---

def test_clip_name_against_kmedia_file_names():
    clip = "01_2025-03-02_lesson_bs-shamati-003-asaga-ruchanit_n1_p1_hd.mp4"
    assert kmedia.date_of(clip) == "2025-03-02"
    assert kmedia.tokens(clip) == ["2025", "03", "02", "lesson", "bs", "shamati", "003", "asaga", "ruchanit", "n1", "p1"]
    same = "heb_o_rav_2025-03-02_lesson_bs-shamati-003-asaga-ruchanit_n1_p1.mp3"
    other_part = "heb_o_norav_2025-03-02_lesson_bs-shamati-003-asaga-ruchanit_n2_p1.mp3"
    other = "heb_o_norav_2025-03-02_lesson_bs-tes-09-or-pnimi_n3_p1.mp3"
    assert kmedia.name_score(clip, same) == 1.0
    assert 1.0 > kmedia.name_score(clip, other_part) > kmedia.name_score(clip, other)
    assert kmedia.date_of("no date.mp4") is None


def test_link():
    assert kmedia.link("VMd94bh7", 1234.567, 1329.6) == \
        "https://kabbalahmedia.info/he/lessons/cu/VMd94bh7?sstart=20m35s&send=22m10s"
    assert kmedia.link("abcdefgh", 3725, None, "ru").endswith("/ru/lessons/cu/abcdefgh?sstart=1h2m5s")


def unit(uid, name, lang="he", kind="audio"):
    return {"id": uid, "name": uid, "content_type": "LESSON_PART", "original_language": "he",
            "files": [{"id": uid + "F", "name": name, "language": lang, "type": kind, "duration": 60}]}


def test_candidates_best_named_first():
    units = [unit("u1aaaaaa", "heb_o_norav_2025-03-02_lesson_bs-tes-09_n3_p1.mp3"),
             unit("u2aaaaaa", "heb_o_rav_2025-03-02_lesson_bs-shamati-003_n1_p1.mp3"),
             {"id": "u3aaaaaa", "files": []}]
    out = kmedia.candidates("2025-03-02", "he", "01_2025-03-02_lesson_bs-shamati-003_n1_p1.mp4",
                            fetch=lambda date: units)
    assert [c["uid"] for c in out] == ["u2aaaaaa", "u1aaaaaa"]   # u3 has no media
    assert out[0]["url"] == "https://cdn.kabbalahmedia.info/u2aaaaaaF" and out[0]["name_score"] == 1.0
    # no name: kmedia's order
    assert [c["uid"] for c in kmedia.candidates("2025-03-02", fetch=lambda d: units)] == ["u1aaaaaa", "u2aaaaaa"]
    only = kmedia.candidates(None, uid="u2aaaaaa", fetch_unit=lambda uid: units[1])
    assert [c["uid"] for c in only] == ["u2aaaaaa"]


# --- sound ---

def speech_like(seconds: float, seed: int) -> np.ndarray:
    """Noise shaped by a syllable-rate envelope and changing colour: band energies that vary like speech"""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    noise = rng.standard_normal(n)
    out = np.zeros(n)
    block = SR // 8
    for s in range(0, n, block):
        k = rng.integers(2, 40)
        piece = np.convolve(noise[s:s + block], np.ones(k) / k, mode="same")
        out[s:s + block] = piece * rng.uniform(0.05, 1.0)
    return (out / np.abs(out).max() * 0.5).astype(np.float32)


def test_sound_is_found_to_the_sample():
    record = speech_like(120, 1)
    start = 47 * SR + 123
    clip = record[start:start + 50 * SR] * 0.6 + np.random.default_rng(2).normal(0, 0.003, 50 * SR)
    m = audiomatch.locate(clip.astype(np.float32), record)
    assert m.fine and m.score > 0.8 and m.tail_score > 0.8
    assert m.start_s == round(start / SR, 3) and m.end_s == round((start + 50 * SR) / SR, 3)


def test_other_sound_is_not_a_match():
    m = audiomatch.locate(speech_like(30, 3), speech_like(120, 4))
    assert m.score < audiomatch.MIN_SCORE
    assert audiomatch.locate(speech_like(30, 3), speech_like(10, 4)) is None   # longer than the record


# --- text ---

def heard(tokens, step=0.5):
    return [Word(t, i * step, i * step + 0.4) for i, t in enumerate(tokens)]


def transcript(n=3000, seed=5):
    rng = np.random.default_rng(seed)
    vocab = [f"מילה{i}" for i in range(400)] + ["של", "את", "הוא"] * 60
    return [vocab[i] for i in rng.integers(0, len(vocab), n)]


def test_text_exact_and_fuzzy():
    t = transcript()
    words = heard(t)
    q = t[1000:1040]
    best = textmatch.find(" ".join(q), words)
    assert (best["found"], best["first_word"], best["last_word"], best["score"]) == ("exact", 1000, 1039, 1.0)
    assert best["start_s"] == 500.0 and best["end_s"] == 1039 * 0.5 + 0.4
    changed = list(q)
    changed[3] = "אחרת"
    del changed[10]
    changed.insert(20, "נוספת")
    fuzzy = textmatch.find("  ".join(changed) + " ,", words)
    assert fuzzy["found"] == "fuzzy" and fuzzy["first_word"] == 1000 and fuzzy["last_word"] == 1039
    assert fuzzy["score"] > 0.9
    assert {"removed", "added", "changed"} <= set(fuzzy["diff"])
    assert textmatch.find("לא קיים בכלל", words) is None


def test_text_of_two_places_the_whole_one_wins():
    # the quote is read whole at 2000 and only its first half is said again at 500
    t = transcript()
    q = t[2000:2040]
    t[500:520] = q[:20]
    best = textmatch.find(" ".join(q), heard(t))
    assert best["first_word"] == 2000


def test_equal_shares_the_length_decides():
    places = [{"score": 0.9, "first_word": 0, "last_word": 80}, {"score": 0.88, "first_word": 200, "last_word": 239}]
    assert textmatch.best_first(places, 40)[0]["first_word"] == 200
    places[1]["score"] = 0.7
    assert textmatch.best_first(places, 40)[0]["first_word"] == 0


# --- engine ---

def cand(uid, score=0.0):
    return {"uid": uid, "unit_name": uid, "content_type": "LESSON_PART", "file_id": uid + "F",
            "file_name": uid + ".mp3", "url": f"https://cdn/{uid}F", "duration_s": 120, "name_score": score}


def means(sounds=None, transcripts=None, clip_words=None, cands=None):
    calls = {"transcript": []}

    def transcript_of(c, lang):
        calls["transcript"].append(c["uid"])
        return {"words": [{"word": w.text, "start_s": w.start, "end_s": w.end} for w in transcripts[c["uid"]]]}

    m = engine.Means(
        pcm=lambda src: sounds[src], transcript=transcript_of,
        transcribe_pcm=(lambda pcm, lang: {"words": clip_words}) if clip_words is not None else None,
        progress=lambda stage, p: None, cancelled=lambda: False,
        candidates=lambda date, lang, clip_name=None, uid=None: cands)
    return m, calls


def test_clip_found_by_sound_in_the_second_lesson():
    rec_a, rec_b = speech_like(90, 10), speech_like(120, 11)
    clip = rec_b[30 * SR:50 * SR]
    m, calls = means(sounds={"clip": clip, "https://cdn/aaaaaaaaF": rec_a, "https://cdn/bbbbbbbbF": rec_b},
                     cands=[cand("aaaaaaaa", 1.0), cand("bbbbbbbb", 0.5)])
    doc = engine.run_clip({"mode": "clip", "lang": "he", "name": "01_2025-03-02_x.mp4"}, "clip", m)
    assert doc["found"] and doc["match"]["uid"] == "bbbbbbbb" and doc["match"]["method"] == "audio"
    assert doc["match"]["start_s"] == 30.0 and doc["match"]["end_s"] == 50.0
    assert doc["match"]["link"].endswith("cu/bbbbbbbb?sstart=30s&send=50s")
    assert doc["candidates"][0]["audio"]["score"] < audiomatch.MIN_SCORE
    assert doc["duration_s"] == 20.0 and calls["transcript"] == []
    assert doc["query"]["date"] is None and doc["mode"] == "clip"


def test_clip_found_by_text_when_no_sound_matches():
    t = transcript()
    m, calls = means(sounds={"clip": speech_like(20, 20), "https://cdn/aaaaaaaaF": speech_like(60, 21)},
                     transcripts={"aaaaaaaa": heard(t)},
                     clip_words=[{"word": w, "start_s": 0, "end_s": 0} for w in t[300:330]],
                     cands=[cand("aaaaaaaa")])
    doc = engine.run_clip({"mode": "clip", "lang": "he", "date": "2025-03-02"}, "clip", m)
    assert doc["found"] and doc["match"]["method"] == "text" and doc["match"]["start_s"] == 150.0
    assert doc["candidates"][0]["text"]["score"] == 1.0


def test_clip_without_model_and_without_sound_match():
    m, _ = means(sounds={"clip": speech_like(20, 20), "https://cdn/aaaaaaaaF": speech_like(60, 21)},
                 cands=[cand("aaaaaaaa")])
    doc = engine.run_clip({"mode": "clip", "lang": "he", "date": "2025-03-02"}, "clip", m)
    assert not doc["found"] and doc["match"] is None


def test_text_stops_at_a_good_match_and_reports_failures():
    t1, t2 = transcript(seed=1), transcript(seed=2)
    transcripts = {"aaaaaaaa": heard(t1), "cccccccc": heard(t2)}
    m, calls = means(transcripts=transcripts, cands=[cand("bbbbbbbb"), cand("aaaaaaaa"), cand("cccccccc")])
    doc = engine.run_text({"mode": "text", "lang": "he", "date": "2025-03-02"}, " ".join(t1[100:150]), m)
    assert doc["match"]["uid"] == "aaaaaaaa" and doc["match"]["found"] == "exact"
    assert calls["transcript"] == ["bbbbbbbb", "aaaaaaaa"]          # cccccccc not transcribed
    assert "error" in doc["candidates"][0]                           # bbbbbbbb: no transcript (KeyError)


def test_no_date():
    m, _ = means(sounds={"clip": speech_like(5, 1)}, cands=[])
    doc = engine.run_clip({"mode": "clip", "lang": "he", "name": "clip.mp4"}, "clip", m)
    assert not doc["found"] and "no date" in doc["error"]


# --- API ---

def locate_doc():
    return {"version": 1, "kind": "locate", "mode": "text", "query": {}, "duration_s": 0.0, "words": [],
            "found": True, "candidates": [],
            "match": {"uid": "VMd94bh7", "start_s": 1.5, "end_s": 9.0, "method": "text", "score": 0.9}}


def test_text_job_has_no_media_and_goes_through_a_worker(client):
    r = client.post("/locate/text", headers=H, data={"text": "שלום עולם", "date": "2025-03-02"})
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["params"]["kind"] == "locate" and job["params"]["mode"] == "text"
    leased = client.post("/worker/lease", headers=W, json={"worker": "w1", "langs": ["he"]}).json()
    assert leased["id"] == job["id"] and leased["source"] == {}
    text = client.get(f"/worker/jobs/{job['id']}/files/text.txt", headers=W, params={"worker": "w1"})
    assert text.content.decode() == "שלום עולם"
    r = client.put(f"/worker/jobs/{job['id']}/result", headers=W, params={"worker": "w1"}, json=locate_doc())
    assert r.status_code == 200, r.text
    done = client.get(f"/jobs/{job['id']}", headers=H).json()
    assert done["status"] == "done" and done["stats"]["found"] is True and done["stats"]["uid"] == "VMd94bh7"
    result = client.get(f"/jobs/{job['id']}/result", headers=H)
    assert result.json()["match"]["start_s"] == 1.5
    assert result.headers["X-Locate-Start-S"] == "1.5"


def test_a_words_document_is_not_a_locate_result(client):
    from tests.conftest import words_doc
    job = client.post("/locate/text", headers=H, data={"text": "x", "uid": "VMd94bh7"}).json()
    client.post("/worker/lease", headers=W, json={"worker": "w1", "langs": ["he"]})
    r = client.put(f"/worker/jobs/{job['id']}/result", headers=W, params={"worker": "w1"}, json=words_doc())
    assert r.status_code == 422


def test_clip_job(client, audio_file):
    with open(audio_file, "rb") as f:
        r = client.post("/locate/clip", headers=H,
                        files={"file": ("01_2025-03-02_lesson_x_n1_p1.mp4", f, "video/mp4")})
    assert r.status_code == 202, r.text
    params = r.json()["params"]
    assert params["name"] == "01_2025-03-02_lesson_x_n1_p1.mp4" and params["date"] is None
    leased = client.post("/worker/lease", headers=W, json={"worker": "w1", "langs": ["he"]}).json()
    assert "upload" in leased["source"]


@pytest.mark.parametrize("data, error", [
    ({"text": "x"}, "date"), ({"text": "x", "date": "2.3.2025"}, "YYYY-MM-DD"),
    ({"text": "x", "uid": "bad"}, "uid"), ({"text": "  ", "date": "2025-03-02"}, "text")])
def test_bad_queries(client, data, error):
    r = client.post("/locate/text", headers=H, data=data)
    assert r.status_code == 422 and error in r.text


def test_clip_needs_a_date_from_somewhere(client, audio_file):
    with open(audio_file, "rb") as f:
        r = client.post("/locate/clip", headers=H, files={"file": ("clip.mp4", f, "video/mp4")})
    assert r.status_code == 422 and "date" in r.text


# --- the real worker loop ---

from tests.test_worker import server, worker  # noqa: E402,F401  (fixtures)


def test_text_job_through_the_worker(server, worker, monkeypatch):
    import time
    import httpx
    from ai_trns.worker import __main__ as w
    t = transcript()
    monkeypatch.setattr(engine, "_candidates", lambda params, means, name: ([cand("aaaaaaaa")], None))
    monkeypatch.setattr(w, "lesson_transcript", lambda models, c, lang, beat: {
        "words": [{"word": x.text, "start_s": x.start, "end_s": x.end} for x in heard(t)]})
    r = httpx.post(f"{server}/locate/text", headers=H, data={"text": " ".join(t[10:40]), "date": "2025-03-02"})
    assert r.status_code == 202, r.text
    job_id = r.json()["id"]
    for _ in range(100):
        job = httpx.get(f"{server}/jobs/{job_id}", headers=H).json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert job["status"] == "done", job
    doc = httpx.get(f"{server}/jobs/{job_id}/result", headers=H).json()
    assert doc["match"]["uid"] == "aaaaaaaa" and doc["match"]["start_s"] == 5.0
