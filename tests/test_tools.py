"""/diarize (moved from stt-api) as jobs: created by clients, done by workers, rendered here"""

from tests.conftest import H, W, words_doc

SRT = "1\n00:00:00,000 --> 00:00:02,000\nשלום עולם טוב\n\n2\n00:00:03,000 --> 00:00:04,000\nמה שלומכם\n"


def finish(client, job_id, doc, engines=("transcribe",)):
    job = client.post("/worker/lease", headers=W, json={"worker": "w1", "langs": ["he"], "engines": list(engines)}).json()
    assert job["id"] == job_id
    r = client.put(f"/worker/jobs/{job_id}/result", headers=W, params={"worker": "w1"}, json=doc)
    assert r.status_code == 200, r.text
    return job


def diarize_doc(**stats):
    words = [("שלום", 0.1, 0.5, "Rav", 0), ("עולם", 0.6, 1.0, "Rav", 0), ("טוב", 1.2, 1.9, "SPEAKER_00", 0),
             ("מה", 3.1, 3.4, "SPEAKER_00", 1), ("שלומכם", 3.5, 3.9, "SPEAKER_00", 1)]
    return {"version": 1, "kind": "diarize", "duration_s": 4.0, "language": "he", "model": "fake",
            "words": [{"word": w, "start": s, "end": e, "speaker": sp, "cue": c} for w, s, e, sp, c in words],
            "stats": {"speakers": 2, "named": 1, "mixed_cues": 1, "vad_fallback_cues": 0, **stats}}


def test_diarize_job_goes_to_a_diarize_worker(client, audio_file, api_config):
    with open(audio_file, "rb") as f:
        r = client.post("/diarize/srt", headers=H, data={"sample_names": ["Guest"], "max_speakers": "4"},
                        files=[("audio", ("in.mp3", f)), ("srt", ("a.srt", SRT.encode())),
                               ("samples", ("guest.MP3", b"voice"))])
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["params"]["samples"] == [{"name": "Guest", "file": "sample0.mp3"}]
    assert job["params"]["speakers"] == {"max_speakers": 4}

    # a transcription-only worker doesn't get it
    assert client.post("/worker/lease", headers=W, json={"worker": "w0", "langs": ["he"]}).status_code == 204
    leased = client.post("/worker/lease", headers=W, json={"worker": "w1", "langs": [], "engines": ["diarize"]}).json()
    assert leased["id"] == job["id"]
    files = f"/worker/jobs/{job['id']}/files"
    cues = client.get(f"{files}/cues.json", headers=W, params={"worker": "w1"}).json()
    assert cues[1] == {"start": 3.0, "end": 4.0, "text": "מה שלומכם"}
    assert client.get(f"{files}/sample0.mp3", headers=W, params={"worker": "w1"}).content == b"voice"
    assert client.get(f"{files}/upload", headers=W, params={"worker": "w1"}).status_code == 404
    assert client.get(f"{files}/sample0.mp3", headers=W, params={"worker": "w2"}).status_code == 409

    r = client.put(f"/worker/jobs/{job['id']}/result", headers=W, params={"worker": "w1"}, json=diarize_doc())
    assert r.status_code == 200, r.text
    result = client.get(f"/jobs/{job['id']}/result", headers=H)
    assert result.text == ("1\n00:00:00,000 --> 00:00:01,000\nהרב: שלום עולם\n\n"
                           "2\n00:00:01,200 --> 00:00:02,000\nתלמיד: טוב\n\n"
                           "3\n00:00:03,000 --> 00:00:04,000\nתלמיד: מה שלומכם\n")
    assert (result.headers["x-diarize-speakers"], result.headers["x-diarize-split-cues"]) == ("2", "1")
    words = client.get(f"/jobs/{job['id']}/result?format=json", headers=H).json()
    srt = client.post("/diarize/words/srt", headers=H, json={**words, "pad": False})
    assert srt.text == "1\n00:00:00,100 --> 00:00:03,900\nהרב: שלום עולם\nתלמיד: טוב מה שלומכם\n"


def test_diarize_input_errors_and_a_bad_document(client, audio_file):
    url = {"url": "https://cdn.example.org/a.mp3"}
    assert client.post("/diarize/words", headers=H, data=url, files={"srt": ("a.srt", b"junk")}).status_code == 400
    r = client.post("/diarize/words", headers=H, data={**url, "sample_names": ["A", "B"]},
                    files=[("srt", ("a.srt", SRT.encode())), ("samples", ("a.wav", b"x"))])
    assert r.status_code == 400
    assert client.post("/diarize/words/srt", headers=H, json={"words": []}).status_code == 400

    job_id = client.post("/diarize/words", headers=H, data=url, files={"srt": ("a.srt", SRT.encode())}).json()["id"]
    client.post("/worker/lease", headers=W, json={"worker": "w1", "langs": [], "engines": ["diarize"]})
    r = client.put(f"/worker/jobs/{job_id}/result", headers=W, params={"worker": "w1"}, json=words_doc())
    assert r.status_code == 422
    assert client.get(f"/jobs/{job_id}", headers=H).json()["status"] == "error"
