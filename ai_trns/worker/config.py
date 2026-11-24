import os
import socket


def _list(name: str) -> list:
    return [x.strip() for x in os.environ.get(name, "").split(",") if x.strip()]


API_URL = os.environ.get("AI_TRNS_API_URL", "http://127.0.0.1:8766").rstrip("/")
WORKER_KEY = os.environ.get("AI_TRNS_WORKER_KEY", "")
WORKER_ID = os.environ.get("AI_TRNS_WORKER_ID", f"{socket.gethostname()}-{os.getpid()}")

MODELS_DIR = os.environ.get("AI_TRNS_MODELS_DIR", "./models")
# Engines this worker runs: transcribe (faster-whisper), diarize (pyannote + MMS, requirements-diarize.txt),
# live (faster-whisper on a stream, ai_trns.live: always the model here, even with AI_TRNS_STT_URL).
# A live job holds its worker for the whole stream: give live its own worker
ENGINES = _list("AI_TRNS_WORKER_ENGINES") or ["transcribe"]
# diarize: built-in voice samples, <dir>/<Name>/*.mp3 (or <dir>/<Name>.mp3); the pyannote pipeline and
# a HuggingFace token with its license accepted
SPEAKERS_DIR = os.environ.get("AI_TRNS_SPEAKERS_DIR") or os.path.join(MODELS_DIR, "speakers")
DIARIZE_PIPELINE = os.environ.get("AI_TRNS_DIARIZE_PIPELINE", "pyannote/speaker-diarization-community-1")
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
# A voice sample names, besides its best cluster, every other cluster this similar to it (one voice split by
# pyannote into several clusters); unset = one cluster per speaker (ai_trns.diarize.mapping.match_samples)
DIARIZE_EXTRA_THRESHOLD = float(os.environ["AI_TRNS_DIARIZE_EXTRA_THRESHOLD"]) \
    if os.environ.get("AI_TRNS_DIARIZE_EXTRA_THRESHOLD", "").strip() else None
# pyannote's segmentation step as a share of its window; unset = the pipeline's own (0.1). 0.2 halves pyannote's
# time (ai_trns.diarize.engine.Diarizer._set_step; measured in TASK-speakers-paragraphs.md)
DIARIZE_STEP = float(os.environ["AI_TRNS_DIARIZE_STEP"]) if os.environ.get("AI_TRNS_DIARIZE_STEP", "").strip() else None
# diarize jobs asked for paragraphs: the paragraphing service (ai_trns.paragraphs.service, mdb-lora on `stt`)
# and its key; unset = speaker turns only
PARAGRAPHS_URL = os.environ.get("AI_TRNS_PARAGRAPHS_URL", "").rstrip("/")
PARAGRAPHS_KEY = os.environ.get("AI_TRNS_PARAGRAPHS_KEY", "")
# A model paragraph start closer than this many words to the one before it (or to its turn's start) is dropped:
# on ASR text the model splits ~2x more often than the editors (TASK-paragraphs.md); 0 = every start kept
PARAGRAPHS_MIN_WORDS = int(os.environ.get("AI_TRNS_PARAGRAPHS_MIN_WORDS", "0") or 0)
# Of two starts closer than that, keep the one after the longer pause, not the earlier one. Off until measured
# (scripts/paragraphs_eval/methods.py, adapter with "pause": true)
PARAGRAPHS_BY_PAUSE = os.environ.get("AI_TRNS_PARAGRAPHS_BY_PAUSE", "0").lower() in ("1", "true", "yes")
# Transcribe Hebrew media URLs through whisper_trainer's job service at this URL (ai_trns.stt_service)
# instead of a model here, e.g. http://<whisper_trainer>:8765. Uploads and other languages still use models/<lang>
STT_URL = os.environ.get("AI_TRNS_STT_URL", "").rstrip("/")
# The service not reachable (connection refused, 502-504 when the job is submitted): transcribe on models/<lang>
# instead of failing the job. Its document then names the local model
STT_FALLBACK = os.environ.get("AI_TRNS_STT_FALLBACK", "1").lower() in ("1", "true", "yes")
STT_TIMEOUT_S = float(os.environ.get("AI_TRNS_STT_TIMEOUT_S", str(3 * 3600)))
# Languages this worker takes jobs for; default: every models/<lang> present ("auto" needs models/en),
# plus he with AI_TRNS_STT_URL
LANGS = _list("AI_TRNS_WORKER_LANGS")
DEVICE = os.environ.get("AI_TRNS_DEVICE", "cuda")
COMPUTE_TYPE = os.environ.get("AI_TRNS_COMPUTE_TYPE", "float16")
# Batch size of the served (batched) profile; 8 fits an 8 GB GPU with room to spare
BATCH_SIZE = int(os.environ.get("AI_TRNS_BATCH_SIZE", "8"))
# The GPU is shared with other services: unload models after this many idle seconds (loading takes ~1 s)
IDLE_UNLOAD_S = float(os.environ.get("AI_TRNS_IDLE_UNLOAD_S", "300"))
# Several workers on one GPU: take a job only while at least this much GPU memory is free (MiB, nvidia-smi),
# unless this worker's models are loaded already; 0 = always. Keeps room for the live worker (see ARCHITECTURE)
MIN_FREE_GPU_MB = int(os.environ.get("AI_TRNS_MIN_FREE_GPU_MB", "0"))
GPU_INDEX = os.environ.get("AI_TRNS_GPU_INDEX", "0")
# How often to ask for a job while the queue is empty
POLL_S = float(os.environ.get("AI_TRNS_POLL_S", "3"))
WORK_DIR = os.environ.get("AI_TRNS_WORK_DIR", "./work")
# The converted audio of a media URL is kept here for AI_TRNS_AUDIO_CACHE_S seconds, for the other workers of this
# host (the same directory in their settings): the diarize job after a transcription does not convert it again
# (ai_trns.worker.wavcache). Unset = every job converts its audio. A 1 h lesson is ~115 MB
AUDIO_CACHE_DIR = os.environ.get("AI_TRNS_AUDIO_CACHE_DIR", "")
AUDIO_CACHE_S = float(os.environ.get("AI_TRNS_AUDIO_CACHE_S", "900"))
# locate jobs (ai_trns.locate): the lessons' transcripts, kept by kmedia file id (a file's content never changes),
# so a date asked again is not transcribed again; at most this many MB, each kept 30 days since last use
LOCATE_CACHE_DIR = os.environ.get("AI_TRNS_LOCATE_CACHE_DIR") or os.path.join(WORK_DIR, "locate-cache")
LOCATE_CACHE_MB = float(os.environ.get("AI_TRNS_LOCATE_CACHE_MB", "500"))
