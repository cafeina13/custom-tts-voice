import json
import os
import re
from pathlib import Path
import soundfile as sf
import librosa

# Layout (override with env vars):
#   TTS_DATA_ROOT          -> root dir containing per-dataset subdirs   (default: ~/TTS/data)
#   TTS_DATASET            -> dataset subdir to process                 (default: merve)
#   TTS_LANGUAGE           -> Whisper language code                     (default: tr)
#   TTS_SEGMENT_PADDING_S  -> default seconds of audio kept BEFORE and
#                             AFTER each Whisper-VAD segment. Acts as a
#                             fallback for both lead-in and tail when the
#                             asymmetric vars below are unset. Default 0.2.
#   TTS_SEGMENT_PAD_LEAD_S -> override lead-in padding only (before segment
#                             start). Falls back to TTS_SEGMENT_PADDING_S.
#                             Lower values (e.g. 0.05) reduce "mumble before
#                             first word" inference artifact at the cost of
#                             slightly tighter word-onset cuts.
#   TTS_SEGMENT_PAD_TAIL_S -> override tail padding only (after segment end).
#                             Falls back to TTS_SEGMENT_PADDING_S.
#   TTS_WHISPER_MODEL         -> faster-whisper model name    (large-v3)
#   TTS_WHISPER_DEVICE        -> cuda | cpu                   (cuda)
#   TTS_WHISPER_COMPUTE_TYPE  -> float16 | int8 | float32     (float16)
#                             Use device=cpu compute_type=int8 on a machine
#                             with no GPU; float16 is CUDA-only.
#
# Symmetric 0.2 padding was introduced in experiment 2 to fix experiment 1's
# swallowed word starts. Experiment 3 splits it asymmetrically (typ.
# lead=0.05, tail=0.2) to address the leading-frame mumble that symmetric
# padding turned out to introduce.
DATA_ROOT = Path(os.environ.get('TTS_DATA_ROOT', str(Path.home() / 'TTS' / 'data')))
DATASET = os.environ.get('TTS_DATASET', 'merve')
LANGUAGE = os.environ.get('TTS_LANGUAGE', 'tr')
SEGMENT_PADDING_S = float(os.environ.get('TTS_SEGMENT_PADDING_S', '0.2'))
SEGMENT_PAD_LEAD_S = float(os.environ.get('TTS_SEGMENT_PAD_LEAD_S', str(SEGMENT_PADDING_S)))
SEGMENT_PAD_TAIL_S = float(os.environ.get('TTS_SEGMENT_PAD_TAIL_S', str(SEGMENT_PADDING_S)))
WHISPER_MODEL = os.environ.get('TTS_WHISPER_MODEL', 'large-v3')
WHISPER_DEVICE = os.environ.get('TTS_WHISPER_DEVICE', 'cuda')
WHISPER_COMPUTE_TYPE = os.environ.get('TTS_WHISPER_COMPUTE_TYPE', 'float16')

BASE = DATA_ROOT / DATASET
RAW = BASE / 'raw'
TRANS = BASE / 'transcripts'
WAVS = BASE / 'wavs'
TRANS.mkdir(exist_ok=True, parents=True)
WAVS.mkdir(exist_ok=True, parents=True)
METADATA = BASE / 'metadata.csv'

TARGET_SR = 22050
MIN_DUR, MAX_DUR = 1.5, 15.0
MIN_TEXT_LEN = 5
MAX_NO_SPEECH_PROB = 0.5

# Foreign-word filter (experiment 2). Drop any segment whose transcript
# contains a token in the drop set, because espeak-tr will phonemize that
# token with Turkish letter-to-sound rules and produce a phoneme sequence
# that doesn't match what the speaker actually said in the audio (e.g.
# "Frankenstein" pronounced English-style). The drop set is built by
# scripts/scan_foreign_words.py + a human review pass; see
# auto_drop_tokens.txt and review_tokens.txt in the dataset directory.
TOKEN_RE = re.compile(r"[^\W\d_]+(?:[''][^\W\d_]+)*", re.UNICODE)
NUMBER_SUFFIX_RE = re.compile(r"\d+[''][^\W\d_]+", re.UNICODE)
APOSTROPHE_RE = re.compile(r"['']")
DROP_TOKEN_FILES = ('auto_drop_tokens.txt', 'review_tokens.txt')


def load_drop_set(base: Path) -> set[str]:
    drop: set[str] = set()
    for name in DROP_TOKEN_FILES:
        fp = base / name
        if not fp.exists():
            continue
        for line in fp.read_text(encoding='utf-8').splitlines():
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) >= 3:
                drop.add(parts[2].strip().casefold())
    return drop


def has_foreign_token(text: str, drop: set[str]) -> bool:
    if not drop:
        return False
    cleaned = NUMBER_SUFFIX_RE.sub(' ', text)
    for tok in TOKEN_RE.findall(cleaned):
        bare = APOSTROPHE_RE.split(tok, 1)[0]
        if len(bare) >= 2 and bare.casefold() in drop:
            return True
    return False

DROP_SET = load_drop_set(BASE)
if DROP_SET:
    print(f'Foreign-word filter active: {len(DROP_SET)} drop tokens loaded', flush=True)
else:
    print('Foreign-word filter inactive (no drop-token files found)', flush=True)

_model = None


def get_model():
    """Load Whisper on first actual use.

    Every transcript is cached under transcripts/ as JSON, so a rebuild that
    only re-cuts segments (e.g. changing the lead/tail padding) needs no
    transcription at all. Loading the model eagerly cost a ~3 GB download
    plus a CUDA load on every such run — barely noticeable on a laptop with
    a warm HF cache, but paid in full on every fresh Kaggle/Colab container.
    Deferring it also means a cached rebuild doesn't need faster_whisper
    installed, which skips the CUDA 12 / CUDA 13 lib juggling entirely.
    """
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        print(f'Loading whisper-{WHISPER_MODEL} on {WHISPER_DEVICE}...', flush=True)
        _model = WhisperModel(
            WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE
        )
    return _model

entries = []
total_dropped_foreign = 0
for wav_path in sorted(RAW.glob('*.wav')):
    vid = wav_path.stem
    trans_json = TRANS / f'{vid}.json'

    if trans_json.exists():
        print(f'[{vid}] cached transcript, loading...', flush=True)
        data = json.loads(trans_json.read_text(encoding='utf-8'))
    else:
        print(f'[{vid}] transcribing...', flush=True)
        segments, info = get_model().transcribe(
            str(wav_path),
            language=LANGUAGE,
            vad_filter=True,
            vad_parameters={'min_silence_duration_ms': 500},
            beam_size=5,
        )
        seg_list = []
        for s in segments:
            seg_list.append({
                'start': s.start, 'end': s.end,
                'text': s.text.strip(),
                'no_speech_prob': s.no_speech_prob,
            })
        data = {'language': info.language, 'duration': info.duration, 'segments': seg_list}
        trans_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'  -> {len(seg_list)} segments, duration={info.duration:.1f}s', flush=True)

    print(f'[{vid}] resampling audio to {TARGET_SR} Hz...', flush=True)
    audio, _ = librosa.load(str(wav_path), sr=TARGET_SR, mono=True)

    kept, dropped_dur, dropped_speech, dropped_text, dropped_foreign = 0, 0, 0, 0, 0
    for i, seg in enumerate(data['segments']):
        dur = seg['end'] - seg['start']
        text = seg['text'].strip()
        if dur < MIN_DUR or dur > MAX_DUR:
            dropped_dur += 1; continue
        if seg.get('no_speech_prob', 0) > MAX_NO_SPEECH_PROB:
            dropped_speech += 1; continue
        if len(text) < MIN_TEXT_LEN:
            dropped_text += 1; continue
        if has_foreign_token(text, DROP_SET):
            dropped_foreign += 1; continue
        # Pad each chunk by up to SEGMENT_PADDING_S on each side.
        #
        # IMPORTANT: clamp the padding to the midpoint of the gap to the
        # adjacent Whisper segment, so two padded chunks never cover the
        # same audio. Without the clamp, a chunk's padded "tail" could
        # include the first syllable of the next utterance — but the
        # next chunk's transcript would already claim that syllable, so
        # the current chunk would learn a phantom phoneme it can't see
        # in its own transcript. That bleed-over is one cause of the
        # boundary-glitch artifacts experiment 1 had.
        prev_end = data['segments'][i - 1]['end'] if i > 0 else 0.0
        next_start = (
            data['segments'][i + 1]['start']
            if i + 1 < len(data['segments'])
            else float('inf')
        )
        pad_before = max(0.0, min(SEGMENT_PAD_LEAD_S, (seg['start'] - prev_end) / 2))
        pad_after = max(0.0, min(SEGMENT_PAD_TAIL_S, (next_start - seg['end']) / 2))
        s_idx = max(0, int((seg['start'] - pad_before) * TARGET_SR))
        e_idx = min(len(audio), int((seg['end'] + pad_after) * TARGET_SR))
        chunk = audio[s_idx:e_idx]
        out_name = f'{vid}_{i:04d}.wav'
        sf.write(WAVS / out_name, chunk, TARGET_SR, subtype='PCM_16')
        entries.append((out_name, text))
        kept += 1
    total_dropped_foreign += dropped_foreign
    print(f'  [{vid}] kept={kept} | dropped: dur={dropped_dur} speech={dropped_speech} text={dropped_text} foreign={dropped_foreign}', flush=True)

with METADATA.open('w', encoding='utf-8') as f:
    for name, text in entries:
        f.write(f'{name}|{text}\n')

print(f'\n=== Total utterances: {len(entries)} ===', flush=True)
print(f'Dropped by foreign-word filter: {total_dropped_foreign}', flush=True)
print(f'metadata.csv: {METADATA}', flush=True)
print(f'wavs/: {WAVS}', flush=True)
