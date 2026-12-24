import dataclasses
import os
import subprocess
from typing import Any, Optional

import numpy as np
from faster_whisper import WhisperModel, available_models

SAMPLE_RATE = 16000

# On a volume, so that a new container does not download the models again
MODELS_DIR = os.environ.get('MODELS_DIR') or os.path.expanduser('~/.cache/whisper')

# Clients send the name of the language, faster-whisper wants its code
LANGUAGES = {
    'en': 'english',
    'zh': 'chinese',
    'de': 'german',
    'es': 'spanish',
    'ru': 'russian',
    'ko': 'korean',
    'fr': 'french',
    'ja': 'japanese',
    'pt': 'portuguese',
    'tr': 'turkish',
    'pl': 'polish',
    'ca': 'catalan',
    'nl': 'dutch',
    'ar': 'arabic',
    'sv': 'swedish',
    'it': 'italian',
    'id': 'indonesian',
    'hi': 'hindi',
    'fi': 'finnish',
    'vi': 'vietnamese',
    'he': 'hebrew',
    'uk': 'ukrainian',
    'el': 'greek',
    'ms': 'malay',
    'cs': 'czech',
    'ro': 'romanian',
    'da': 'danish',
    'hu': 'hungarian',
    'ta': 'tamil',
    'no': 'norwegian',
    'th': 'thai',
    'ur': 'urdu',
    'hr': 'croatian',
    'bg': 'bulgarian',
    'lt': 'lithuanian',
    'la': 'latin',
    'mi': 'maori',
    'ml': 'malayalam',
    'cy': 'welsh',
    'sk': 'slovak',
    'te': 'telugu',
    'fa': 'persian',
    'lv': 'latvian',
    'bn': 'bengali',
    'sr': 'serbian',
    'az': 'azerbaijani',
    'sl': 'slovenian',
    'kn': 'kannada',
    'et': 'estonian',
    'mk': 'macedonian',
    'br': 'breton',
    'eu': 'basque',
    'is': 'icelandic',
    'hy': 'armenian',
    'ne': 'nepali',
    'mn': 'mongolian',
    'bs': 'bosnian',
    'kk': 'kazakh',
    'sq': 'albanian',
    'sw': 'swahili',
    'gl': 'galician',
    'mr': 'marathi',
    'pa': 'punjabi',
    'si': 'sinhala',
    'km': 'khmer',
    'sn': 'shona',
    'yo': 'yoruba',
    'so': 'somali',
    'af': 'afrikaans',
    'oc': 'occitan',
    'ka': 'georgian',
    'be': 'belarusian',
    'tg': 'tajik',
    'sd': 'sindhi',
    'gu': 'gujarati',
    'am': 'amharic',
    'yi': 'yiddish',
    'lo': 'lao',
    'uz': 'uzbek',
    'fo': 'faroese',
    'ht': 'haitian creole',
    'ps': 'pashto',
    'tk': 'turkmen',
    'nn': 'nynorsk',
    'mt': 'maltese',
    'sa': 'sanskrit',
    'lb': 'luxembourgish',
    'my': 'myanmar',
    'bo': 'tibetan',
    'tl': 'tagalog',
    'mg': 'malagasy',
    'as': 'assamese',
    'tt': 'tatar',
    'haw': 'hawaiian',
    'ln': 'lingala',
    'ha': 'hausa',
    'ba': 'bashkir',
    'jw': 'javanese',
    'su': 'sundanese',
    'yue': 'cantonese',
}
LANGUAGE_CODES = {name: code for code, name in LANGUAGES.items()}


class Model:
    def __init__(self, name: str):
        self.whisper = WhisperModel(name, compute_type='int8', download_root=MODELS_DIR)

    # Same arguments and result as in the openai-whisper package. The clip is [start] or [start, end], in
    # seconds, and the prompt is made of tokens.
    def transcribe(self, audio: Any, language: Optional[str], task: str, clip_timestamps: list[float],
                   initial_prompt: Optional[list[int]]) -> dict[str, Any]:
        # A wider beam is slower: 1 is what openai-whisper does by default
        segments, info = self.whisper.transcribe(audio, language=LANGUAGE_CODES.get(language, language), task=task,
                                                 clip_timestamps=clip_timestamps, initial_prompt=initial_prompt, beam_size=1)
        # The transcription happens here, while the segments are read
        result = [dataclasses.asdict(s) for s in segments]
        for segment in result:
            del segment['words']
        return {'text': ''.join(s['text'] for s in result), 'segments': result, 'language': info.language}

    # Only listens to the first 30 seconds
    def detect_language(self, audio: Any) -> str:
        return self.whisper.detect_language(audio)[0]


def load_model(name: str) -> Model:
    return Model(name)


# Not faster-whisper's decode_audio(), which fails with recent versions of PyAV
def load_audio(path: str) -> Any:
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-f', 's16le', '-ac', '1', '-ar', str(SAMPLE_RATE), '-']
    try:
        output = subprocess.run(command, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to load audio: {e.stderr.decode(errors='replace')}") from e
    return np.frombuffer(output, np.int16).astype(np.float32) / 32768
