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

# An example of good style, with its timestamps, that Whisper reads before every window of 30 seconds. If it reads its own
# previous text instead, small flaws add up: whole episodes without punctuation, or in segments of two words.
# It must not say anything specific, because Whisper may repeat its words.
STYLE_EXAMPLES = {
    'it': '<|0.00|> Ciao a tutti e benvenuti a questa puntata.<|3.20|><|3.20|> Oggi parliamo di tante cose, quindi '
          'cominciamo subito.<|7.00|><|7.00|> Sei pronto? Certo, andiamo!<|9.40|>',
}

# Now and then Whisper skips up to 30 seconds of speech, and writes nothing or just a few words that last as long.
# It does not happen if it reads what was said before, but doing that all the time ruins the style.
SPARSE_SECONDS = 12
SPARSE_WORDS_PER_SECOND = 1
# Less than that, because the closing part can be sung. Over music without words, Whisper only makes up a few.
RECOVERED_WORDS_PER_SECOND = 0.5
CONTEXT_SEGMENTS = 10
UNCERTAIN_LOGPROB = -0.8

# Whisper listens to 30 seconds at a time. When what is left of the audio is just some music, it makes up a sentence.
WINDOW_SECONDS = 30


def count_words(*segments: Any) -> int:
    return sum(len(s.text.split()) for s in segments if s)


# The segments, and None where there is time without any before one of them
def with_gaps(position: float, segments: list[Any]) -> Any:
    for segment in segments:
        if segment.start > position:
            yield position, segment.start, None
        yield segment.start, segment.end, segment
        position = segment.end


# If there is any speech after the segment starts. The words can be different, and the times by a few instants.
def is_heard(segment: Any, again: list[Any], duration: float) -> bool:
    length = min(segment.end, duration) - segment.start
    return any(s.end > segment.start + min(1, length / 2) for s in again)


class Model:
    def __init__(self, name: str):
        self.whisper = WhisperModel(name, compute_type='int8', download_root=MODELS_DIR)

    # Same result as in the openai-whisper package. The clip is [start] or [start, end], in seconds.
    def transcribe(self, audio: Any, language: Optional[str], task: str, clip_timestamps: list[float]) -> dict[str, Any]:
        language = LANGUAGE_CODES.get(language, language)
        example = STYLE_EXAMPLES.get(language) if task == 'transcribe' else None
        # The "hotwords" are what Whisper reads before every window. A beam wider than 1 is slower.
        segments, info = self.whisper.transcribe(audio, language=language, task=task, clip_timestamps=clip_timestamps,
                                                 hotwords=example, condition_on_previous_text=False, beam_size=1)
        # The transcription happens here, while the segments are read
        duration = len(audio) / SAMPLE_RATE
        result = []
        for start, end, segment in with_gaps(clip_timestamps[0], segments):
            length = end - start
            words = count_words(segment)
            if length >= SPARSE_SECONDS and words < length * SPARSE_WORDS_PER_SECOND:
                # Without an end Whisper stops where the audio does
                clip = [start, end] if end < duration - 1 else [start]
                before = [token for s in result[-CONTEXT_SEGMENTS:] for token in s.tokens]
                again = self.whisper.transcribe(audio, language=info.language, task=task, clip_timestamps=clip,
                                                initial_prompt=before or example, beam_size=1)[0]
                # In the last instants it makes something up, of which it is not sure, or repeats a sentence
                again = [s for s in again if s.avg_logprob > UNCERTAIN_LOGPROB and s.start < end - 1]
                if count_words(*again) >= max(2 * words, length * RECOVERED_WORDS_PER_SECOND):
                    print(f"Recovered the speech between {start:.0f} and {end:.0f} seconds", flush=True)
                    result += again
                    continue
            if segment:
                result.append(segment)

        if len(clip_timestamps) == 1 and result and result[-1].start > duration - WINDOW_SECONDS:
            # Together with the speech before it, Whisper hears that it is music. Its confidence does not tell them apart.
            again = list(self.whisper.transcribe(audio, language=info.language, task=task, hotwords=example, beam_size=1,
                                                 clip_timestamps=[max(clip_timestamps[0], duration - WINDOW_SECONDS)],
                                                 condition_on_previous_text=False)[0])
            while result and result[-1].start > duration - WINDOW_SECONDS and not is_heard(result[-1], again, duration):
                print(f"Removed the text made up at {result[-1].start:.0f} seconds:{result[-1].text}", flush=True)
                result.pop()

        result = [dataclasses.asdict(s) for s in result]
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
