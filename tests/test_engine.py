import dataclasses
import json
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault('ALLOWED_WEBHOOKS_FILE', "tests/fixtures/allowed_webhooks.json")

from src import engine


@dataclasses.dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    temperature: float
    words: object = None


@pytest.fixture
def whisper(monkeypatch):
    whisper = SimpleNamespace(calls=[])

    def transcribe(audio, **kwargs):
        whisper.calls.append(kwargs)
        return iter([Segment(1, 0.0, 2.0, ' Ciao', 0.0), Segment(2, 2.0, 3.5, ' a tutti', 0.0)]), SimpleNamespace(language='it')

    whisper.transcribe = transcribe
    monkeypatch.setattr(engine, 'WhisperModel', lambda *args, **kwargs: whisper)
    return whisper


def transcribe(language, task='transcribe'):
    return engine.load_model('tiny').transcribe(None, language=language, task=task, clip_timestamps=[0.0])


def test_the_result_is_like_openai_whisper(whisper):
    result = transcribe('italian')
    assert result['text'] == ' Ciao a tutti'
    assert result['language'] == 'it'
    assert result['segments'][1] == {'id': 2, 'start': 2.0, 'end': 3.5, 'text': ' a tutti', 'temperature': 0.0}
    assert json.loads(json.dumps(result)) == result


@pytest.mark.parametrize('language, code', [('italian', 'it'), ('it', 'it'), ('cantonese', 'yue'), (None, None)])
def test_languages_can_be_names_or_codes(whisper, language, code):
    transcribe(language)
    assert whisper.calls[0]['language'] == code


def test_whisper_reads_the_example_and_never_its_own_text(whisper):
    transcribe('italian')
    transcribe('english')
    transcribe('italian', task='translate')
    assert [c['hotwords'] for c in whisper.calls] == [engine.STYLE_EXAMPLES['it'], None, None]
    assert not any(c['condition_on_previous_text'] for c in whisper.calls)


def test_faster_whisper_knows_all_the_languages():
    from faster_whisper.tokenizer import _LANGUAGE_CODES
    assert set(engine.LANGUAGES) == set(_LANGUAGE_CODES)


# large-v3 is what PodCMS asks for until its setting is changed
@pytest.mark.parametrize('model', ['tiny', 'large-v3', 'large-v3-turbo'])
def test_models_of_the_clients_are_available(model):
    assert model in engine.available_models()


def test_loads_audio():
    audio = engine.load_audio('tests/test.mp3')
    assert audio.dtype == 'float32'
    assert len(audio) > engine.SAMPLE_RATE
    assert 0 < abs(audio).max() <= 1


def test_an_unreadable_file_is_an_error(tmp_path):
    (tmp_path / 'broken').write_bytes(b'not audio')
    with pytest.raises(RuntimeError, match='Failed to load audio'):
        engine.load_audio(os.path.join(tmp_path, 'broken'))
