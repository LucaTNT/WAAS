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
    tokens: list = dataclasses.field(default_factory=list)
    avg_logprob: float = -0.1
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
    return engine.load_model('tiny').transcribe([0.0] * 100 * engine.SAMPLE_RATE, language=language, task=task, clip_timestamps=[0.0])


def test_the_result_is_like_openai_whisper(whisper):
    result = transcribe('italian')
    assert result['text'] == ' Ciao a tutti'
    assert result['language'] == 'it'
    assert result['segments'][1] == {'id': 2, 'start': 2.0, 'end': 3.5, 'text': ' a tutti', 'temperature': 0.0, 'tokens': [],
                                     'avg_logprob': -0.1}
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


SPEECH = ' parola' * 30


@pytest.mark.parametrize('first, again, expected, clip', [
    # A few words that last 30 seconds
    ([(0, 5, ' Inizio'), (5, 35, ' Si, si.'), (35, 40, ' Fine')], [(5, 34, SPEECH)], [' Inizio', SPEECH, ' Fine'], [5, 35]),
    # No words at all
    ([(0, 5, ' Inizio'), (35, 40, ' Fine')], [(5, 34, SPEECH)], [' Inizio', SPEECH, ' Fine'], [5, 35]),
    # Slow, because it is sung
    ([(0, 5, ' Inizio'), (35, 40, ' Fine')], [(5, 34, ' canto' * 16)], [' Inizio', ' canto' * 16, ' Fine'], [5, 35]),
    # Up to the end of the audio, or after it
    ([(0, 5, ' Inizio'), (75, 105, ' Grazie.')], [(75, 99, SPEECH)], [' Inizio', SPEECH], [75]),
    # Music: there is nothing more to hear
    ([(0, 5, ' Inizio'), (5, 35, ' Si, si.')], [(5, 34, ' Grazie a tutti')], [' Inizio', ' Si, si.'], [5, 35]),
    ([(0, 5, ' Inizio'), (5, 35, ' Si, si.')], [], [' Inizio', ' Si, si.'], [5, 35]),
])
def test_skipped_speech_is_transcribed_again(whisper, first, again, expected, clip):
    if first[1][0] == 75:
        first = [first[0], (5, 75, SPEECH * 3), first[1]]
        expected = [expected[0], SPEECH * 3, expected[1]]
    answers = [first, again, [(75, 99, SPEECH)]]

    def answer(audio, **kwargs):
        whisper.calls.append(kwargs)
        segments = [Segment(0, float(s), float(e), text, 0.0, [int(s)]) for s, e, text in answers.pop(0)]
        return iter(segments), SimpleNamespace(language='it')

    whisper.transcribe = answer
    assert [s['text'] for s in transcribe('italian')['segments']] == expected
    assert whisper.calls[1]['clip_timestamps'] == clip
    assert whisper.calls[1]['initial_prompt'] == ([0, 5] if clip == [75] else [0])


def test_text_made_up_at_the_end_is_not_added(whisper):
    answers = [[Segment(0, 0.0, 30.0, ' Si, si.', 0.0)],
               [Segment(0, 0.0, 28.0, SPEECH, 0.0), Segment(1, 28.0, 58.0, ' Grazie a tutti!', 1.0, avg_logprob=-1.17),
                Segment(2, 29.9, 35.0, SPEECH, 0.0)]]
    whisper.transcribe = lambda audio, **kwargs: (iter(answers.pop(0)), SimpleNamespace(language='it'))
    assert [s['text'] for s in transcribe('italian')['segments']] == [SPEECH]


def test_normal_speech_is_transcribed_once(whisper):
    transcribe('italian')
    assert len(whisper.calls) == 1


@pytest.mark.parametrize('last, again, expected', [
    # Music after the goodbye, with a segment that lasts more than the audio or less
    ([(70, 91, ' Alla prossima.'), (92, 122, ' Grazie a tutti.')], [(71, 91, ' Alla prossima.')], [' Alla prossima.']),
    ([(70, 91, ' Alla prossima.'), (92, 97, ' Sottotitoli.')], [(71, 91.5, ' Alla prossima.')], [' Alla prossima.']),
    ([(92, 95, ' Sottotitoli.'), (95, 98, ' QTSS')], [], []),
    # Real words, heard again in another way or with other times
    ([(70, 91, ' Alla prossima.'), (92, 99, ' Ciao Luca!')], [(71, 98, ' Alla prossima, ciao.')], [' Alla prossima.', ' Ciao Luca!']),
    ([(70, 91, ' Alla prossima.'), (99, 99.8, ' Ciao!')], [(99.1, 99.7, ' Ciao!')], [' Alla prossima.', ' Ciao!']),
])
def test_text_made_up_over_the_closing_music_is_removed(whisper, last, again, expected):
    # What Whisper answers for each start. It hears nothing more when it looks for skipped speech.
    answers = {0: [(0, 70, SPEECH * 3)] + last, 70: again}

    def answer(audio, **kwargs):
        whisper.calls.append(kwargs)
        segments = answers.get(kwargs['clip_timestamps'][0], [])
        return iter([Segment(0, float(s), float(e), text, 0.0) for s, e, text in segments]), SimpleNamespace(language='it')

    whisper.transcribe = answer
    assert [s['text'] for s in transcribe('italian')['segments']] == [SPEECH * 3] + expected
    assert whisper.calls[-1]['clip_timestamps'] == [70]
    assert not whisper.calls[-1]['condition_on_previous_text']


def test_only_the_end_of_the_audio_is_heard_again(whisper):
    whisper.transcribe = lambda audio, **kwargs: whisper.calls.append(kwargs) or (
        iter([Segment(0, 0.0, 90.0, SPEECH * 4, 0.0), Segment(1, 92.0, 97.0, ' Una frase.', 0.0)]), SimpleNamespace(language='it'))
    engine.load_model('tiny').transcribe([0.0] * 100 * engine.SAMPLE_RATE, language='it', task='transcribe', clip_timestamps=[0.0, 98.0])
    assert len(whisper.calls) == 1
