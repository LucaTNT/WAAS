import json
import os
import time

import numpy as np
import pytest
import redis

os.environ.setdefault('ALLOWED_WEBHOOKS_FILE', "tests/fixtures/allowed_webhooks.json")

from src import checkpoints, transcriber, uploads

RATE = transcriber.engine.SAMPLE_RATE
FRAME = RATE // 100


def segment(start, end, text=None, temperature=0.0):
    return {'id': 0, 'start': float(start), 'end': float(end), 'text': text or f' {start}-{end}', 'temperature': temperature, 'tokens': [int(start)] * 5}


# Says one sentence every `every` seconds, cut short by the end of the clip like Whisper does
class FakeModel:
    def __init__(self, every=7, until=float('inf'), fail_on_call=None, temperature=0.0):
        self.every, self.until, self.fail_on_call, self.temperature = every, until, fail_on_call, temperature
        self.calls = []

    def transcribe(self, audio, clip_timestamps, **kwargs):
        self.calls.append({'clip': clip_timestamps, **kwargs})
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError('killed')
        frames = len(audio) // FRAME
        start, end = [*clip_timestamps, frames / 100][:2]
        if round(end * 100) > frames:
            raise AssertionError('Whisper never returns when a clip ends after the audio')
        segments = []
        for s in range(0, int(len(audio) / RATE) + 1, self.every):
            if start <= s < min(end, self.until):
                segments.append(segment(s, min(s + self.every, end), temperature=self.temperature))
        return {'text': 'ignored', 'segments': segments, 'language': 'it'}


@pytest.fixture
def upload_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, 'UPLOAD_DIR', str(tmp_path))
    return tmp_path


@pytest.fixture
def run(upload_dir, monkeypatch):
    def run(model, seconds=1500, content=b'audio', name='tiny', task='transcribe', language='italian'):
        path = upload_dir / 'job'
        path.write_bytes(content)
        monkeypatch.setattr(transcriber.engine, 'load_model', lambda name: model)
        monkeypatch.setattr(transcriber.engine, 'load_audio', lambda path: np.zeros(round(seconds * RATE), dtype=np.float32))
        return transcriber.transcribe(str(path), name, task, language, None, 'webhook')
    return run


def saved(upload_dir):
    folder = upload_dir / 'checkpoints'
    return sorted(os.listdir(folder)) if folder.exists() else []


def expected(seconds, every=7):
    return [(float(s), float(min(s + every, seconds))) for s in range(0, seconds, every)]


def times(result):
    return [(s['start'], s['end']) for s in result['segments']]


def test_joins_the_chunks_without_gaps_or_cut_sentences(run):
    model = FakeModel()
    result = run(model)

    assert len(model.calls) == 3
    assert times(result) == expected(1500)
    assert [s['id'] for s in result['segments']] == list(range(len(result['segments'])))
    assert result['text'] == ''.join(s['text'] for s in result['segments'])
    assert result['language'] == 'it'


def test_short_audio_is_one_chunk(run):
    model = FakeModel()
    assert times(run(model, seconds=615)) == expected(615)
    assert [c['clip'] for c in model.calls] == [[0.0]]


# 100 samples are more than half a frame, which rounds to one frame more than Whisper has
@pytest.mark.parametrize('seconds', [100, 1500])
def test_the_last_chunk_does_not_end_after_the_audio(run, seconds):
    assert times(run(FakeModel(), seconds=seconds + 100 / RATE)) == expected(seconds)


def test_silence_does_not_stop_it(run):
    model = FakeModel(until=100)
    assert times(run(model)) == expected(100 + 5)[:15]
    assert [c['clip'] for c in model.calls] == [[0.0, 600.0], [600.0, 1200.0], [1200.0]]


def test_one_endless_sentence_does_not_loop(run):
    model = FakeModel(every=100000)
    run(model)
    assert len(model.calls) == 3


def test_resumes_after_a_failure(run, upload_dir):
    with pytest.raises(RuntimeError, match='killed'):
        run(FakeModel(fail_on_call=3))
    assert len(saved(upload_dir)) == 1
    assert not (upload_dir / 'job').exists()

    model = FakeModel()
    assert times(run(model)) == expected(1500)
    assert len(model.calls) == 1


def test_nothing_is_left_after_success(run, upload_dir):
    run(FakeModel())
    assert saved(upload_dir) == []


@pytest.mark.parametrize('other', [{'content': b'other'}, {'name': 'base'}, {'task': 'translate'}, {'language': None}])
def test_does_not_resume_something_else(run, other):
    with pytest.raises(RuntimeError):
        run(FakeModel(fail_on_call=3))
    model = FakeModel()
    run(model, **other)
    assert len(model.calls) == 3


@pytest.mark.parametrize('damage', ['', '{"position":', '[]', '{"position": "x", "segments": [], "language": "it"}',
                                    '{"position": 600}', '{"position": 9999, "segments": [], "language": "it"}'])
def test_a_damaged_checkpoint_is_ignored(run, upload_dir, damage):
    with pytest.raises(RuntimeError):
        run(FakeModel(fail_on_call=2))
    (upload_dir / 'checkpoints' / saved(upload_dir)[0]).write_text(damage)
    assert times(run(FakeModel())) == expected(1500)


def test_goes_on_when_checkpoints_cannot_be_saved(run, upload_dir, monkeypatch):
    def fail(*args):
        raise OSError('disk full')
    monkeypatch.setattr(checkpoints.os, 'replace', fail)
    assert times(run(FakeModel())) == expected(1500)
    assert saved(upload_dir) == []


def test_the_next_chunk_knows_what_was_said(run):
    model = FakeModel()
    run(model)
    assert model.calls[0]['initial_prompt'] is None
    assert model.calls[1]['initial_prompt'][-10:] == [581] * 5 + [588] * 5
    assert len(model.calls[1]['initial_prompt']) == transcriber.PROMPT_TOKENS


# Whisper itself forgets the previous text after an uncertain passage, which may be made up
def test_uncertain_text_is_not_passed_on(run):
    model = FakeModel(temperature=0.8)
    run(model)
    assert model.calls[1]['initial_prompt'] is None


def test_the_language_is_only_detected_once(run):
    model = FakeModel()
    run(model, language=None)
    assert [c['language'] for c in model.calls] == [None, 'it', 'it']


def test_old_checkpoints_are_deleted(run, upload_dir):
    folder = upload_dir / 'checkpoints'
    folder.mkdir()
    for name, age in (('old.json', checkpoints.MAX_AGE_SECONDS + 60), ('recent.json', 60)):
        (folder / name).write_text('{}')
        os.utime(folder / name, (time.time() - age,) * 2)
    run(FakeModel())
    assert saved(upload_dir) == ['recent.json']


class FakeJob:
    def __init__(self, error=None):
        self.meta, self.history, self.error = {'webhook_id': 'webhook'}, [], error

    def save_meta(self):
        if self.error:
            raise self.error
        self.history.append(dict(self.meta))


@pytest.fixture
def job(monkeypatch):
    job = FakeJob()
    monkeypatch.setattr(transcriber, 'get_current_job', lambda: job)
    return job


def progress(job):
    return [m['checkpoint'] for m in job.history]


def test_reports_the_last_checkpoint(run, job):
    run(FakeModel())
    assert progress(job) == [{'position': 0, 'duration': 1500}, {'position': 595, 'duration': 1500}, {'position': 1190, 'duration': 1500}]
    assert job.meta['webhook_id'] == 'webhook'


def test_reports_where_it_resumes_from(run, job):
    with pytest.raises(RuntimeError):
        run(FakeModel(fail_on_call=3))
    job.history.clear()
    run(FakeModel())
    assert progress(job) == [{'position': 1190, 'duration': 1500}]


def test_does_not_report_a_checkpoint_that_was_not_saved(run, job, monkeypatch):
    def fail(*args):
        raise OSError('disk full')
    monkeypatch.setattr(checkpoints.os, 'replace', fail)
    run(FakeModel())
    assert progress(job) == [{'position': 0, 'duration': 1500}]


def test_goes_on_when_progress_cannot_be_reported(run, job):
    job.error = redis.ConnectionError('down')
    assert times(run(FakeModel())) == expected(1500)
