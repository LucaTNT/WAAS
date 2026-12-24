import os
import time
import uuid

import numpy as np
import pytest
import redis
from rq import Queue
from rq.job import Job, JobStatus

os.environ.setdefault('ALLOWED_WEBHOOKS_FILE', "tests/fixtures/allowed_webhooks.json")

from src import main, transcriber, uploads

VALID = '/v1/transcribe?model=tiny&email_callback=example@example.com'
OLD = uploads.MIN_AGE_SECONDS + 60


@pytest.fixture
def upload_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, 'UPLOAD_DIR', str(tmp_path))
    return tmp_path


@pytest.fixture
def client(upload_dir):
    return main.app.test_client()


# Creates an upload whose job has the given status, or no job at all
@pytest.fixture
def make_upload(upload_dir):
    created = []

    def make(status=None, age=OLD, name=None):
        name = name or str(uuid.uuid4())
        if status:
            job = Job.create('transcriber.transcribe', id=name, status=status, connection=main.redis_connection)
            job.save()
            created.append(job)
        path = upload_dir / name
        path.write_bytes(b'audio')
        os.utime(path, (time.time() - age,) * 2)
        return path

    yield make
    for job in created:
        job.delete()


# Upload request

def test_valid_upload_is_kept_and_named_after_its_job(client, upload_dir):
    response = client.post(VALID, data=b'audio')

    assert response.status_code == 201
    job_id = response.get_json()['job_id']
    assert os.listdir(upload_dir) == [job_id]
    assert (upload_dir / job_id).read_bytes() == b'audio'
    assert Job.fetch(job_id, connection=main.redis_connection).args[0] == str(upload_dir / job_id)


def test_upload_is_complete_before_the_job_is_queued(client, monkeypatch):
    seen = []
    enqueue = Queue.enqueue

    def spy(self, func, *args, **kwargs):
        with open(kwargs['args'][0], 'rb') as f:
            seen.append(f.read())
        return enqueue(self, func, *args, **kwargs)

    monkeypatch.setattr(Queue, 'enqueue', spy)
    client.post(VALID, data=b'audio')

    assert seen == [b'audio']


@pytest.mark.parametrize('query,data,status', [
    ('model=nope&email_callback=a@example.com', b'audio', 400),
    ('model=tiny&language=klingon&email_callback=a@example.com', b'audio', 400),
    ('model=tiny&task=nope&email_callback=a@example.com', b'audio', 400),
    ('model=tiny', b'audio', 400),
    ('model=tiny&email_callback=a@example.com', b'', 400),
    ('model=tiny&webhook_id=nope', b'audio', 405),
])
def test_rejected_upload_leaves_no_file(client, upload_dir, query, data, status):
    response = client.post('/v1/transcribe?' + query, data=data)

    assert response.status_code == status
    assert os.listdir(upload_dir) == []


def test_failed_enqueue_leaves_no_file(client, upload_dir, monkeypatch):
    def fail(*args, **kwargs):
        raise redis.exceptions.ConnectionError('down')
    monkeypatch.setattr(Queue, 'enqueue', fail)

    assert client.post(VALID, data=b'audio').status_code == 500
    assert os.listdir(upload_dir) == []


def test_failed_write_leaves_no_file(upload_dir):
    with pytest.raises(TypeError):
        uploads.save_upload('some-job', 'not bytes')

    assert os.listdir(upload_dir) == []


# Worker

class FakeModel:
    def __init__(self, error=None):
        self.error = error

    def transcribe(self, audio, **kwargs):
        if self.error:
            raise self.error
        return {'segments': [], 'language': 'it'}


@pytest.fixture(autouse=True)
def audio(monkeypatch):
    def load_audio(path):
        assert os.path.exists(path)
        return np.zeros(16000, dtype=np.float32)
    monkeypatch.setattr(transcriber.whisper, 'load_audio', load_audio)


def run_transcription(path):
    return transcriber.transcribe(str(path), 'tiny', 'transcribe', None, 'a@example.com', None)


def test_worker_deletes_the_upload_after_success(make_upload, monkeypatch):
    path = make_upload()
    monkeypatch.setattr(transcriber.whisper, 'load_model', lambda name: FakeModel())

    assert run_transcription(path)['segments'] == []
    assert not path.exists()


def test_worker_deletes_the_upload_when_transcription_fails(make_upload, monkeypatch):
    path = make_upload()
    monkeypatch.setattr(transcriber.whisper, 'load_model', lambda name: FakeModel(RuntimeError('bad audio')))

    with pytest.raises(RuntimeError, match='bad audio'):
        run_transcription(path)
    assert not path.exists()


def test_worker_deletes_the_upload_when_the_model_does_not_load(make_upload, monkeypatch):
    path = make_upload()

    def fail(name):
        raise MemoryError('model')
    monkeypatch.setattr(transcriber.whisper, 'load_model', fail)

    with pytest.raises(MemoryError):
        run_transcription(path)
    assert not path.exists()


def test_failed_delete_does_not_fail_the_job(make_upload, monkeypatch):
    path = make_upload()
    monkeypatch.setattr(transcriber.whisper, 'load_model', lambda name: FakeModel())

    def fail(path):
        raise PermissionError('read only')

    with monkeypatch.context() as m:
        m.setattr(uploads.os, 'remove', fail)
        assert run_transcription(path)['segments'] == []


# Sweep

@pytest.mark.parametrize('status', [
    JobStatus.CREATED, JobStatus.QUEUED, JobStatus.STARTED, JobStatus.DEFERRED, JobStatus.SCHEDULED])
def test_sweep_keeps_uploads_of_pending_jobs(make_upload, status):
    path = make_upload(status)
    uploads.sweep_uploads(main.redis_connection)
    assert path.exists()


@pytest.mark.parametrize('status', [
    JobStatus.FINISHED, JobStatus.FAILED, JobStatus.STOPPED, JobStatus.CANCELED])
def test_sweep_deletes_old_uploads_of_ended_jobs(make_upload, status):
    path = make_upload(status)
    uploads.sweep_uploads(main.redis_connection)
    assert not path.exists()


@pytest.mark.parametrize('name', [None, 'tmp20l1l_9r'])
def test_sweep_deletes_old_uploads_without_a_job(make_upload, name):
    path = make_upload(name=name)
    uploads.sweep_uploads(main.redis_connection)
    assert not path.exists()


def test_sweep_keeps_recent_uploads_dotfiles_and_folders(make_upload, upload_dir):
    recent = make_upload(age=0)
    dotfile = make_upload(name='.gitkeep')
    folder = upload_dir / 'folder'
    folder.mkdir()
    os.utime(folder, (time.time() - OLD,) * 2)

    uploads.sweep_uploads(main.redis_connection)

    assert recent.exists() and dotfile.exists() and folder.exists()


def test_sweep_deletes_nothing_when_redis_is_down(make_upload):
    path = make_upload()
    uploads.sweep_uploads(redis.Redis(host='127.0.0.1', port=1))
    assert path.exists()


def test_new_upload_sweeps_old_ones(client, make_upload):
    path = make_upload(JobStatus.FAILED)
    assert client.post(VALID, data=b'audio').status_code == 201
    assert not path.exists()


def test_failed_sweep_does_not_block_the_upload(client, monkeypatch):
    def fail(path):
        raise OSError('unreadable')

    with monkeypatch.context() as m:
        m.setattr(uploads.os, 'scandir', fail)
        assert client.post(VALID, data=b'audio').status_code == 201
