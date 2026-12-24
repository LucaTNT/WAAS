import logging
import os
import time
from typing import Any

from rq.exceptions import NoSuchJobError
from rq.job import Job, JobStatus

# Shared by the API, which writes the uploads, and the worker, which reads them
UPLOAD_DIR = os.path.abspath('upload-shared-tmp')

# Leaves time for an upload that is still being written or queued
MIN_AGE_SECONDS = 3600

ENDED_STATUSES = (JobStatus.FINISHED, JobStatus.FAILED, JobStatus.STOPPED, JobStatus.CANCELED)


# The file is named after its job, so that sweep_uploads() can tell whether it is still needed
def save_upload(job_id: str, data: bytes) -> str:
    path = os.path.join(UPLOAD_DIR, job_id)
    try:
        with open(path, 'xb', opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
            f.write(data)
    except Exception:
        delete_upload(path)
        raise
    return path


def delete_upload(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        logging.warning("Could not delete upload %s: %s", path, e)


# Deletes the uploads that the worker could not delete itself, because it was killed.
# Never raises: a new upload must not fail because of the old ones.
def sweep_uploads(connection: Any) -> None:
    try:
        with os.scandir(UPLOAD_DIR) as entries:
            for entry in entries:
                if entry.name.startswith('.') or not entry.is_file(follow_symlinks=False):
                    continue
                try:
                    age = time.time() - entry.stat(follow_symlinks=False).st_mtime
                except FileNotFoundError:
                    continue
                if age > MIN_AGE_SECONDS and _job_has_ended(entry.name, connection):
                    delete_upload(entry.path)
    except Exception as e:
        logging.warning("Could not sweep old uploads: %s", e)


def _job_has_ended(job_id: str, connection: Any) -> bool:
    try:
        job = Job.fetch(job_id, connection=connection)
    except NoSuchJobError:
        return True
    return job.get_status(refresh=False) in ENDED_STATUSES
