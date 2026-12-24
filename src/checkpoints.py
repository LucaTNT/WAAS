import hashlib
import json
import logging
import os
import time
from typing import Any, Optional

from src import uploads

# Change it when old checkpoints can no longer be resumed
VERSION = 1

# Leaves time for all the attempts of a client that waits longer and longer between them
MAX_AGE_SECONDS = 30 * 24 * 3600


# Next to the uploads, because that folder survives a new container. sweep_uploads() skips folders.
def _folder() -> str:
    return os.path.join(uploads.UPLOAD_DIR, 'checkpoints')


# The same audio transcribed in the same way has the same checkpoint, whatever its job
def path_for(filename: str, *options: Any) -> str:
    digest = hashlib.sha256(json.dumps([VERSION, *options]).encode())
    with open(filename, 'rb') as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return os.path.join(_folder(), digest.hexdigest() + '.json')


# Returns None when there is nothing to resume: starting over is always possible
def load(path: str, duration: float) -> Optional[dict[str, Any]]:
    try:
        with open(path) as f:
            state = json.load(f)
        if 0 < state['position'] <= duration and isinstance(state['segments'], list) and 'language' in state:
            return state
        logging.warning("Ignoring checkpoint %s: unexpected contents", path)
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, KeyError) as e:
        logging.warning("Ignoring checkpoint %s: %s", path, e)
    return None


# Returns whether it was saved: failing to save must not stop the transcription. Only expected errors are caught, because
# rq stops jobs that take too long with an exception that can be raised anywhere.
def save(path: str, state: dict[str, Any]) -> bool:
    temporary = path + '.tmp'
    try:
        os.makedirs(_folder(), mode=0o700, exist_ok=True)
        with open(temporary, 'w') as f:
            json.dump(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        return True
    except (OSError, TypeError, ValueError) as e:
        logging.warning("Could not save checkpoint %s: %s", path, e)
        delete(temporary)
        return False


def delete(path: str) -> None:
    uploads.delete_upload(path)


# Deletes the checkpoints of transcriptions that nobody tried again
def sweep() -> None:
    try:
        with os.scandir(_folder()) as entries:
            for entry in entries:
                if time.time() - entry.stat().st_mtime > MAX_AGE_SECONDS:
                    delete(entry.path)
    except FileNotFoundError:
        pass
    except OSError as e:
        logging.warning("Could not sweep old checkpoints: %s", e)
