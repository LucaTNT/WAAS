import logging
from typing import Any, Optional

from redis import RedisError
from rq import get_current_job
from sentry_sdk import set_user

from src import checkpoints, engine, uploads

# How much audio is transcribed between two checkpoints
CHUNK_SECONDS = 600

# Whisper listens to 30 seconds at a time
WINDOW_SECONDS = 30

# How much of what was said before Whisper can take into account
PROMPT_TOKENS = 223


def transcribe(filename: str, requestedModel: str, task: str, language: str, email: str, webhook_id: str) -> dict[str, Any]:
    try:
        # Mail is not used here, but it makes it easier for the worker to log mail
        print("Executing transcribing of " + filename + " for "+(email or webhook_id) + " using " + requestedModel + " model ")
        set_user({"email": email})
        model = engine.load_model(requestedModel)
        checkpoints.sweep()
        checkpoint = checkpoints.path_for(filename, requestedModel, task, language)
        result = transcribe_in_chunks(model, engine.load_audio(filename), task, language, checkpoint)
        checkpoints.delete(checkpoint)
        return result
    finally:
        uploads.delete_upload(filename)


# Same result as model.transcribe(), but it goes on from where an interrupted transcription of the same audio stopped
def transcribe_in_chunks(model: Any, audio: Any, task: str, language: Optional[str], checkpoint: str) -> dict[str, Any]:
    duration = len(audio) / engine.SAMPLE_RATE
    state = checkpoints.load(checkpoint, duration) or {'position': 0.0, 'segments': [], 'language': language}
    segments = state['segments']
    position = state['position']
    language = state['language']

    if position > 0:
        print(f"Resuming from {position:.0f} of {duration:.0f} seconds", flush=True)

    report_checkpoint(position, duration)

    while position < duration:
        end = position + CHUNK_SECONDS
        is_last = end > duration - WINDOW_SECONDS

        # Without an end Whisper stops where the audio does. Never give it the duration: rounded up
        # to a frame it can be after the end of the audio, and Whisper would wait for it forever.
        clip = [position] if is_last else [position, end]

        # The whole audio, so that its volume is measured in the same way for every chunk
        result = model.transcribe(audio, language=language, task=task, clip_timestamps=clip,
                                  initial_prompt=previous_tokens(segments))
        chunk = result['segments']
        language = result['language']
        position = duration if is_last else next_position(chunk, position, end)
        segments += [s for s in chunk if is_last or s['start'] < position]

        if not is_last:
            if checkpoints.save(checkpoint, {'position': position, 'segments': segments, 'language': language}):
                report_checkpoint(position, duration)
            print(f"Transcribed {position:.0f} of {duration:.0f} seconds", flush=True)

    segments = [{**s, 'id': i} for i, s in enumerate(segments)]
    return {'text': ''.join(s['text'] for s in segments), 'segments': segments, 'language': language}


# Clients find it in the metadata of the job. Failing to report must not stop the transcription.
def report_checkpoint(position: float, duration: float) -> None:
    job = get_current_job()
    if job:
        job.meta['checkpoint'] = {'position': round(position), 'duration': round(duration)}
        try:
            job.save_meta()
        except RedisError as e:
            logging.warning("Could not report the checkpoint: %s", e)


# Where the next chunk starts. The end of this one may have cut a sentence: if so, the next one repeats it.
def next_position(chunk: list[dict[str, Any]], start: float, end: float) -> float:
    if not chunk or chunk[-1]['end'] <= end - WINDOW_SECONDS:
        return end
    last = chunk[-1]
    if last['end'] >= end - 1 and last['start'] > start:
        return last['start']
    return min(last['end'], end) if last['end'] > start else end


# Like Whisper does between its windows, forget everything up to the last uncertain passage: it may be made up.
# These are tokens because text has no timestamps: after reading it, Whisper writes segments of up to 30 seconds.
def previous_tokens(segments: list[dict[str, Any]]) -> Optional[list[int]]:
    tokens: list[int] = []
    for segment in reversed(segments):
        if segment['temperature'] > 0.5 or len(tokens) >= PROMPT_TOKENS:
            break
        tokens = segment['tokens'] + tokens
    return tokens[-PROMPT_TOKENS:] or None
