import base64
import binascii
from functools import lru_cache
import logging
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave


MODEL_DIR = Path("/opt/cohere-transcribe-2")
LANGUAGES = frozenset("ar de el en es fr it ja ko nl pl pt vi zh".split())
MAX_AUDIO_BYTES = 7_000_000
SAMPLE_RATE = 16_000


@lru_cache(maxsize=1)
def load_model():
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("The worker requires a CUDA GPU.")
    processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_DIR, dtype=torch.float32, use_safetensors=True, local_files_only=True,
    ).to("cuda").eval()
    return processor, model


def transcribe(audio, *, language, transcript_mode, word_timestamps):
    import numpy as np
    import torch

    text = []
    words = []
    with TemporaryDirectory() as directory:
        source = Path(directory) / "upload"
        source.write_bytes(audio)
        path = source.with_name("decoded.wav")
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
             "-protocol_whitelist", "file", "-format_whitelist", "mp3,wav,flac,ogg,mov,aac,matroska,webm",
             "-i", str(source), "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-c:a", "pcm_s16le", str(path)],
            capture_output=True, check=True,
        )
        with wave.open(str(path), "rb") as decoded, torch.inference_mode():
            if not decoded.getnframes():
                return {"error": "The file contains no audio."}
            processor, model = load_model()
            # Bound the model's batch size for long compressed recordings.
            while chunk := decoded.readframes(120 * SAMPLE_RATE):
                samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768
                offset = (decoded.tell() - len(samples)) / SAMPLE_RATE
                inputs = processor.apply_transcription_request(samples, language=language, transcript_mode=transcript_mode)
                inputs = inputs.to(model.device, dtype=model.dtype)
                outputs = model.generate(**inputs, return_alignment_logits=word_timestamps)
                index = inputs["audio_chunk_index"]
                tokens = outputs.sequences if word_timestamps else outputs
                text.append(processor.decode(tokens, skip_special_tokens=True, audio_chunk_index=index)[0])
                if word_timestamps:
                    from gpu_alignment import align_words

                    rows = processor.decode(tokens, skip_special_tokens=True)
                    result = align_words(processor, rows, outputs.alignment_logits, inputs["attention_mask"], index, language)
                    for entry in result[0]["chunks"]:
                        start, end = entry["timestamp"]
                        if start is not None and end is not None and 0 <= start < end:
                            words.append({"word": entry["text"], "start": start + offset, "end": end + offset})

    separator = "" if language in ("zh", "ja") else " "
    result = {"text": separator.join(filter(None, text))}
    if word_timestamps:
        result["words"] = words
    return result


def handler(job):
    payload = job.get("input")
    if not isinstance(payload, dict):
        return {"error": "Provide a Runpod input object."}
    encoded = payload.get("audio_base64")
    if not isinstance(encoded, str) or not encoded:
        return {"error": "input.audio_base64 must contain a base64-encoded audio file."}
    if len(encoded) > 4 * ((MAX_AUDIO_BYTES + 2) // 3):
        return {"error": "The audio file exceeds 7 MB for inline Runpod jobs."}
    try:
        audio = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        return {"error": "input.audio_base64 is not valid base64."}
    if len(audio) > MAX_AUDIO_BYTES:
        return {"error": "The audio file exceeds 7 MB for inline Runpod jobs."}

    language = payload.get("language")
    if language is not None and (not isinstance(language, str) or language not in LANGUAGES):
        return {"error": f"language must be omitted or one of {', '.join(sorted(LANGUAGES))}."}
    mode = payload.get("transcript_mode", "verbatim")
    if mode not in ("verbatim", "clean"):
        return {"error": "transcript_mode must be verbatim or clean."}
    timestamps = payload.get("word_timestamps", False)
    if not isinstance(timestamps, bool):
        return {"error": "word_timestamps must be a boolean."}
    try:
        return transcribe(audio, language=language, transcript_mode=mode, word_timestamps=timestamps)
    except subprocess.CalledProcessError:
        return {"error": "Could not decode the audio. Use MP3, WAV, FLAC, OGG, M4A, AAC, or WebM."}
    except Exception:
        logging.exception("Transcription failed")
        return {"error": "Transcription failed. Check the worker logs."}


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
