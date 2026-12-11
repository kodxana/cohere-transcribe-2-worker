# Cohere Transcribe 2 on Runpod Serverless

Transcribe a recording into text, with optional word timestamps. The worker runs the full 2.15B-parameter **Cohere Transcribe 2** model on NVIDIA GPUs. The model weights are bundled in the image so workers can load them offline. [Model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) · [Docker Hub image](https://hub.docker.com/r/madiator2011/cohere-transcribe-2-worker/tags)

## Deploy the worker

Create a **queue-based** endpoint using the private **Cohere Transcribe 2** template (`w2rzkmwsrd`). Choose a CUDA 13 host with one NVIDIA GPU with 24 GB of VRAM. Start with zero active workers, one max worker, and a 600-second execution timeout. The template supplies a 25 GB container disk. The worker uses the Runpod queue and needs no app secrets, exposed ports, or mounted volume. [Runpod endpoint configuration](https://docs.runpod.io/serverless/endpoints/endpoint-configurations)

## Transcribe a recording

The worker accepts MP3, WAV, FLAC, OGG, M4A, AAC, and WebM files. Inline jobs accept up to 7 MB of audio to fit Runpod's request limit after base64 encoding. [Runpod job limits](https://docs.runpod.io/serverless/endpoints/operation-reference)

| Input field | Meaning |
|---|---|
| `audio_base64` | Required. Base64-encoded audio file. |
| `language` | Optional. Omit for automatic detection, or use `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, or `zh`. |
| `transcript_mode` | Optional. `verbatim` keeps fillers and repetitions and is the default. `clean` removes them. |
| `word_timestamps` | Optional. Set to `true` for word timings in seconds. |

Create a job payload and submit it using your Runpod API key and endpoint ID.

```bash
python3 -c 'import base64, json, pathlib, sys; print(json.dumps({"input": {"audio_base64": base64.b64encode(pathlib.Path(sys.argv[1]).read_bytes()).decode(), "word_timestamps": True}}))' sample.mp3 > job.json

curl -fsS "https://api.runpod.ai/v2/$ENDPOINT_ID/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" --data-binary @job.json

curl -fsS "https://api.runpod.ai/v2/$ENDPOINT_ID/status/$JOB_ID" \
  -H "Authorization: Bearer $RUNPOD_API_KEY"
```

Set `JOB_ID` to the ID returned by `/run`. When the job is `COMPLETED`, read `output.text`. With word timestamps enabled, the response also includes `output.words`.

```json
{
  "text": "Good morning.",
  "words": [
    {"word": "Good", "start": 0.12, "end": 0.31},
    {"word": "morning.", "start": 0.32, "end": 0.83}
  ]
}
```

## Build and test locally

Run these commands from the repository root with a CUDA-capable Docker environment and the `job.json` from above.

```bash
docker build --platform linux/amd64 -t cohere-transcribe-2-worker:1.0.0 .
docker run --rm --gpus all \
  --mount "type=bind,src=$PWD/job.json,dst=/app/test_input.json,readonly" \
  cohere-transcribe-2-worker:1.0.0
```
