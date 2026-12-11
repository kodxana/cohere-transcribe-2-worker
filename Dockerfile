FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    RUNPOD_LOG_LEVEL=INFO
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir runpod==1.10.1 \
    'transformers[torch,audio] @ https://github.com/huggingface/transformers/archive/5cae48904109d566abca842923786e7fd63fd16c.tar.gz'

RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('CohereLabs/cohere-transcribe-2.0', revision='48365bd792a8542f8a833ee468c261106a9dc80d', local_dir='/opt/cohere-transcribe-2', allow_patterns=['model.safetensors', '*config.json', '*tokenizer.json', 'special_tokens_map.json', 'chat_template.jinja', 'README.md'])"
ENV HF_HUB_OFFLINE=1
COPY gpu_alignment.py handler.py NOTICE.md /app/
CMD ["python", "handler.py"]
