FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/workspace/hf_cache \
    SERVERLESS=true \
    MODEL_PORT=8000 \
    WORKER_PORT=3000 \
    USE_SSL=false \
    REPORT_ADDR=https://run.vast.ai \
    MODEL_LOG_FILE=/opt/workspace/model.log

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    sox \
    libsox-fmt-all \
    ffmpeg \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir -U \
    qwen-tts \
    soundfile \
    fastapi \
    uvicorn \
    vastai \
    pydantic

ARG PRELOAD_MODEL=0
RUN mkdir -p /opt/vast-tts /opt/workspace/hf_cache && \
    if [ "$PRELOAD_MODEL" = "1" ]; then \
        python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign')"; \
    fi

WORKDIR /opt/vast-tts
COPY tts_server.py worker.py start.sh /opt/vast-tts/
RUN sed -i 's/\r$//' /opt/vast-tts/start.sh && chmod +x /opt/vast-tts/start.sh

EXPOSE 3000 8000
CMD ["/bin/bash", "/opt/vast-tts/start.sh"]
