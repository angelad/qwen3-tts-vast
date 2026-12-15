FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/workspace/hf_cache \
    SERVERLESS=true \
    MODEL_PORT=8000 \
    WORKER_PORT=3000 \
    USE_SSL=false \
    REPORT_ADDR=https://run.vast.ai \
    MODEL_LOG_FILE=/opt/workspace/model.log \
    QWEN_TTS_MODEL=Qwen/Qwen3-TTS-12Hz-1.7B-Base

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libsndfile1 \
    sox \
    libsox-fmt-all \
    ffmpeg \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    faster-qwen3-tts \
    "transformers==5.15.1" \
    soundfile \
    numpy \
    fastapi \
    uvicorn \
    vastai \
    pydantic \
    huggingface-hub

RUN python -c "import inspect, torch, transformers; assert torch.version.cuda, 'CUDA torch missing'; from faster_qwen3_tts import FasterQwen3TTS; print('FasterQwen3TTS OK', torch.__version__, 'cuda=', torch.version.cuda, 'transformers=', transformers.__version__, inspect.signature(FasterQwen3TTS.from_pretrained), inspect.signature(FasterQwen3TTS.generate_voice_clone))"

ARG PRELOAD_MODEL=1
RUN mkdir -p /opt/vast-tts /opt/workspace/hf_cache && \
    if [ "$PRELOAD_MODEL" = "1" ]; then \
        python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-TTS-12Hz-1.7B-Base'); snapshot_download('Qwen/Qwen3-TTS-Tokenizer-12Hz'); print('Preload OK')" && \
        du -sh /opt/workspace/hf_cache && \
        python -c "import inspect, torch; from faster_qwen3_tts import FasterQwen3TTS; sig=inspect.signature(FasterQwen3TTS.from_pretrained).parameters; kw={'dtype': torch.bfloat16}; kw['device']='cpu' if 'device' in sig else None; kw={k:v for k,v in kw.items() if v is not None}; kw.update({'backend':'torch'} if 'backend' in sig else {}); m=FasterQwen3TTS.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-Base', **kw); print('BUILD_LOAD_OK', type(m))"; \
    fi

WORKDIR /opt/vast-tts
COPY tts_server.py worker.py start.sh /opt/vast-tts/
COPY refs /opt/vast-tts/refs
RUN sed -i 's/\r$//' /opt/vast-tts/start.sh && chmod +x /opt/vast-tts/start.sh

EXPOSE 3000 8000
CMD ["/bin/bash", "/opt/vast-tts/start.sh"]
