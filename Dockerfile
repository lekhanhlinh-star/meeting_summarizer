FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/usr/local/cuda/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    default-mysql-client \
    ffmpeg \
    git \
    python3-pip \
    python3.10 \
    python3.10-dev \
    python3.10-venv \
    software-properties-common \
    pkg-config \
    libavdevice-dev \
    libavfilter-dev \
    libavformat-dev \
    libavcodec-dev \
    libswresample-dev \
    libswscale-dev \
    libavutil-dev && \
    ln -sf python3.10 /usr/bin/python && \
    ln -sf pip3 /usr/bin/pip && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /chatbot_healthcare

COPY requirements.txt .

# ⚡️ Fix: lock torch + torchaudio versions compatible with whisperx/pyannote
RUN pip install --no-cache-dir torch==2.0.1 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

# Install other deps
RUN pip install --no-cache-dir -r requirements.txt

# Install Ollama
RUN curl -fsSL https://ollama.com/install.sh | sh


RUN pip install --no-cache-dir numpy==1.26.4 pandas==2.2.2


# # Test load model (sẽ chạy OK vì torchaudio version đã khớp)
# RUN python -c "import whisperx; whisperx.load_model('LinhKL2002/taiwanese_asr', device='cpu', compute_type='int8')"

# Start Ollama service temporarily and pull models during build
RUN ollama serve & \
    OLLAMA_PID=$! && \
    echo "Waiting for Ollama server to start..." && \
    while ! curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; do \
        sleep 2; \
    done && \
    echo "Ollama server is ready! Pulling models..." && \
    ollama pull mistral-small3.1 && \
    echo "Models pulled successfully!" && \
    ollama pull llama-3.2 && \
    kill $OLLAMA_PID && \
    wait $OLLAMA_PID 2>/dev/null || true

COPY . .
RUN chmod +x entrypoint.sh
RUN ollama serve & \
    OLLAMA_PID=$! && \
    echo "Checking if mistral-small3.1 model exists..." && \
    while ! curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; do \
        sleep 2; \
    done && \
    curl -s http://127.0.0.1:11434/api/tags | grep mistral-small3.1 || (echo "❌ Model mistral-small3.1 not found!" && exit 1) && \
    kill $OLLAMA_PID && \
    wait $OLLAMA_PID 2>/dev/null || true

ENTRYPOINT ["./entrypoint.sh"]
