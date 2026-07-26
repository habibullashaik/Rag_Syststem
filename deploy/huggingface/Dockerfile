# Dockerfile variant for Hugging Face Spaces (Docker SDK).
#
# Differences from the root Dockerfile (which targets Render/local/docker-compose):
#   - Listens on port 7860 (HF Spaces' required port)
#   - Runs as UID 1000 with HOME=/home/user (HF Spaces' required user layout,
#     needed so the embedding/reranker model cache and Chroma dir are writable)
#
# Deployment: this file must be copied to the ROOT of your Hugging Face Space
# repo as `Dockerfile` (Spaces doesn't support a custom Dockerfile path the way
# Render does). See deploy/huggingface/README.md for the full walkthrough.

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces runs containers as this specific non-root UID.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=user app ./app
COPY --chown=user scripts ./scripts
COPY --chown=user frontend ./frontend

# Chroma persists here. Note: like Render's free tier, Spaces' filesystem is
# ephemeral by default — this survives restarts within a running Space, but
# resets on rebuild/sleep-wake unless you attach paid persistent storage.
RUN mkdir -p /home/user/app/chroma_db

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
