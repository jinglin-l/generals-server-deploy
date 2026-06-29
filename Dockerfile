# HF Spaces (Docker SDK) — long-lived FastAPI server for the generals.io model.
FROM python:3.12-slim

# HF Spaces run the container as a non-root user with UID 1000.
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    GENERALS_MODEL_DIR=/home/user/app \
    PYTHONUNBUFFERED=1

WORKDIR /home/user/app

# CPU-only torch first (a few hundred MB, vs ~2 GB for the default CUDA wheel).
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

# HF routes external HTTPS traffic to app_port (set in README.md) -> this port.
EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
