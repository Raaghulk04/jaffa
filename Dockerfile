FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    JAFFA_DEVICE=cpu \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 jaffa
COPY api.py inference.py simulation.py changes.py match_tensors.py jobs.py schemas.py simulate_chase.py encoder.py dataset.py player_stats.py ./
# Supply these ignored artifacts before building; no training data is copied.
COPY data/encoder_decoder_checkpoint.pt data/matches.db ./data/

USER jaffa
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
