FROM python:3.12-slim-bookworm

# git: the suite fetches its robot models with it. libosmesa6: MuJoCo renders the camera images in software.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libosmesa6 libgl1 \
    && rm -rf /var/lib/apt/lists/*

ENV MUJOCO_GL=osmesa \
    TERNFIELD_ASSETS=/opt/ternfield/assets \
    PYTHONUNBUFFERED=1

COPY suite /opt/ternfield/suite
RUN pip install --no-cache-dir /opt/ternfield/suite /opt/ternfield/suite/adapters/mcp \
    && python -m ternfield.fetch_assets

# Fails the build when the job's scene cannot be built in this image.
RUN python -m ternfield_mcp --task shop_press_start --slot 0 --print-instruction > /dev/null

# The server runs as the agent's user, whoever that is, and writes its records here.
RUN mkdir -p /logs/ternfield && chmod 777 /logs/ternfield

WORKDIR /app
