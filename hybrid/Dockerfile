FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY hybrid/requirements-vps.txt /app/requirements.txt
RUN pip install --no-cache-dir --pre -r /app/requirements.txt \
    && pip install --no-cache-dir --no-deps \
       "voice-recv-dave @ git+https://github.com/omarthailand2231/voice-recv-dave@bd6e5e956d0ce626e6f7da234890891cba3e9b87"

COPY discord_bot /app/discord_bot

CMD ["python", "-u", "discord_bot/bot.py"]
