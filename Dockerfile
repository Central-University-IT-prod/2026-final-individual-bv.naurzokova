FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y git libgomp1 curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV DVC_ANALYTICS=false
ENV DO_NOT_TRACK=1

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "80"]