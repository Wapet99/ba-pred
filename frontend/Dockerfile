# Dockerfile for CLI frontend
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY cli.py .

#EXPOSE 3000
ENTRYPOINT [ "python", "cli.py" ]