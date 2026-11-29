FROM python:3.11-slim

WORKDIR /app
COPY wideforge/ wideforge/
COPY pyproject.toml README.md LICENSE ./

ENV PYTHONUNBUFFERED=1

EXPOSE 8000
ENTRYPOINT ["python", "-m", "wideforge", "serve", "--host", "0.0.0.0", "--port", "8000"]
