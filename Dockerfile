FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pytest -v

CMD ["python", "cli.py", "run-all", "--count", "9", "--difficulty", "hard", "--dry-run"]