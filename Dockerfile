FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV MPLBACKEND=Agg

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run full unit, visual validation & mutation test suite during image build
RUN pytest -v

# Default container command executes the complete reproducible pipeline
CMD ["python", "cli.py", "reproduce"]