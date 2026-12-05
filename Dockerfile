FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["sh", "-c", "pytest -v && python -c \"from validator import run_mutation_suite; r = run_mutation_suite(); print('Mutants killed:', r['mutants_killed'], '/', r['total_mutants'])\""]