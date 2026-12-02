# Ambiente di sviluppo: Python 3.12 + PyTorch (solo CPU) + librerie del progetto
FROM mcr.microsoft.com/devcontainers/python:3.12
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt /tmp/requirements.txt
# --use-pep517: seqeval esiste solo come pacchetto sorgente e con il vecchio metodo
# di installazione (setup.py) fallisce; il metodo moderno (PEP 517) funziona
RUN pip install --no-cache-dir --use-pep517 -r /tmp/requirements.txt
