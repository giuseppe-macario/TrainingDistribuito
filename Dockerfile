# Immagine dei nodi (server e worker): stesso codice, cambia solo il comando
FROM python:3.12-slim
WORKDIR /app
# PyTorch in versione solo CPU (molto più leggera di quella con supporto GPU)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
# Solo le librerie che servono ai nodi (niente interfaccia grafica né grafici)
# --use-pep517: necessario per installare seqeval (vedi .devcontainer/Dockerfile)
RUN pip install --no-cache-dir --use-pep517 numpy pandas pyarrow seqeval
COPY *.py .
# Il dataset viene scaricato una volta sola, durante la costruzione dell'immagine
RUN python -c "import dati; dati.scarica()"
