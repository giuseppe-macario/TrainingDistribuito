"""Avvio di un worker in Docker: si collega al server via TCP e prende il proprio shard.

L'algoritmo è lo stesso della versione locale (`worker.py`). Se il server cade, il worker
aspetta che riparta e si ricollega (il server riprende dal checkpoint).
Si lancia con `python nodo_worker.py` (lo fa docker compose).

Variabili d'ambiente (vedi `docker-compose.yml`):
- SERVER: nome di rete del server (in docker compose, il nome del servizio: "server");
- BATCH: batch globale;
- RITARDO: secondi di attesa aggiuntivi a ogni passo;
- LENTO: id del worker da rendere 10 volte più lento (straggler).
"""
import os
import time
from multiprocessing.connection import Client

import config
from dati import carica, crea_shard
from worker import worker


def collegati(server):
    """Riprova ogni secondo finché il server non risponde (all'avvio o dopo un suo guasto).

    **Restituisce:** La connessione aperta verso il server.
    """
    while True:
        try:
            return Client((server, config.PORTA), authkey=config.CHIAVE)
        except OSError:                            # server non ancora pronto (o appena caduto)
            time.sleep(1)


if __name__ == "__main__":
    server = os.environ.get("SERVER", "localhost")
    batch = int(os.environ.get("BATCH", config.BATCH))

    esempi, n_parole = carica()                    # i dati sono già nell'immagine Docker
    while True:                                    # un giro per ogni (ri)collegamento al server
        conn = collegati(server)
        wid, n = conn.recv()                       # il server assegna id e numero di worker
        shard = crea_shard(esempi["train"], n)[wid]   # stesso seme ovunque: ognuno prende il suo pezzo
        ritardo = float(os.environ.get("RITARDO", 0))
        if os.environ.get("LENTO") == str(wid):
            ritardo = ritardo * 10 or 0.1          # 10 volte più lento (0,1 s se RITARDO è 0)
        print(f"Worker {wid}/{n}: shard di {len(shard)} frasi, ritardo {ritardo}s", flush=True)
        try:
            worker(conn, wid, n, shard, n_parole, batch, ritardo=ritardo)
            break                                  # il server ha comunicato la fine
        except (EOFError, OSError):                # connessione caduta: il server è morto
            print(f"Worker {wid}: server non raggiungibile, attendo che riparta...", flush=True)
    print("Worker: fine", flush=True)
