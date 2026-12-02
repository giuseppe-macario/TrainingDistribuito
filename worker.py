"""Worker del parameter server: calcola gradienti sul proprio shard di dati.

Il worker comunica con il server tramite una connessione che offre `send()` e `recv()`:
una Pipe nella versione locale, un socket TCP nella versione Docker. Il codice è lo stesso.

Ciclo di lavoro:
1. PULL: riceve dal server i pesi aggiornati;
2. calcola il gradiente su un mini-batch del proprio shard;
3. PUSH: invia il gradiente al server.
"""
import os
import time

import torch

from dati import mini_batch
from modello import crea_modello, gradiente, scrivi_pesi


def worker(conn, wid, n_worker, shard, n_parole, batch, seme=0, ritardo=0.0, guasto_al_passo=None):
    """Esegue il ciclo di lavoro del worker finché il server non comunica la fine (None).

    **Argomenti:**

    - `conn`: connessione verso il server (Pipe o socket TCP).
    - `wid`: numero identificativo del worker (0, 1, 2...).
    - `n_worker`: numero totale di worker; ognuno elabora batch/n_worker frasi per passo.
    - `shard`: la parte di frasi di training assegnata a questo worker.
    - `n_parole`: dimensione del vocabolario (serve per creare il modello).
    - `batch`: batch globale.
    - `seme`: seme casuale; ogni worker usa seme + wid, per avere ordini dei dati diversi.
    - `ritardo`: secondi di attesa aggiunti a ogni passo, per simulare una macchina lenta.
    - `guasto_al_passo`: se indicato, il worker muore di colpo a quel passo (guasto simulato).

    Ogni messaggio inviato al server è la quintupla
    (wid, versione dei pesi usati, gradiente, frasi elaborate, secondi di calcolo).
    """
    torch.set_num_threads(1)                            # un worker = un core
    modello = crea_modello(n_parole)                    # i pesi veri arrivano dal server
    torch.manual_seed(seme + wid)                       # seme diverso per il dropout di ogni worker
    batch_successivo = mini_batch(shard, batch // n_worker, seme + wid)
    passo = 0
    while (messaggio := conn.recv()) is not None:       # None = fine addestramento
        pesi, versione = messaggio                      # PULL: pesi aggiornati dal server
        if passo == guasto_al_passo:
            os._exit(1)                                 # guasto simulato: il processo muore di colpo
        scrivi_pesi(modello, pesi)
        esempi = next(batch_successivo)
        inizio = time.perf_counter()
        g = gradiente(modello, esempi)
        calcolo = time.perf_counter() - inizio          # solo il calcolo, senza comunicazione
        time.sleep(ritardo)                             # simula una macchina lenta (straggler)
        conn.send((wid, versione, g, len(esempi), calcolo))   # PUSH del gradiente
        passo += 1
