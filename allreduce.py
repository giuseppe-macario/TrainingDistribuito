"""All-reduce (Collective Communication pattern): nessun server centrale.

Ogni processo ha una copia completa del modello e il proprio shard di dati. A ogni passo:
1. calcola il gradiente sul proprio mini-batch;
2. ALL-REDUCE: tutti i processi si scambiano i gradienti e ottengono la loro media;
3. ognuno aggiorna la propria copia: essendo partiti uguali, restano tutti identici.

La comunicazione usa `torch.distributed` con il backend "gloo", adatto alla CPU.
"""
import multiprocessing as mp
import socket
import time

import torch
import torch.distributed as dist

from config import BATCH, EPOCHE, LR
from dati import crea_shard, mini_batch
from misure import Cronometro, risultato
from modello import applica_gradiente, crea_modello, gradiente


def media_tra_processi(tensori, n):
    """Calcola la media dei tensori tra tutti i processi.

    `dist.all_reduce` sostituisce ogni tensore con la SOMMA dei tensori corrispondenti
    di tutti i processi; dividendo per n si ottiene la media. Tutti i processi devono
    chiamare questa funzione nello stesso momento, altrimenti restano in attesa.

    **Argomenti:**

    - `tensori`: lista di tensori PyTorch (vengono modificati).
    - `n`: numero di processi.

    **Restituisce:** Lista di array NumPy con le medie.
    """
    for x in tensori:
        dist.all_reduce(x)
    return [(x / n).numpy() for x in tensori]


def processo(rank, n, esempi, n_parole, epoche, batch, lr, seme, porta, coda_risultati):
    """Codice eseguito da ciascuno degli n processi.

    **Argomenti:**

    - `rank`: numero del processo (0, 1, ..., n-1). Il processo 0 misura e valuta.
    - `n`: numero totale di processi.
    - `esempi, n_parole, epoche, batch, lr, seme`: come in `addestra_allreduce()`.
    - `porta`: porta TCP su cui i processi si incontrano per formare il gruppo.
    - `coda_risultati`: coda in cui il processo 0 mette i risultati finali.
    """
    torch.set_num_threads(1)                             # un processo = un core
    # Tutti i processi si collegano allo stesso indirizzo per formare un gruppo di n membri
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{porta}", rank=rank, world_size=n)
    modello = crea_modello(n_parole, seme)               # stesso seme: copie iniziali identiche
    torch.manual_seed(seme + rank)                       # seme diverso per il dropout
    ottimizzatore = torch.optim.Adam(modello.parameters(), lr=lr)
    shard = crea_shard(esempi["train"], n, seme)[rank]   # ognuno prende il suo pezzo di dati
    batch_successivo = mini_batch(shard, batch // n, seme + rank)
    cronometro = Cronometro(esempi)                      # lo usa solo il processo 0
    frasi_totali, elaborate, calcolo = epoche * cronometro.n_frasi, 0, 0.0

    while elaborate < frasi_totali:
        inizio = time.perf_counter()
        g = gradiente(modello, next(batch_successivo))
        calcolo += time.perf_counter() - inizio          # solo il calcolo, senza comunicazione
        media = media_tra_processi([torch.from_numpy(x) for x in g], n)
        applica_gradiente(modello, ottimizzatore, media)
        elaborate += batch                               # frasi elaborate in totale da tutti
        if rank == 0:
            cronometro.controlla(modello, elaborate)

    calcolo = media_tra_processi([torch.tensor([calcolo])], n)[0][0]   # media tra i processi
    if rank == 0:
        cronometro.concludi(modello, elaborate)
        coda_risultati.put(risultato(cronometro, modello, esempi, elaborate, float(calcolo)))
    dist.destroy_process_group()


def porta_libera():
    """Chiede al sistema operativo una porta TCP libera (per non scontrarsi con altre esecuzioni)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))                         # porta 0 = "scegline una libera"
        return s.getsockname()[1]


def addestra_allreduce(esempi, n_parole, n_worker, epoche=EPOCHE, batch=BATCH, lr=LR, seme=0):
    """Addestra il modello con n_worker processi che si scambiano i gradienti con l'all-reduce.

    **Argomenti:**

    - `esempi`: dizionario degli esempi (train, validation, test).
    - `n_parole`: dimensione del vocabolario.
    - `n_worker`: numero di processi.
    - `epoche`: passaggi completi sul training.
    - `batch`: batch globale (ogni processo ne elabora batch/n_worker).
    - `lr`: passo di apprendimento.
    - `seme`: seme casuale.

    **Restituisce:** Il dizionario dei risultati (vedi `misure.risultato()`), prodotto dal processo
    0.
    """
    coda_risultati, porta = mp.Queue(), porta_libera()
    processi = [mp.Process(target=processo, args=(
        rank, n_worker, esempi, n_parole, epoche, batch, lr, seme, porta, coda_risultati))
        for rank in range(n_worker)]
    for p in processi:
        p.start()
    risultati = coda_risultati.get()                     # attende i risultati del processo 0
    for p in processi:
        p.join()
    return risultati
