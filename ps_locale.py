"""Avvio del parameter server con i worker in processi locali, collegati tramite Pipe.

È la versione usata per gli esperimenti di misura. L'algoritmo vero e proprio sta in
`parameter_server.py` e `worker.py`: questo modulo si limita a creare i processi e le
connessioni tra loro.
"""
import multiprocessing as mp

from config import BATCH, EPOCHE, LR
from dati import crea_shard
from parameter_server import parameter_server
from worker import worker


def addestra_ps(esempi, n_parole, n_worker, modalita="sincrona", epoche=EPOCHE, batch=BATCH, lr=LR,
                seme=0, lenti=None, guasti=None, elastico=True):
    """Addestra il modello con un parameter server e n_worker processi locali.

    **Argomenti:**

    - `esempi`: dizionario degli esempi (train, validation, test).
    - `n_parole`: dimensione del vocabolario.
    - `n_worker`: numero di worker.
    - `modalita`: "sincrona" o "asincrona".
    - `epoche`: passaggi completi sul training.
    - `batch`: batch globale.
    - `lr`: passo di apprendimento.
    - `seme`: seme casuale (pesi iniziali, shard, ordine dei dati, dropout).
    - `lenti`: dizionario {id worker: secondi di ritardo per passo}, per simulare macchine lente.
    - `guasti`: dizionario {id worker: passo in cui il worker muore}, per simulare guasti.
    - `elastico`: se True il server prosegue senza i worker morti, altrimenti si ferma.

    **Restituisce:** Il dizionario dei risultati (vedi `misure.risultato()`).
    """
    lenti, guasti = lenti or {}, guasti or {}
    connessioni, processi = {}, []
    for wid, shard in enumerate(crea_shard(esempi["train"], n_worker, seme)):
        lato_server, lato_worker = mp.Pipe()           # un canale a due capi per ogni worker
        p = mp.Process(target=worker, daemon=True, args=(
            lato_worker, wid, n_worker, shard, n_parole, batch, seme, lenti.get(wid, 0), guasti.get(wid)))
        p.start()
        lato_worker.close()        # il server tiene solo il suo lato: se il worker muore, la Pipe si chiude
        connessioni[wid] = lato_server
        processi.append(p)

    risultati = parameter_server(connessioni, esempi, n_parole, modalita, epoche, lr, seme, elastico)
    for p in processi:                                 # attende la chiusura dei worker
        p.join(timeout=2)
        if p.is_alive():
            p.terminate()                              # per sicurezza, se uno non si chiude da solo
    return risultati
