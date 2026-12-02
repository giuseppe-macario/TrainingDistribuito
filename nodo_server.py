"""Avvio del parameter server in Docker: i worker si collegano via TCP da altri container.

L'algoritmo è lo stesso della versione locale (`parameter_server.py`): cambia solo il modo
in cui si creano le connessioni. Si lancia con `python nodo_server.py` (lo fa docker compose).

Configurazione tramite variabili d'ambiente (vedi `docker-compose.yml`):
- WORKER: numero di worker da attendere;
- MODALITA: "sincrona" o "asincrona";
- ELASTICO: "1" per proseguire se un worker muore, "0" per fermarsi;
- EPOCHE, LR: durata dell'addestramento e passo di apprendimento;
- CHECKPOINT: file del checkpoint (vuoto = disattivato);
- VALUTAZIONI: valutazioni per epoca (più punti nel grafico dal vivo).
"""
import os
from multiprocessing.connection import Listener

import checkpoint as ckpt
import config
from dati import carica
from parameter_server import parameter_server


def accetta_worker(n):
    """Attende che n worker si colleghino e assegna a ciascuno un numero (registrazione).

    **Restituisce:** Dizionario {id worker: connessione}.
    """
    with Listener(("0.0.0.0", config.PORTA), authkey=config.CHIAVE) as listener:
        print(f"Server in ascolto sulla porta {config.PORTA}, attendo {n} worker...", flush=True)
        connessioni = {}
        for wid in range(n):
            connessioni[wid] = listener.accept()       # si blocca finché un worker non si collega
            connessioni[wid].send((wid, n))            # gli comunica il suo id e quanti sono in tutto
            print(f"  worker {wid} collegato da {listener.last_accepted[0]}", flush=True)
    return connessioni


if __name__ == "__main__":
    n = int(os.environ.get("WORKER", 4))
    modalita = os.environ.get("MODALITA", "sincrona")
    elastico = os.environ.get("ELASTICO", "1") == "1"
    epoche = float(os.environ.get("EPOCHE", config.EPOCHE))
    lr = float(os.environ.get("LR", config.LR))
    file_checkpoint = os.environ.get("CHECKPOINT") or None
    valutazioni = int(os.environ.get("VALUTAZIONI", 4))

    esempi, n_parole = carica()                    # i dati sono già nell'immagine Docker
    if ckpt.worker_attivi(file_checkpoint):        # ripresa dopo un guasto del server:
        n = ckpt.worker_attivi(file_checkpoint)    # aspetta solo i worker ancora vivi
    connessioni = accetta_worker(n)

    print(f"Inizio addestramento: modalità {modalita}, elastico={elastico}, {epoche} epoche", flush=True)
    test = parameter_server(connessioni, esempi, n_parole, modalita, epoche, lr,
                            elastico=elastico, stampa=True, checkpoint=file_checkpoint,
                            valutazioni_per_epoca=valutazioni)["test"]
    # Questa riga viene letta anche dall'interfaccia grafica per il messaggio finale
    print(f"Fine. Test: F1={test['f1']:.3f}  precisione={test['precisione']:.3f}  "
          f"richiamo={test['richiamo']:.3f}", flush=True)
