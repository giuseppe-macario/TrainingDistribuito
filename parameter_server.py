"""Parameter server: custodisce il modello "ufficiale" e lo aggiorna con i gradienti dei worker.

Il server non sa se i worker sono processi locali o container in rete: comunica solo
tramite connessioni con `send()` e `recv()` (Pipe in locale, socket TCP in Docker).
Se un worker muore, la sua connessione si chiude e il server se ne accorge.

Due modalità:
- **sincrona**: il server aspetta un gradiente da ogni worker (barriera), ne fa la media
  e aggiorna i pesi una volta; poi invia a tutti i pesi nuovi;
- **asincrona**: il server aggiorna i pesi appena arriva un gradiente e rimanda i pesi
  nuovi solo a quel worker, senza aspettare gli altri.
"""
import os
from multiprocessing.connection import wait

import numpy as np
import torch

import checkpoint as ckpt
from config import EPOCHE, LR, VALUTAZIONI_PER_EPOCA
from misure import Cronometro, risultato
from modello import applica_gradiente, crea_modello, leggi_pesi


def ricevi(connessioni):
    """Attende che almeno un worker abbia scritto e restituisce i messaggi arrivati.

    Se la connessione di un worker si è chiusa (worker morto), lo toglie dal dizionario:
    è così che il server rileva i guasti.

    **Argomenti:**

    - `connessioni`: dizionario {id worker: connessione}; viene modificato in caso di guasto.

    **Restituisce:** Lista dei messaggi ricevuti (può essere vuota se l'unico evento è stato un
    guasto).
    """
    pronte = wait(list(connessioni.values()))          # si blocca finché qualcuno non scrive (o muore)
    messaggi = []
    for wid in [w for w, c in connessioni.items() if c in pronte]:
        try:
            messaggi.append(connessioni[wid].recv())
        except (EOFError, OSError):                    # connessione chiusa = worker morto
            print(f"   ! worker {wid}: connessione persa, rilevato guasto", flush=True)
            del connessioni[wid]
    return messaggi


def invia(connessioni, wid, messaggio):
    """Invia un messaggio a un worker; se nel frattempo è morto, lo toglie dal dizionario."""
    try:
        connessioni[wid].send(messaggio)
    except OSError:                                    # il worker è morto nel frattempo
        connessioni.pop(wid, None)


def parameter_server(connessioni, esempi, n_parole, modalita="sincrona", epoche=EPOCHE, lr=LR,
                     seme=0, elastico=True, stampa=False, checkpoint=None,
                     valutazioni_per_epoca=VALUTAZIONI_PER_EPOCA):
    """Esegue l'addestramento dal lato del server.

    **Argomenti:**

    - `connessioni`: dizionario {id worker: connessione}, già aperte.
    - `esempi`: dizionario degli esempi (train, validation, test).
    - `n_parole`: dimensione del vocabolario.
    - `modalita`: "sincrona" o "asincrona".
    - `epoche`: passaggi completi sul training.
    - `lr`: passo di apprendimento dell'ottimizzatore Adam.
    - `seme`: seme per i pesi iniziali del modello.
    - `elastico`: se True, quando un worker muore si prosegue con gli altri; se False, il server si
      ferma (come un sistema sincrono senza tolleranza ai guasti).
    - `stampa`: se True, stampa l'avanzamento a ogni valutazione (usato nella versione Docker).
    - `checkpoint`: file in cui salvare lo stato per la ripresa dopo un guasto (None = nessuno).
    - `valutazioni_per_epoca`: quante volte per epoca misurare l'F1 sulla validazione.

    **Restituisce:** Il dizionario dei risultati (vedi `misure.risultato()`).

    Ogni messaggio ricevuto da un worker è la quintupla
    (wid, versione dei pesi usati, gradiente, frasi elaborate, secondi di calcolo).
    """
    torch.set_num_threads(1)                           # anche il server usa un solo core
    modello = crea_modello(n_parole, seme)             # il modello "ufficiale"
    ottimizzatore = torch.optim.Adam(modello.parameters(), lr=lr)
    n_worker = len(connessioni)
    cronometro = Cronometro(esempi, valutazioni_per_epoca)
    frasi_totali = epoche * cronometro.n_frasi
    elaborate, versione = 0, 0                         # versione = numero di aggiornamenti dei pesi
    if checkpoint:                                     # ripresa dopo un guasto del server
        elaborate, versione = ckpt.carica(checkpoint, modello, ottimizzatore)
        if elaborate:
            cronometro.riprendi_da(elaborate)
            print(f"   Ripreso dal checkpoint: epoca {elaborate / cronometro.n_frasi:.2f}", flush=True)
    calcolo = {wid: 0.0 for wid in connessioni}        # tempo di calcolo di ogni worker
    ritardi = []                                       # staleness dei gradienti (asincrono)

    for wid in list(connessioni):
        invia(connessioni, wid, (leggi_pesi(modello), versione))   # tutti partono dagli stessi pesi
    attivi = len(connessioni)

    while elaborate < frasi_totali and connessioni:
        if modalita == "sincrona":
            # BARRIERA: aspetta un gradiente da ogni worker vivo, poi fa la media
            attesi, ricevuti = set(connessioni), []
            while attesi & set(connessioni):           # finché manca qualcuno ancora vivo
                for wid, _, g, n, t in ricevi(connessioni):
                    attesi.discard(wid)
                    ricevuti.append(g)
                    calcolo[wid] += t
                    elaborate += n
            if len(connessioni) < n_worker and not elastico:
                print("   ! senza elasticità il server resta bloccato: stop", flush=True)
                break
            if ricevuti:
                # media dei gradienti, gruppo di pesi per gruppo di pesi
                applica_gradiente(modello, ottimizzatore, [np.mean(g, axis=0) for g in zip(*ricevuti)])
                versione += 1
            pesi = leggi_pesi(modello)
            for wid in list(connessioni):              # tutti ricevono gli stessi pesi nuovi
                invia(connessioni, wid, (pesi, versione))
        else:
            # ASINCRONA: applica subito ogni gradiente, senza aspettare gli altri
            for wid, versione_letta, g, n, t in ricevi(connessioni):
                ritardi.append(versione - versione_letta)   # aggiornamenti avvenuti nel frattempo
                calcolo[wid] += t
                elaborate += n
                applica_gradiente(modello, ottimizzatore, g)
                versione += 1
                invia(connessioni, wid, (leggi_pesi(modello), versione))   # solo a chi ha finito

        valutato = cronometro.controlla(modello, elaborate)
        if checkpoint and (valutato or len(connessioni) < attivi):   # a ogni valutazione o guasto
            ckpt.salva(checkpoint, modello, ottimizzatore, elaborate, versione, len(connessioni))
        attivi = len(connessioni)
        if valutato and stampa:
            _, epoca, f1 = cronometro.storia[-1]
            print(f"t={cronometro.tempo:6.1f}s  epoca={epoca:4.2f}  worker attivi={len(connessioni)}  "
                  f"F1 validazione={f1:.3f}", flush=True)

    cronometro.concludi(modello, elaborate)
    if checkpoint and elaborate >= frasi_totali and os.path.exists(checkpoint):
        os.remove(checkpoint)                          # addestramento completato: si riparte da zero
    for wid in list(connessioni):
        invia(connessioni, wid, None)                  # segnale di fine
    return risultato(cronometro, modello, esempi, elaborate,
                     calcolo=float(np.mean(list(calcolo.values()))),
                     staleness=float(np.mean(ritardi)) if ritardi else 0.0)
