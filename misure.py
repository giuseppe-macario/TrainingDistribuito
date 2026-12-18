"""Misura del tempo e della qualità, comune a tutte le strategie di addestramento.

Parameter server e all-reduce usano lo stesso `Cronometro` e lo stesso formato dei
risultati (`risultato()`), così i loro numeri sono direttamente confrontabili.
"""
import time

from config import VALUTAZIONI_PER_EPOCA
from metriche import valuta_modello
from modello import leggi_pesi


class Cronometro:
    """Misura il tempo di addestramento e, a intervalli regolari, l'F1 sulla validazione.

    Durante la valutazione il cronometro è fermo: si misura solo il tempo di addestramento,
    non quello speso a calcolare l'F1.

    **Argomenti:**

    - `esempi`: dizionario degli esempi (servono il training per contare le frasi e la validazione
      per misurare l'F1).
    - `valutazioni_per_epoca`: quante volte per epoca misurare l'F1.

    **Attributi principali:**

    - `tempo`: tempo di addestramento accumulato finora, in secondi.
    - `storia`: lista di punti (tempo, epoca, F1 validazione), uno per ogni valutazione.
    - `n_frasi`: numero di frasi di training (= frasi di un'epoca).
    """

    def __init__(self, esempi, valutazioni_per_epoca=VALUTAZIONI_PER_EPOCA):
        self.validazione = esempi["validation"]
        self.n_frasi = len(esempi["train"])
        self.ogni = self.n_frasi // valutazioni_per_epoca     # frasi tra due valutazioni
        self.prossima = self.ogni                               # soglia della prossima valutazione
        self.tempo = 0.0
        self.storia = []
        self.inizio = time.perf_counter()                      # il cronometro parte subito

    def riprendi_da(self, elaborate):
        """Dopo la ripresa da un checkpoint, allinea la prossima valutazione all'intervallo regolare."""
        self.prossima = (elaborate // self.ogni + 1) * self.ogni

    def controlla(self, modello, elaborate):
        """Valuta il modello se sono state elaborate abbastanza frasi dall'ultima valutazione.

        **Argomenti:**

        - `modello`: il modello da valutare.
        - `elaborate`: frasi elaborate in totale dall'inizio dell'addestramento.

        **Restituisce:** True se ha eseguito una valutazione, False altrimenti.
        """
        if elaborate < self.prossima:
            return False
        self.valuta(modello, elaborate)
        self.prossima += self.ogni
        return True

    def valuta(self, modello, elaborate):
        """Ferma il cronometro, misura l'F1 sulla validazione, registra il punto, riparte."""
        self.tempo += time.perf_counter() - self.inizio        # ferma il cronometro
        f1 = valuta_modello(modello, self.validazione)["f1"]
        self.storia.append((self.tempo, elaborate / self.n_frasi, f1))
        self.inizio = time.perf_counter()                      # lo fa ripartire

    def concludi(self, modello, elaborate):
        """Ultima valutazione a fine addestramento, se non è appena stata fatta."""
        if not self.storia or self.storia[-1][1] < elaborate / self.n_frasi:
            self.valuta(modello, elaborate)


def risultato(cronometro, modello, esempi, elaborate, calcolo, staleness=0.0):
    """Raccoglie i risultati di un addestramento in un dizionario, uguale per tutte le strategie.

    **Argomenti:**

    - `cronometro`: il `Cronometro` usato durante l'addestramento.
    - `modello`: il modello addestrato (viene valutato sul test set).
    - `esempi`: dizionario degli esempi.
    - `elaborate`: frasi elaborate in totale.
    - `calcolo`: tempo medio, per worker, speso a calcolare gradienti.
    - `staleness`: ritardo medio dei gradienti (solo modalità asincrona).

    **Restituisce:** Dizionario con le chiavi storia, tempo, frasi, calcolo, staleness, test, pesi.
    """
    return {
        "storia": cronometro.storia,      # curva (tempo, epoca, F1 validazione)
        "tempo": cronometro.tempo,        # tempo di addestramento, valutazioni escluse
        "frasi": elaborate,               # frasi elaborate in totale da tutti i worker
        "calcolo": calcolo,               # tempo medio per worker speso a calcolare gradienti
        "staleness": staleness,           # solo asincrono: ritardo medio dei gradienti
        "test": valuta_modello(modello, esempi["test"]),   # metriche finali sul test set
        "pesi": leggi_pesi(modello),      # per salvare il modello addestrato
    }
