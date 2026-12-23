"""Dataset CoNLL-2003: download, vocabolario, codifica delle frasi in numeri, sharding.

Ogni frase è una lista di parole, ognuna con la sua etichetta (formato IOB2):

    Apple  CEO  John   Ternus  met  Italian  suppliers  in  Rome   .
    B-ORG  O    B-PER  I-PER   O    B-MISC   O          O   B-LOC  O

`B-` = inizio di un'entità, `I-` = continuazione, `O` = nessuna entità.

Una rete neurale lavora con numeri, non con parole: questo modulo trasforma ogni frase
in tre sequenze di numeri (indici delle parole, forme delle parole, indici delle etichette).
"""
import os
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd

URL = ("https://huggingface.co/datasets/extraordinarylab/conll2003/resolve/"
       "04f70077bb8eafd674d1149d4d37a36cf08c96a2/data/{}-00000-of-00001.parquet")
"""Copia del dataset su Hugging Face, fissata a una versione precisa (commit):
così il progetto usa sempre esattamente gli stessi dati. `{}` = train, validation o test."""

CARTELLA = "dati_conll"
"""Cartella locale in cui vengono salvati i file scaricati."""

PARTI = ("train", "validation", "test")
"""Le tre parti della suddivisione ufficiale di CoNLL-2003."""

ETICHETTE = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
"""Le 9 etichette possibili. La posizione nella lista è il numero usato dal modello."""

PAD = 0
"""Indice di riempimento: allunga le frasi corte fino alla lunghezza della più lunga del batch."""

SCONOSCIUTA = 1
"""Indice delle parole che non sono nel vocabolario."""

IGNORA = -100
"""Etichetta delle posizioni di riempimento: PyTorch le esclude dal calcolo della loss."""

N_FORME = 6
"""Numero di forme possibili: le 5 restituite da `forma()` più il riempimento (0)."""


def scarica():
    """Scarica i tre file del dataset (circa 1 MB in tutto), solo se non sono già presenti."""
    os.makedirs(CARTELLA, exist_ok=True)
    for parte in PARTI:
        file = os.path.join(CARTELLA, f"{parte}.parquet")
        if not os.path.exists(file):
            print(f"Scarico {parte}...")
            urllib.request.urlretrieve(URL.format(parte), file)


def leggi(parte):
    """Legge una parte del dataset dal file parquet.

    **Argomenti:**

    - `parte`: "train", "validation" o "test".

    **Restituisce:** Lista di frasi; ogni frase è una coppia (lista di parole, lista di etichette).
    """
    tabella = pd.read_parquet(os.path.join(CARTELLA, f"{parte}.parquet"))
    return [(list(p), list(e)) for p, e in zip(tabella["tokens"], tabella["ner_tags"])]


def forma(parola):
    """Classifica la "forma" di una parola: maiuscole e cifre sono indizi importanti per
    riconoscere i nomi propri, anche quando la parola non è nel vocabolario.

    **Restituisce:** Un numero da 1 a 5 (lo 0 è riservato al riempimento).
    """
    if any(c.isdigit() for c in parola):
        return 1                 # contiene cifre (es. "2-1", "1996")
    if parola.isupper():
        return 2                 # TUTTO MAIUSCOLO (es. sigle come "EU")
    if parola[0].isupper():
        return 3                 # Iniziale maiuscola (es. "Rome")
    if parola.islower():
        return 4                 # minuscolo (es. "met")
    return 5                     # altro (punteggiatura, simboli)


def crea_vocabolario(frasi, frequenza_minima=2):
    """Assegna un numero intero a ogni parola del training.

    Le parole sono convertite in minuscolo (la maiuscola è già descritta dalla forma).
    Le parole troppo rare vengono escluse: il modello le tratterà come "sconosciute",
    e impara così a gestire anche le parole mai viste.

    **Argomenti:**

    - `frasi`: frasi di training, come restituite da `leggi()`.
    - `frequenza_minima`: quante volte una parola deve comparire per entrare nel vocabolario.

    **Restituisce:** Dizionario {parola: indice}, con gli indici speciali PAD e SCONOSCIUTA.
    """
    conteggi = Counter(p.lower() for parole, _ in frasi for p in parole)
    vocabolario = {"<pad>": PAD, "<sconosciuta>": SCONOSCIUTA}
    for parola, n in conteggi.items():
        if n >= frequenza_minima:
            vocabolario[parola] = len(vocabolario)     # il prossimo numero libero
    return vocabolario


def codifica(frasi, vocabolario):
    """Trasforma le frasi in numeri.

    **Argomenti:**

    - `frasi`: lista di coppie (parole, etichette).
    - `vocabolario`: dizionario creato da `crea_vocabolario()`.

    **Restituisce:** Lista di "esempi"; ogni esempio è una terna di array NumPy della stessa
    lunghezza della frase: (indici delle parole, forme, indici delle etichette).
    """
    esempi = []
    for parole, etichette in frasi:
        esempi.append((
            np.array([vocabolario.get(p.lower(), SCONOSCIUTA) for p in parole]),
            np.array([forma(p) for p in parole]),
            np.array([ETICHETTE.index(e) for e in etichette]),
        ))
    return esempi


def carica():
    """Scarica (se serve) e prepara tutto il dataset.

    Il vocabolario si costruisce solo sul training: validazione e test devono simulare
    testi nuovi, quindi le loro parole non possono influenzare il modello.

    **Restituisce:** Coppia (esempi, n_parole): `esempi` è un dizionario
    {"train"/"validation"/"test": lista di esempi}; `n_parole` è la dimensione del vocabolario.
    """
    scarica()
    frasi = {parte: leggi(parte) for parte in PARTI}
    vocabolario = crea_vocabolario(frasi["train"])
    esempi = {parte: codifica(frasi[parte], vocabolario) for parte in PARTI}
    return esempi, len(vocabolario)


def mini_batch(esempi, dimensione, seme):
    """Generatore infinito di mini-batch, cioè di piccoli gruppi di frasi.

    Le frasi vengono rimescolate a ogni passaggio completo; i batch hanno sempre la stessa
    dimensione (a cavallo tra due passaggi si prendono frasi da entrambi).

    **Argomenti:**

    - `esempi`: frasi codificate da cui pescare (di solito lo shard di un worker).
    - `dimensione`: numero di frasi per mini-batch.
    - `seme`: seme del generatore casuale (stesso seme = stessa sequenza di batch).

    **Restituisce:** Un generatore: ogni `next()` produce una lista di `dimensione` esempi.
    """
    rng = np.random.default_rng(seme)
    indici = []                                        # coda di indici ancora da usare
    while True:
        while len(indici) < dimensione:
            indici.extend(rng.permutation(len(esempi)))   # aggiunge un nuovo passaggio mescolato
        scelti, indici = indici[:dimensione], indici[dimensione:]
        yield [esempi[i] for i in scelti]


def crea_shard(esempi, n, seme=0):
    """Divide le frasi in n parti di dimensione (quasi) uguale, una per worker (Sharding pattern).

    Le frasi vengono prima mescolate, così ogni shard è un campione rappresentativo.
    Con lo stesso seme, ogni processo ottiene esattamente la stessa suddivisione.

    **Argomenti:**

    - `esempi`: frasi codificate da dividere.
    - `n`: numero di shard (= numero di worker).
    - `seme`: seme del mescolamento.

    **Restituisce:** Lista di n liste di esempi.
    """
    ordine = np.random.default_rng(seme).permutation(len(esempi))
    return [[esempi[i] for i in parte] for parte in np.array_split(ordine, n)]
