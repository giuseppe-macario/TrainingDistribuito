"""Metriche ufficiali di CoNLL: precisione, richiamo e F1 a livello di ENTITÀ.

Il calcolo è fatto con seqeval, la libreria di riferimento per la NER, che applica
le stesse regole dello script ufficiale di CoNLL. Un'entità conta come corretta solo
se sono giusti sia i confini sia il tipo: "Banca Centrale" al posto di
"Banca Centrale Europea" è un errore.

- **precisione**: tra le entità trovate dal modello, quante sono giuste;
- **richiamo**: tra le entità vere, quante sono state trovate;
- **F1**: media armonica delle due, cioè un unico numero che le riassume.
"""
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.metrics.sequence_labeling import get_entities

from modello import etichette_vere, predici


def entita(etichette):
    """Estrae le entità da una sequenza di etichette IOB2.

    Esempio: ["B-PER", "I-PER", "O", "B-LOC"] → {(0, 2, "PER"), (3, 4, "LOC")}

    **Argomenti:**

    - `etichette`: lista di etichette di una frase.

    **Restituisce:** Insieme di terne (indice di inizio, indice di fine escluso, tipo).
    """
    # seqeval restituisce (tipo, inizio, fine inclusa): convertiamo nel formato di Python (fine esclusa)
    return {(inizio, fine + 1, tipo) for tipo, inizio, fine in get_entities(etichette)}


def valuta(vere, predette):
    """Confronta le etichette previste con quelle vere.

    **Argomenti:**

    - `vere`: liste di etichette corrette, una per frase.
    - `predette`: liste di etichette previste dal modello, una per frase.

    **Restituisce:** Dizionario con precisione, richiamo, f1 e f1_per_tipo ({"LOC": ..., "MISC":
    ..., "ORG": ..., "PER": ...}). zero_division=0: se il modello non trova nulla, vale 0.
    """
    per_tipo = classification_report(vere, predette, output_dict=True, zero_division=0)
    return {
        "precisione": float(precision_score(vere, predette, zero_division=0)),
        "richiamo": float(recall_score(vere, predette, zero_division=0)),
        "f1": float(f1_score(vere, predette, zero_division=0)),
        "f1_per_tipo": {tipo: float(valori["f1-score"]) for tipo, valori in sorted(per_tipo.items())
                        if "avg" not in tipo},     # escluse le righe di media del rapporto
    }


def valuta_modello(modello, esempi):
    """Fa prevedere al modello le etichette delle frasi e le confronta con quelle vere.

    **Restituisce:** Lo stesso dizionario di `valuta()`.
    """
    return valuta(etichette_vere(esempi), predici(modello, esempi))
