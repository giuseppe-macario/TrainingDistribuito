"""Modello BiLSTM per la NER, più le funzioni comuni usate da worker, server e all-reduce.

Per ogni parola il modello riceve la parola stessa e la sua "forma" (maiuscole, cifre...).
La LSTM bidirezionale legge la frase da sinistra a destra E da destra a sinistra, così per
decidere l'etichetta di una parola usa sia il contesto che precede sia quello che segue.

Le funzioni di questo modulo scambiano pesi e gradienti come liste di array NumPy, un
formato semplice da inviare tra processi (Pipe) o tra macchine (socket TCP).
"""
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from dati import ETICHETTE, IGNORA, N_FORME, PAD


class BiLSTM(nn.Module):
    """Rete per la NER: vettori di parole e forme → LSTM bidirezionale → punteggi delle etichette.

    **Argomenti:**

    - `n_parole`: dimensione del vocabolario.
    - `dim_parola`: lunghezza del vettore che rappresenta ogni parola.
    - `dim_forma`: lunghezza del vettore che rappresenta ogni forma.
    - `dim_nascosta`: dimensione dello stato interno della LSTM, per ciascuna direzione.
    """

    def __init__(self, n_parole, dim_parola=64, dim_forma=8, dim_nascosta=64):
        super().__init__()
        # Embedding = tabella che associa a ogni indice un vettore di numeri imparato durante
        # l'addestramento. È la parte più grande del modello (circa il 90% dei parametri).
        self.parole = nn.Embedding(n_parole, dim_parola, padding_idx=PAD)   # parola -> vettore
        self.forme = nn.Embedding(N_FORME, dim_forma, padding_idx=PAD)      # forma -> vettore
        self.lstm = nn.LSTM(dim_parola + dim_forma, dim_nascosta,
                            batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.5)       # spegne a caso metà dei valori: riduce l'overfitting
        self.uscita = nn.Linear(2 * dim_nascosta, len(ETICHETTE))   # un punteggio per etichetta

    def forward(self, parole, forme, lunghezze):
        """Calcola i punteggi delle etichette per ogni parola di ogni frase del batch.

        **Argomenti:**

        - `parole, forme`: tensori (n_frasi, lunghezza_massima) di indici.
        - `lunghezze`: lunghezza reale di ogni frase (senza riempimento).

        **Restituisce:** Tensore (n_frasi, lunghezza_massima, 9): un punteggio per ogni etichetta.
        """
        # Ogni parola diventa un unico vettore: vettore della parola + vettore della forma
        x = self.dropout(torch.cat([self.parole(parole), self.forme(forme)], dim=-1))
        # "pack": la LSTM salta le posizioni di riempimento delle frasi più corte
        x = pack_padded_sequence(x, lunghezze, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(x)
        h, _ = pad_packed_sequence(h, batch_first=True)   # torna al formato rettangolare
        return self.uscita(self.dropout(h))


def crea_modello(n_parole, seme=0):
    """Crea un nuovo modello con pesi iniziali casuali.

    Con lo stesso seme, processi diversi creano modelli identici: è così che, nell'all-reduce,
    tutte le copie del modello partono uguali.
    """
    torch.manual_seed(seme)
    return BiLSTM(n_parole)


def prepara_batch(esempi):
    """Allinea frasi di lunghezza diversa in tensori rettangolari, riempiendo con zeri.

    **Argomenti:**

    - `esempi`: lista di terne (parole, forme, etichette) prodotte da `dati.codifica()`.

    **Restituisce:** Quaterna di tensori (parole, forme, lunghezze, etichette). Nelle posizioni di
    riempimento le etichette valgono IGNORA, così non contano nella loss.
    """
    lunghezze = torch.tensor([len(p) for p, _, _ in esempi])
    n, massima = len(esempi), int(lunghezze.max())
    parole = torch.zeros(n, massima, dtype=torch.long)
    forme = torch.zeros(n, massima, dtype=torch.long)
    etichette = torch.full((n, massima), IGNORA, dtype=torch.long)
    for i, (p, f, e) in enumerate(esempi):           # copia ogni frase nella sua riga
        parole[i, :len(p)], forme[i, :len(p)], etichette[i, :len(p)] = (
            torch.from_numpy(p), torch.from_numpy(f), torch.from_numpy(e))
    return parole, forme, lunghezze, etichette


def gradiente(modello, esempi):
    """Calcola il gradiente della loss su un mini-batch: è il lavoro di ogni worker.

    Il gradiente indica in che direzione modificare ogni peso per ridurre l'errore.
    La loss è la cross-entropy: penalizza le probabilità basse assegnate all'etichetta giusta.

    **Argomenti:**

    - `modello`: copia locale del modello, con i pesi ricevuti dal server.
    - `esempi`: mini-batch di frasi codificate.

    **Restituisce:** Lista di array NumPy, uno per ogni gruppo di pesi del modello (copie
    indipendenti).
    """
    modello.train()                                   # attiva il dropout
    parole, forme, lunghezze, etichette = prepara_batch(esempi)
    punteggi = modello(parole, forme, lunghezze)
    # flatten: tutte le parole di tutte le frasi in un'unica lista, come richiesto da cross_entropy
    loss = nn.functional.cross_entropy(punteggi.flatten(0, 1), etichette.flatten(),
                                       ignore_index=IGNORA)
    modello.zero_grad()                               # azzera i gradienti del passo precedente
    loss.backward()                                   # calcola i gradienti (backpropagation)
    return [p.grad.numpy().copy() for p in modello.parameters()]


def righe_usate(esempi):
    """Restituisce le righe della tabella delle parole che servono per un mini-batch.

    Sono gli indici delle parole presenti nelle frasi, ordinati e senza ripetizioni: le altre
    righe non influenzano il calcolo e hanno gradiente zero, quindi è inutile trasmetterle.
    """
    return np.unique(np.concatenate([parole for parole, _, _ in esempi]))


def leggi_pesi(modello, righe=None):
    """Restituisce una copia dei pesi del modello come lista di array NumPy (per inviarli).

    Se `righe` è indicato, della tabella delle parole (il primo gruppo di pesi) si copiano
    solo quelle righe.
    """
    parole, *altri = [p.detach().numpy() for p in modello.parameters()]
    # parole[righe] crea già una copia
    return [parole.copy() if righe is None else parole[righe]] + [p.copy() for p in altri]


def scrivi_pesi(modello, pesi, righe=None):
    """Sostituisce i pesi del modello con quelli ricevuti (lista di array NumPy).

    Se `righe` è indicato, il primo gruppo di pesi contiene solo quelle righe della tabella
    delle parole: le altre restano com'erano.
    """
    with torch.no_grad():                             # è una copia di valori, non un calcolo da derivare
        for i, (p, w) in enumerate(zip(modello.parameters(), pesi)):
            if i == 0 and righe is not None:
                p[torch.from_numpy(righe)] = torch.from_numpy(w)
            else:
                p.copy_(torch.from_numpy(w))


def applica_gradiente(modello, ottimizzatore, gradienti):
    """Esegue un passo di aggiornamento dei pesi con i gradienti ricevuti.

    È il lavoro del parameter server (o di ogni processo, nell'all-reduce). L'ottimizzatore
    Adam adatta automaticamente la grandezza del passo per ogni peso.

    **Argomenti:**

    - `modello`: il modello da aggiornare.
    - `ottimizzatore`: l'ottimizzatore Adam associato al modello.
    - `gradienti`: lista di array NumPy, nello stesso ordine dei parametri del modello.
    """
    for p, g in zip(modello.parameters(), gradienti):
        p.grad = torch.from_numpy(g)
    ottimizzatore.step()


def predici(modello, esempi, dimensione=256):
    """Fa prevedere al modello l'etichetta di ogni parola.

    **Argomenti:**

    - `modello`: il modello addestrato.
    - `esempi`: frasi codificate.
    - `dimensione`: frasi elaborate alla volta (solo per contenere la memoria usata).

    **Restituisce:** Per ogni frase, la lista delle etichette previste (stringhe come "B-PER").
    """
    modello.eval()                                    # disattiva il dropout
    risultato = []
    with torch.no_grad():                             # nessun gradiente: si fa solo previsione
        for i in range(0, len(esempi), dimensione):
            blocco = esempi[i:i + dimensione]
            parole, forme, lunghezze, _ = prepara_batch(blocco)
            migliori = modello(parole, forme, lunghezze).argmax(dim=-1)   # etichetta col punteggio più alto
            for riga, (p, _, _) in zip(migliori, blocco):
                risultato.append([ETICHETTE[k] for k in riga[:len(p)].tolist()])   # scarta il riempimento
    return risultato


def etichette_vere(esempi):
    """Restituisce, per ogni frase, la lista delle etichette corrette (stringhe come "B-PER")."""
    return [[ETICHETTE[k] for k in e] for _, _, e in esempi]
