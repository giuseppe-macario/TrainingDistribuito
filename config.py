"""Iperparametri e costanti del progetto, definiti in un solo punto.

Tutti gli altri moduli importano da qui i valori predefiniti: per cambiare, per esempio,
il passo di apprendimento in tutto il progetto basta modificarlo in questo file.
I valori si possono comunque sostituire da riga di comando (vedi `main.py`).
"""

EPOCHE = 5
"""Numero di passaggi completi sulle frasi di training."""

BATCH = 64
"""Batch GLOBALE: frasi usate per ogni aggiornamento dei pesi.
Con N worker ognuno elabora BATCH/N frasi per passo, così il totale resta costante."""

LR = 0.01
"""Passo di apprendimento (learning rate) dell'ottimizzatore Adam."""

VALUTAZIONI_PER_EPOCA = 2
"""Quante volte per epoca si misura l'F1 sulla validazione (punti delle curve)."""

PORTA = 6000
"""Porta TCP su cui il parameter server attende i worker (versione Docker)."""

CHIAVE = b"parameter-server"
"""Chiave di autenticazione delle connessioni di rete: solo chi la conosce può collegarsi."""
