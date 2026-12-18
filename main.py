"""Esperimenti di training distribuito per la NER su CoNLL-2003: misure, tabelle e grafici.

Esempi:

    python main.py                                           # confronto completo (~30-45 min con 4 core)
    python main.py --worker 1 2 --ripetizioni 1 --epoche 1   # prova veloce
    python main.py --esperimento lento --epoche 2            # sincrono vs asincrono con un worker lento
    python main.py --esperimento guasti --epoche 2           # un worker muore durante l'addestramento
    python main.py --esperimento modello --epoche 10         # salva il modello per l'interfaccia grafica

Tutti i risultati (CSV, grafici, modello) vengono salvati nella cartella `risultati/`.
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")                    # salva i grafici su file, senza aprire finestre
import matplotlib.pyplot as plt
import numpy as np

import config
from allreduce import addestra_allreduce
from dati import carica
from ps_locale import addestra_ps

STRATEGIE = ["ps_sincrona", "ps_asincrona", "allreduce"]
"""Le tre strategie confrontate: parameter server sincrono, asincrono, e all-reduce."""

COLONNE = ["strategia", "worker", "tempo_epoca", "frasi_al_secondo", "speedup", "efficienza",
           "quota_calcolo", "staleness", "tempo_a_soglia", "f1_test", "precisione", "richiamo"]
"""Colonne della tabella riassuntiva (`risultati/riepilogo.csv`)."""


# ---------------------------------------------------------------- esecuzione

def esegui(strategia, esempi, n_parole, n, a, seme=0, **opzioni):
    """Esegue un addestramento con la strategia indicata.

    **Argomenti:**

    - `strategia`: uno dei nomi in `STRATEGIE`.
    - `esempi, n_parole`: dati e dimensione del vocabolario.
    - `n`: numero di worker.
    - `a`: argomenti da riga di comando (epoche, batch, lr).
    - `seme`: seme casuale della ripetizione.
    - `**opzioni`: opzioni aggiuntive del parameter server (lenti, guasti, elastico).

    **Restituisce:** Il dizionario dei risultati (vedi `misure.risultato()`).
    """
    if strategia == "allreduce":
        return addestra_allreduce(esempi, n_parole, n, a.epoche, a.batch, a.lr, seme)
    modalita = strategia.split("_")[1]   # da "ps_sincrona" a "sincrona"
    return addestra_ps(esempi, n_parole, n, modalita, a.epoche, a.batch, a.lr, seme, **opzioni)


def confronto(esempi, n_parole, a):
    """Esperimento principale: ogni strategia con ogni numero di worker, ripetuta con semi diversi.

    Stampa l'avanzamento, poi la tabella riassuntiva, e salva CSV e grafici.
    """
    esecuzioni = []
    for n in a.worker:
        for strategia in STRATEGIE:
            for seme in range(a.ripetizioni):
                r = esegui(strategia, esempi, n_parole, n, a, seme)
                esecuzioni.append(riga(strategia, n, seme, r, a.epoche))
                print(f"   {strategia:13s} {n} worker, seed={seme} : "
                      f"{esecuzioni[-1]['tempo_epoca']:5.1f} s/epoca, F1 test {r['test']['f1']:.3f}", flush=True)
    tabella, t_base, soglia = statistiche(esecuzioni, a.worker)
    stampa_e_salva(esecuzioni, tabella, t_base, soglia)
    grafici_confronto(esecuzioni, tabella, a.worker)


def riga(strategia, n, seme, r, epoche):
    """Trasforma i risultati di un singolo addestramento in una riga di tabella.

    **Restituisce:** Dizionario con le misure dell'addestramento (una riga di
    `risultati/esecuzioni.csv`).
    """
    test = r["test"]
    return {"strategia": strategia, "worker": n, "seed": seme,
            "tempo_epoca": r["tempo"] / epoche,
            "frasi_al_secondo": r["frasi"] / r["tempo"],    # throughput
            "quota_calcolo": r["calcolo"] / r["tempo"],     # il resto è comunicazione e attesa
            "staleness": r["staleness"],
            "f1_validazione": r["storia"][-1][2],           # ultimo punto della curva
            "f1_test": test["f1"], "precisione": test["precisione"], "richiamo": test["richiamo"],
            **{f"f1_{tipo}": f1 for tipo, f1 in test["f1_per_tipo"].items()},   # f1_LOC, f1_PER, ...
            "storia": r["storia"]}


# ---------------------------------------------------------------- analisi

def media_dev(gruppo, chiave):
    """Restituisce media e deviazione standard del valore `chiave` nelle righe del gruppo."""
    valori = [r[chiave] for r in gruppo]
    return np.mean(valori), np.std(valori)


def statistiche(esecuzioni, lista_worker):
    """Riassume le ripetizioni: media ± deviazione standard per (strategia, numero di worker).

    Calcola anche speedup, efficienza e tempo a soglia, rispetto a un riferimento comune:
    l'all-reduce con 1 worker, cioè un solo processo che di fatto non comunica.

    **Restituisce:** Terna (tabella, tempo per epoca del riferimento, soglia di F1 usata per il
    tempo a soglia).
    """
    base = [r for r in esecuzioni if r["strategia"] == "allreduce" and r["worker"] == 1]
    t_base = media_dev(base, "tempo_epoca")[0] if base else np.nan
    soglia = 0.95 * media_dev(base, "f1_validazione")[0] if base else np.nan   # 95% del riferimento
    for r in esecuzioni:      # primo istante in cui l'F1 di validazione raggiunge la soglia
        r["tempo_soglia"] = next((t for t, _, f1 in r["storia"] if f1 >= soglia), np.nan)

    tabella = []
    for n in lista_worker:
        for strategia in STRATEGIE:
            gruppo = [r for r in esecuzioni if r["strategia"] == strategia and r["worker"] == n]
            tempo, dev_tempo = media_dev(gruppo, "tempo_epoca")
            f1, dev_f1 = media_dev(gruppo, "f1_test")
            speedup = t_base / tempo                    # quante volte più veloce del riferimento
            tabella.append({
                "strategia": strategia, "worker": n,
                "tempo_epoca": f"{tempo:.1f} ± {dev_tempo:.1f}",
                "frasi_al_secondo": f"{media_dev(gruppo, 'frasi_al_secondo')[0]:.0f}",
                "speedup": f"{speedup:.2f}", "efficienza": f"{speedup / n:.0%}",
                "quota_calcolo": f"{media_dev(gruppo, 'quota_calcolo')[0]:.0%}",
                "staleness": f"{media_dev(gruppo, 'staleness')[0]:.2f}",
                "tempo_a_soglia": f"{media_dev(gruppo, 'tempo_soglia')[0]:.0f}",
                "f1_test": f"{f1:.3f} ± {dev_f1:.3f}",
                "precisione": f"{media_dev(gruppo, 'precisione')[0]:.3f}",
                "richiamo": f"{media_dev(gruppo, 'richiamo')[0]:.3f}",
                "speedup_numero": speedup})             # valore numerico, per il grafico
    return tabella, t_base, soglia


def stampa_e_salva(esecuzioni, tabella, t_base, soglia):
    """Stampa la tabella riassuntiva e salva i due file CSV (dettaglio e riepilogo)."""
    print(f"\nSpeedup rispetto a 1 processo senza comunicazione ({t_base:.1f} s/epoca). "
          f"Soglia per il tempo a soglia: F1 validazione {soglia:.3f}\n")
    print(" | ".join(COLONNE))
    for t in tabella:
        print(" | ".join(str(t[c]) for c in COLONNE))
    # nel CSV di dettaglio non salviamo la curva ("storia"), che è una lista di punti
    salva_csv("risultati/esecuzioni.csv", [{k: v for k, v in r.items() if k != "storia"} for r in esecuzioni])
    salva_csv("risultati/riepilogo.csv", [{c: t[c] for c in COLONNE} for t in tabella])


# ---------------------------------------------------------------- grafici

def grafici_confronto(esecuzioni, tabella, lista_worker):
    """Disegna i grafici del confronto: speedup e qualità nel tempo."""
    plt.figure(figsize=(6, 4))                            # grafico 1: speedup
    for strategia in STRATEGIE:
        punti = [t for t in tabella if t["strategia"] == strategia]
        plt.plot([t["worker"] for t in punti], [t["speedup_numero"] for t in punti], "o-", label=strategia)
    plt.plot(lista_worker, lista_worker, "k--", label="ideale")   # speedup ideale: N worker = N volte
    plt.xlabel("worker"), plt.ylabel("speedup"), plt.xticks(lista_worker)
    salva_grafico("Speedup al crescere dei worker", "1_speedup.png")

    plt.figure(figsize=(7, 4))                            # grafico 2: qualità nel tempo
    for r in esecuzioni:                                  # prima ripetizione (seed 0) di ogni strategia
        if r["seed"] == 0 and r["worker"] == max(lista_worker):
            disegna(r["storia"], f"{r['strategia']}, {r['worker']} worker")
        if r["seed"] == 0 and r["worker"] == 1 and r["strategia"] == "allreduce":
            disegna(r["storia"], "1 processo (riferimento)", "k--")
    plt.xlabel("tempo di addestramento (s)"), plt.ylabel("F1 sulla validazione")
    salva_grafico("Qualità del modello nel tempo", "2_f1_nel_tempo.png")


def curve(titolo, file, prove, esempi, n_parole, a):
    """Esegue alcune varianti e ne disegna le curve F1-tempo (esperimenti "lento" e "guasti").

    **Argomenti:**

    - `titolo, file`: titolo del grafico e nome del file PNG.
    - `prove`: lista di terne (nome da mostrare, strategia, opzioni del parameter server).
    - `esempi, n_parole, a`: dati e argomenti da riga di comando.
    """
    plt.figure(figsize=(7, 4))
    for nome, strategia, opzioni in prove:
        r = esegui(strategia, esempi, n_parole, max(a.worker), a, **opzioni)
        print(f"   {nome:32s} tempo {r['tempo']:6.1f} s   F1 test {r['test']['f1']:.3f}", flush=True)
        disegna(r["storia"], nome)
    plt.xlabel("tempo di addestramento (s)"), plt.ylabel("F1 sulla validazione")
    salva_grafico(titolo, file)


def disegna(storia, etichetta, stile=".-"):
    """Disegna la curva dell'F1 di validazione in funzione del tempo di addestramento."""
    plt.plot([t for t, _, _ in storia], [f1 for _, _, f1 in storia], stile, label=etichetta)


def salva_grafico(titolo, file):
    """Completa il grafico corrente (titolo, griglia, legenda) e lo salva in `risultati/`."""
    plt.title(titolo), plt.grid(alpha=0.3), plt.legend(), plt.tight_layout()
    plt.savefig(f"risultati/{file}", dpi=120), plt.close()
    print(f"   -> grafico salvato in risultati/{file}")


def salva_modello(r, epoche):
    """Salva pesi e metriche del modello addestrato, usati dall'interfaccia grafica (`app.py`)."""
    np.savez("risultati/modello.npz", *r["pesi"])      # un array per ogni gruppo di pesi
    with open("risultati/modello.json", "w") as f:
        json.dump({"epoche": epoche, **r["test"]}, f, indent=2)
    print(f"   F1 test {r['test']['f1']:.3f} -> modello salvato in risultati/modello.npz")


def salva_csv(file, righe):
    """Salva una lista di dizionari come file CSV (le chiavi diventano le colonne)."""
    with open(file, "w", newline="") as f:
        scrittore = csv.DictWriter(f, fieldnames=righe[0].keys())
        scrittore.writeheader()
        scrittore.writerows(righe)
    print(f"   -> tabella salvata in {file}")


# ---------------------------------------------------------------- programma principale

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Training distribuito di una BiLSTM per la NER")
    p.add_argument("--esperimento", default="confronto", choices=["confronto", "lento", "guasti", "modello"])
    p.add_argument("--worker", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--ripetizioni", type=int, default=3)
    p.add_argument("--epoche", type=float, default=config.EPOCHE)
    p.add_argument("--batch", type=int, default=config.BATCH, help="batch globale (diviso tra i worker)")
    p.add_argument("--lr", type=float, default=config.LR)
    a = p.parse_args()

    os.makedirs("risultati", exist_ok=True)
    esempi, n_parole = carica()
    print(f"CoNLL-2003: {len(esempi['train'])} frasi di training, {len(esempi['validation'])} di "
          f"validazione, {len(esempi['test'])} di test; vocabolario di {n_parole} parole\n")
    if a.esperimento == "confronto":
        confronto(esempi, n_parole, a)
    elif a.esperimento == "modello":
        # Il modello per l'interfaccia si addestra con l'all-reduce, la strategia più efficiente
        print(f"Addestramento del modello per l'interfaccia ({max(a.worker)} worker, all-reduce, {a.epoche} epoche)")
        salva_modello(addestra_allreduce(esempi, n_parole, max(a.worker), a.epoche, a.batch, a.lr), a.epoche)
    elif a.esperimento == "lento":
        print(f"Sincrono vs asincrono con {max(a.worker)} worker; nel 2° caso il worker 0 è lento")
        curve("Sincrono vs asincrono con un worker lento", "3_worker_lento.png", [
            ("sincrona", "ps_sincrona", {}),
            ("asincrona", "ps_asincrona", {}),
            ("sincrona + worker lento", "ps_sincrona", {"lenti": {0: 0.1}}),     # +0,1 s per passo
            ("asincrona + worker lento", "ps_asincrona", {"lenti": {0: 0.1}})], esempi, n_parole, a)
    else:
        print(f"Guasto: con {max(a.worker)} worker, il worker 1 muore dopo 50 passi")
        curve("Comportamento in caso di guasto di un worker", "4_guasti.png", [
            ("sincrona, non elastica", "ps_sincrona", {"guasti": {1: 50}, "elastico": False}),
            ("sincrona, elastica", "ps_sincrona", {"guasti": {1: 50}}),
            ("asincrona", "ps_asincrona", {"guasti": {1: 50}})], esempi, n_parole, a)
