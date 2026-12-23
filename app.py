"""Interfaccia grafica per la presentazione. Avvio: `streamlit run app.py`

Tre schede:
1. **Prova il modello**: il modello addestrato riconosce le entità in una frase (immediato);
2. **Risultati**: tabelle e grafici degli esperimenti, calcolati PRIMA della presentazione;
3. **Cluster Docker**: addestramento distribuito dal vivo, con guasti provocati a comando.

Streamlit riesegue questo script dall'alto in basso a ogni interazione (clic, testo
inserito...): per questo non ci sono cicli di attesa, ma solo funzioni che disegnano la pagina.
"""
import json
import os
import re
import subprocess

import numpy as np
import pandas as pd
import streamlit as st

import dati
from metriche import entita
from modello import crea_modello, predici, scrivi_pesi

TIPI = {"PER": ("Persona", "#f4a6a6"), "LOC": ("Luogo", "#a6d8f4"),
        "ORG": ("Organizzazione", "#b8e6a6"), "MISC": ("Varie", "#f4dca6")}
"""Per ogni tipo di entità: nome in italiano e colore di evidenziazione."""

ESEMPI = ["Angela Merkel met Volkswagen executives in Berlin on Monday.",
          "The European Central Bank raised interest rates, Christine Lagarde said in Frankfurt.",
          "Juventus beat Inter Milan 2-1 in Turin on Sunday.",
          "Apple will open a new office in Milan next year, Tim Cook told Reuters.",
          "The United Nations held a summit in Geneva about the crisis in Sudan."]
"""Frasi di esempio proposte nella scheda ① (in inglese, come i dati di addestramento)."""

NOMI_COLONNE = {"strategia": "strategia", "worker": "worker", "tempo_epoca": "tempo/epoca (s)",
                "speedup": "speedup", "efficienza": "efficienza", "quota_calcolo": "% tempo\ndi calcolo",
                "staleness": "staleness\n(n° di aggiornamenti)",
                "f1_test": "F1 test"}
"""Colonne mostrate nella scheda ② e loro nomi leggibili (i CSV contengono anche le altre metriche)."""


# ---------------------------------------------------------------- scheda 1: prova il modello

@st.cache_resource          # eseguita una sola volta: le volte successive riusa il risultato
def carica_modello():
    """Ricostruisce il vocabolario dal training e carica i pesi salvati da `main.py`.

    Il vocabolario non è salvato su file: si ricostruisce identico dalle frasi di training.

    **Restituisce:** Coppia (modello, vocabolario).
    """
    dati.scarica()
    vocabolario = dati.crea_vocabolario(dati.leggi("train"))
    modello = crea_modello(len(vocabolario))
    pesi = np.load("risultati/modello.npz")            # array salvati come arr_0, arr_1, ...
    scrivi_pesi(modello, [pesi[f"arr_{i}"] for i in range(len(pesi.files))])
    return modello, vocabolario


def evidenzia(parole, etichette):
    """Costruisce l'HTML della frase, con le entità colorate e il loro tipo.

    **Argomenti:**

    - `parole`: parole della frase.
    - `etichette`: etichette previste dal modello, una per parola.

    **Restituisce:** Una stringa HTML.
    """
    pezzi, inizi = [], {inizio: (fine, tipo) for inizio, fine, tipo in entita(etichette)}
    i = 0
    while i < len(parole):
        if i in inizi:                                  # qui comincia un'entità: la colora tutta
            fine, tipo = inizi[i]
            nome, colore = TIPI[tipo]
            pezzi.append(f'<span style="background:{colore};padding:4px 8px;border-radius:6px;'
                         f'margin:0 2px">{" ".join(parole[i:fine])} <b style="font-size:0.6em">{tipo}</b></span>')
            i = fine
        else:                                           # parola normale
            pezzi.append(parole[i])
            i += 1
    return f'<div style="font-size:1.6em;line-height:2.4em">{" ".join(pezzi)}</div>'


def scheda_modello():
    """Scheda ①: l'utente scrive una frase e vede le entità riconosciute, più le metriche del modello."""
    st.header("Il modello riconosce le entità nominate")
    if not os.path.exists("risultati/modello.npz"):
        st.warning("Modello non ancora addestrato. Prima della presentazione esegui:  \n"
                   "`python main.py --esperimento modello --epoche 10`")
        return
    modello, vocabolario = carica_modello()
    st.caption("BiLSTM addestrata da zero su CoNLL-2003 (notizie Reuters in inglese): "
               "scrivi una frase in inglese o scegline una.")
    frase = st.selectbox("Frase di esempio", ESEMPI, index=0)
    frase = st.text_input("Frase da analizzare", value=frase)
    parole = re.findall(r"\w+(?:[-'.]\w+)*|[^\w\s]", frase)   # separa parole e punteggiatura
    if parole:
        # le etichette "O" sono solo segnaposto: codifica() le richiede, ma qui non servono
        esempio = dati.codifica([(parole, ["O"] * len(parole))], vocabolario)
        st.markdown(evidenzia(parole, predici(modello, esempio)[0]), unsafe_allow_html=True)
    st.markdown(" ".join(f'<span style="background:{c};padding:2px 8px;border-radius:6px">{n}</span>'
                         for n, c in TIPI.values()), unsafe_allow_html=True)   # legenda dei colori

    with open("risultati/modello.json") as f:
        metriche = json.load(f)
    st.subheader(f"Qualità sul test set ({metriche['epoche']:g} epoche di addestramento)")
    colonne = st.columns(3 + len(metriche["f1_per_tipo"]))
    colonne[0].metric("F1", f"{metriche['f1']:.3f}")
    colonne[1].metric("Precisione", f"{metriche['precisione']:.3f}")
    colonne[2].metric("Richiamo", f"{metriche['richiamo']:.3f}")
    for colonna, (tipo, f1) in zip(colonne[3:], metriche["f1_per_tipo"].items()):
        colonna.metric(f"F1 {TIPI[tipo][0]}", f"{f1:.3f}")


# ---------------------------------------------------------------- scheda 2: risultati precalcolati

def immagine(file, didascalia):
    """Mostra un grafico salvato da `main.py`, oppure un avviso se il file non esiste ancora."""
    if os.path.exists(file):
        st.image(file, caption=didascalia, width="stretch")
    else:
        st.info(f"Manca {file}: vedi il README, sezione «Tutti gli esperimenti con un solo comando».")


def tabella_html(tabella):
    """Converte la tabella dei risultati in HTML.

    La tabella interattiva di Streamlit (`st.dataframe`) non va a capo nelle intestazioni:
    qui ogni "a capo" nei nomi delle colonne diventa un'interruzione di riga.
    """
    html = tabella.rename(columns=lambda nome: nome.replace("\n", "<br>")).to_html(
        index=False, border=0, classes="risultati", float_format="{:.2f}".format, escape=False)
    stile = ("<style>table.risultati {width: 100%; margin-bottom: 1.5rem}"
             "table.risultati th, table.risultati td {text-align: center !important; white-space: nowrap}"
             "table.risultati th {vertical-align: top}</style>")
    return stile + html


def scheda_risultati():
    """Scheda ②: tabella riassuntiva e grafici degli esperimenti, letti da `risultati/`."""
    st.header("Risultati degli esperimenti")
    if os.path.exists("risultati/riepilogo.csv"):
        tabella = pd.read_csv("risultati/riepilogo.csv")
        ripetizioni = pd.read_csv("risultati/esecuzioni.csv")["seed"].nunique()
        st.caption(f"Calcolati prima della presentazione: {tabella['strategia'].nunique()} strategie, "
                   f"{', '.join(map(str, sorted(tabella['worker'].unique())))} worker, "
                   f"{ripetizioni} ripetizioni per configurazione (media ± deviazione standard).")
        # la staleness esiste solo nell'asincrono: altrove non è applicabile
        tabella["staleness"] = [f"{v:.2f}" if s == "ps_asincrona" else "N/A"
                                for s, v in zip(tabella["strategia"], tabella["staleness"])]
        st.markdown(tabella_html(tabella[list(NOMI_COLONNE)].rename(columns=NOMI_COLONNE)),
                    unsafe_allow_html=True)
    sinistra, destra = st.columns(2)
    with sinistra:
        immagine("risultati/1_speedup.png", "Speedup rispetto a un solo processo senza comunicazione")
        immagine("risultati/3_worker_lento.png", "Un worker lento: il sincrono lo aspetta, l'asincrono no")
    with destra:
        immagine("risultati/2_f1_nel_tempo.png", "Qualità raggiunta nel tempo")
        immagine("risultati/4_guasti.png", "Un worker muore: chi si ferma e chi prosegue")


# ---------------------------------------------------------------- scheda 3: cluster Docker dal vivo

def docker(*argomenti, env=None):
    """Esegue un comando `docker ...` e ne restituisce il risultato (output e codice di uscita).

    **Argomenti:**

    - `*argomenti`: parti del comando, per esempio ("compose", "up", "-d").
    - `env`: variabili d'ambiente aggiuntive (es. {"WORKER": "4"}), lette da docker-compose.yml.
    """
    return subprocess.run(["docker", *argomenti], capture_output=True, text=True,
                          env={**os.environ, **(env or {})})


def elenco_container():
    """Restituisce i container del progetto (nome, servizio, stato), con il server per primo."""
    uscita = docker("compose", "ps", "-a", "--format", "json").stdout.strip()
    # a seconda della versione, docker compose restituisce un'unica lista JSON o un oggetto per riga
    righe = json.loads(uscita) if uscita.startswith("[") else [
        json.loads(r) for r in uscita.splitlines() if r.startswith("{")]
    return sorted(righe, key=lambda c: (c["Service"] != "server", c["Name"]))


def punti_dal_log(log):
    """Estrae dal log del server i punti (epoca, worker attivi, F1) per il grafico dal vivo.

    Legge le righe stampate da `parameter_server()`, del tipo:
    `t=  12.3s  epoca=0.50  worker attivi=4  F1 validazione=0.556`
    """
    trovati = re.findall(r"epoca=\s*([\d.]+)\s+worker attivi=(\d+)\s+F1 validazione=([\d.]+)", log)
    return pd.DataFrame([(float(e), int(w), float(f)) for e, w, f in trovati],
                        columns=["epoca", "worker attivi", "F1 validazione"])


def stato_addestramento():
    """Legge lo stato del cluster.

    **Restituisce:** Quaterna (container, log del server, finito, in_corso):

    - `finito`: il server ha stampato la riga finale "Fine.";
    - `in_corso`: ci sono container vivi e l'addestramento non è finito. Vale anche quando il
      server è stato ucciso ma i worker lo aspettano ancora: si può riavviarlo con «🔄 Riavvia».
    """
    container = elenco_container()
    log = docker("compose", "logs", "server", "--no-log-prefix").stdout if container else ""
    finito = "Fine." in log                             # riga stampata da nodo_server.py alla fine
    in_corso = not finito and any(c["State"] == "running" for c in container)
    return container, log, finito, in_corso


@st.fragment(run_every="2s")          # questa parte si aggiorna da sola ogni 2 secondi
def stato_cluster():
    """Mostra lo stato dei container (con i pulsanti per ucciderli o riavviarli) e l'andamento dal vivo."""
    container, log, finito, in_corso = stato_addestramento()
    # I pulsanti «Avvia» e «Ferma» stanno fuori da questa parte, che si aggiorna da sola: se lo
    # stato è cambiato (es. l'addestramento è finito) si ridisegna l'intera pagina per aggiornarli.
    if st.session_state.get("stato_pulsanti") != (bool(container), in_corso):
        st.rerun()
    if not container:
        st.info("Nessun container attivo: premi «Avvia cluster».")
        return
    sinistra, destra = st.columns([2, 3])
    with sinistra:
        st.subheader("Nodi")
        for c in container:
            attivo = c["State"] == "running"
            col_nome, col_stato, col_azione = st.columns([3, 2, 2])
            col_nome.write(f"**{c['Service']}** `{c['Name'].removeprefix('parameter-server-')}`")
            col_stato.write("🟢 attivo" if attivo else "⚪ terminato")
            if attivo and col_azione.button("kill", key=f"kill-{c['Name']}"):
                docker("kill", c["Name"])               # guasto improvviso, come uno spegnimento
            if not attivo and not finito and c["Service"] == "server" and \
                    col_azione.button("🔄 Riavvia", key="riavvia"):
                docker("compose", "start", "server")    # riparte e riprende dal checkpoint
    with destra:
        punti = punti_dal_log(log)
        totale = re.findall(r"([\d.]+) epoche", log)    # dalla riga "Inizio addestramento: ..."
        if finito:
            st.success("✅ Addestramento completato. " + log[log.index("Fine.") + 6:].split("\n")[0])
        if len(punti):
            ultimo = punti.iloc[-1]
            if totale:
                st.progress(min(ultimo["epoca"] / float(totale[0]), 1.0), text="Avanzamento")
            a, b, c = st.columns(3)
            a.metric("Epoca", f"{ultimo['epoca']:.2f}")
            b.metric("Worker attivi", int(ultimo["worker attivi"]))
            c.metric("F1 validazione", f"{ultimo['F1 validazione']:.3f}")
            st.line_chart(punti, x="epoca", y="F1 validazione", height=220)
        righe = [r for r in log.splitlines() if r.strip() and "Warning" not in r]
        st.code("\n".join(righe[-10:]) or "in avvio...", language=None)   # ultime righe del log


def scheda_cluster():
    """Scheda ③: scelta dei parametri, avvio e arresto del cluster Docker, stato dal vivo."""
    st.header("Cluster Docker dal vivo: 1 parameter server + N worker")
    st.caption("Ogni nodo è un container separato e comunica in rete. Le immagini vanno costruite "
               "prima della presentazione con `docker compose build`.")
    container, _, _, in_corso = stato_addestramento()
    st.session_state["stato_pulsanti"] = (bool(container), in_corso)   # confrontato da stato_cluster()

    # Durante l'addestramento i parametri sono bloccati: verrebbero letti solo al prossimo avvio
    c1, c2, c3, c4 = st.columns(4)
    modalita = c1.radio("Modalità", ["sincrona", "asincrona"], horizontal=True, disabled=in_corso)
    n_worker = c2.selectbox("Worker", [2, 3, 4], index=2, disabled=in_corso)
    epoche = c3.select_slider("Epoche", [1.0, 2.0, 3.0, 4.0], value=2.0, disabled=in_corso)
    if modalita == "asincrona":
        # L'asincrono non ha barriere: prosegue sempre con i worker rimasti, l'opzione non ha effetto.
        # Casella separata, sempre spuntata; la scelta fatta per il sincrono resta in "scelta_elastico".
        elastico = c4.checkbox("Elastico (prosegue se un worker muore)", value=True, disabled=True,
                               key="elastico_asincrona",
                               help="In modalità asincrona il server non aspetta nessuno: "
                                    "prosegue sempre con i worker rimasti.")
    else:
        # Streamlit dimentica lo stato di una casella quando non viene disegnata (in asincrona):
        # la scelta si conserva in una variabile di sessione separata e si usa come valore iniziale.
        elastico = c4.checkbox("Elastico (prosegue se un worker muore)", disabled=in_corso,
                               value=st.session_state.get("scelta_elastico", True), key="elastico_sincrona",
                               help="Se un worker muore, il server fa la media dei gradienti dei "
                                    "sopravvissuti; altrimenti si ferma.")
        st.session_state["scelta_elastico"] = elastico
    if in_corso:
        st.caption("⏳ Addestramento in corso: per cambiare i parametri attendi la fine "
                   "oppure premi «Ferma e rimuovi i container».")

    avvia, ferma = st.columns(2)
    if avvia.button("▶ Avvia cluster", type="primary", width="stretch", disabled=in_corso):
        with st.spinner("Avvio del cluster… la prima volta costruisce l'immagine e può richiedere alcuni minuti"):
            docker("compose", "down", "-v")          # -v: cancella anche il vecchio checkpoint
            # --build ricostruisce l'immagine solo se il codice è cambiato (altrimenti usa la cache)
            esito = docker("compose", "up", "-d", "--build", env={"WORKER": str(n_worker), "MODALITA": modalita,
                                                        "EPOCHE": str(epoche), "ELASTICO": "1" if elastico else "0"})
        if esito.returncode:
            st.error(esito.stderr or esito.stdout)
        else:
            st.rerun()                               # ridisegna la pagina: pulsanti e parametri si aggiornano
    if ferma.button("■ Ferma e rimuovi i container", width="stretch", disabled=not container):
        docker("compose", "down", "-v")
        st.rerun()
    stato_cluster()


# ---------------------------------------------------------------- pagina

def pagina():
    """Disegna l'intera pagina: titolo e tre schede."""
    st.set_page_config(page_title="Training distribuito per la NER", page_icon="🧠", layout="wide")
    st.title("Training distribuito di un modello per la Named Entity Recognition")
    scheda1, scheda2, scheda3 = st.tabs(["① Prova il modello", "② Risultati", "③ Cluster Docker dal vivo"])
    with scheda1:
        scheda_modello()
    with scheda2:
        scheda_risultati()
    with scheda3:
        scheda_cluster()


if __name__ == "__main__":       # Streamlit esegue lo script come programma principale
    pagina()
