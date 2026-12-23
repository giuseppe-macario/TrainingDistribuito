# Training distribuito di un modello per la NER

Il progetto addestra da zero una rete neurale che riconosce le **entità nominate** in un testo (persone, luoghi, organizzazioni), distribuendo l'addestramento su più worker. Confronta tre schemi di comunicazione tra i worker:
- **parameter server sincrono**;
- **parameter server asincrono**;
- **all-reduce**.

In tutti e tre gli schemi gli scambi sono **sparsi**: della tabella dei vettori delle parole, che contiene circa il 90% dei parametri, viaggiano solo le righe che servono.

Ci sono due versioni dello stesso sistema:
- **locale**: i worker sono processi Python sulla stessa macchina; serve per gli esperimenti e le misure;
- **distribuita**: server e worker sono container Docker separati che comunicano in rete, come le macchine di un cluster; serve per la dimostrazione.

[Documentazione online del codice](https://giuseppe-macario.github.io/TrainingDistribuito/)

## Task, modello, dati, valutazione

**Task: Named Entity Recognition (NER).** Per ogni parola il modello deve dire se fa parte di un'entità e di quale tipo:

```
Apple  CEO  John   Ternus  met  Italian  suppliers  in  Rome   .
B-ORG  O    B-PER  I-PER   O    B-MISC   O          O   B-LOC  O
```

`B-` indica l'inizio di un'entità, `I-` la continuazione, `O` nessuna entità. I tipi sono quattro: PER (persone), LOC (luoghi), ORG (organizzazioni), MISC (varie: nazionalità, eventi…).

**Modello: BiLSTM**, addestrata da zero con PyTorch su CPU (`modello.py`, circa 770.000 parametri). Ogni parola viene trasformata in un vettore, a cui si aggiunge un vettore che ne descrive la "forma": iniziale maiuscola, tutto maiuscolo, cifre… La LSTM bidirezionale legge la frase nei due sensi, quindi per ogni parola conosce il contesto che la precede e quello che la segue. Uno strato finale assegna un punteggio a ciascuna delle 9 etichette.

**Dati: CoNLL-2003** (notizie Reuters in inglese). Il dataset è così suddiviso:

| Insieme | Frasi | Parole | Uso |
|---|---|---|---|
| Training | 14.041 | 203.621 | addestramento, diviso in shard tra i worker |
| Validazione | 3.250 | 51.362 | curve di qualità durante l'addestramento |
| Test | 3.453 | 46.435 | valutazione finale |

Il dataset si scarica in automatico da Hugging Face alla prima esecuzione: circa 1 MB, salvato nella cartella `dati_conll/`, esclusa da Git. I testi di CoNLL-2003 provengono da notizie Reuters protette da copyright, distribuite per scopi di ricerca.

**Valutazione della qualità.** Usiamo le metriche ufficiali di CoNLL, calcolate a livello di **entità** in `metriche.py`: precisione, richiamo, **F1** e F1 per ciascun tipo di entità. Un'entità è corretta solo se sono giusti sia i confini sia il tipo. Il calcolo è affidato a `seqeval`, la libreria di riferimento per la NER, che applica le stesse regole dello script ufficiale di CoNLL.

**Valutazione delle prestazioni distribuite.** Le misure si ripetono con 1, 2 e 4 worker:
- tempo per epoca e **throughput** (frasi al secondo: le 14.041 frasi di training divise per il tempo di un'epoca);
- **speedup** ed **efficienza**, rispetto all'addestramento su un solo processo senza comunicazione;
- **quota di calcolo**: la parte del tempo spesa a calcolare gradienti; il resto è comunicazione e attesa;
- **staleness** nella modalità asincrona: quanti aggiornamenti sono avvenuti tra la lettura dei pesi da parte di un worker e l'arrivo del suo gradiente;
- precisione, richiamo, F1 sul test.

Ogni configurazione viene ripetuta con 3 semi casuali e si riportano media ± deviazione standard.

## Struttura

```
config.py            iperparametri e costanti (batch, passo di apprendimento, epoche...)
dati.py              download di CoNLL-2003, vocabolario, codifica, mini-batch, sharding
modello.py           BiLSTM + funzioni comuni (gradiente, lettura/scrittura pesi, predizione)
metriche.py          precisione, richiamo, F1 a livello di entità (con seqeval)
misure.py            cronometro (esclude le valutazioni) e formato unico dei risultati

parameter_server.py  algoritmo del parameter server: sincrono/asincrono, guasti, elasticità
checkpoint.py        salvataggio e ripresa dello stato del server (guasto del server)
worker.py            algoritmo del worker: pull pesi → gradiente → push
ps_locale.py         avvia server e worker come processi locali collegati da Pipe
allreduce.py         training con all-reduce (torch.distributed), senza server centrale
main.py              esperimenti, tabelle e grafici
app.py               interfaccia grafica per la presentazione (Streamlit)

nodo_server.py       avvia il parameter server in un container Docker (connessioni TCP)
nodo_worker.py       avvia un worker in un container Docker (connessioni TCP)
Dockerfile           immagine dei nodi
docker-compose.yml   orchestrazione: 1 server + N worker

.streamlit/          configurazione dell'interfaccia grafica (nasconde il pulsante "Deploy" e le stringhe isolate)
.github/workflows/   GitHub Action che genera e pubblica la documentazione del codice
.github/pdoc-template/  template di pdoc: presentazione nell'indice, titoli e descrizioni delle pagine
.github/scripts/     sitemap della documentazione per i motori di ricerca
```

Le dipendenze tra i moduli vanno in una sola direzione: ogni modulo importa solo da quelli dei livelli precedenti.

| Livello | Moduli | Ruolo |
|:---:|---|---|
| 1 | `config`, `dati` | costanti e dataset |
| 2 | `modello` | rete neurale |
| 3 | `metriche` | qualità delle predizioni |
| 4 | `misure`, `checkpoint` | tempi e salvataggio dello stato |
| 5 | `parameter_server`, `worker`, `allreduce` | algoritmi di addestramento |
| 6 | `ps_locale`, `nodo_server`, `nodo_worker` | avvio dei processi e dei container |
| 7 | `main`, `app` | esperimenti e interfaccia grafica |

### Un solo algoritmo, due modi di comunicare

`parameter_server.py` e `worker.py` contengono l'algoritmo, e non sanno se stanno girando come processi locali o come container in rete. Comunicano solo tramite **connessioni** che offrono due metodi, `send()` e `recv()`:
- nella versione locale (`ps_locale.py`) le connessioni sono **Pipe** di `multiprocessing`, cioè canali tra processi della stessa macchina;
- nella versione Docker (`nodo_server.py`, `nodo_worker.py`) sono **socket TCP** tra container, creati con `Listener` e `Client`.

I due tipi di connessione hanno gli stessi metodi, quindi lo stesso codice funziona in entrambi i casi. Cambia solo il file che crea le connessioni.

Anche il rilevamento dei guasti è identico: quando un worker muore, il sistema operativo chiude la sua connessione e il server, alla lettura successiva, riceve un errore di "fine del canale". Il server toglie quel worker dall'elenco: se è elastico prosegue con gli altri, altrimenti si ferma.

## Avvio in locale

Le istruzioni sono per macOS. Servono Python 3.12 e, solo per la versione distribuita, Docker Desktop:

```bash
brew install python@3.12
brew install --cask docker-desktop
```

**Installazione** (una volta sola), dalla cartella del progetto:

```bash
$(brew --prefix)/bin/python3.12 -m venv ~/venv-ner
source ~/venv-ner/bin/activate
pip install --use-pep517 torch -r requirements.txt
```

In ogni nuovo terminale va riattivato l'ambiente con `source ~/venv-ner/bin/activate`.

### Tutti gli esperimenti con un solo comando

```bash
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONUNBUFFERED=1
caffeinate -i bash -c "{ python main.py; python main.py --esperimento lento --epoche 2; python main.py --esperimento guasti --epoche 2; python main.py --esperimento modello --epoche 10; } 2>&1 | tee log_esperimenti.txt"
```

I quattro comandi eseguono, nell'ordine:
- il confronto completo: 27 addestramenti (3 strategie × 3 numeri di worker × 3 ripetizioni) da 5 epoche;
- il confronto tra sincrono e asincrono con un worker lento;
- il guasto di un worker durante l'addestramento;
- l'addestramento del modello usato dall'interfaccia grafica.

L'output completo viene salvato in `log_esperimenti.txt`, nella cartella del progetto.

`caffeinate` evita che il Mac vada in stop. Per misure affidabili servono almeno 4 core fisici, il Mac collegato all'alimentazione e nessun altro programma pesante aperto.

Opzioni di `main.py`: `--worker` (es. `1 2 4`), `--ripetizioni`, `--epoche`, `--batch` (batch globale), `--lr` (passo di apprendimento). I valori predefiniti (5 epoche, batch 64, passo 0,01) sono in `config.py`.

I risultati vengono salvati nella cartella `risultati/`, esclusa da Git:
- `esecuzioni.csv`: una riga per ogni addestramento;
- `riepilogo.csv`: media ± deviazione standard per strategia e numero di worker;
- grafici: `1_speedup.png`, `2_f1_nel_tempo.png`, `3_worker_lento.png`, `4_guasti.png`;
- `modello.npz` e `modello.json`: il modello addestrato e le sue metriche.

## Scelte di metodo

- **Batch globale costante.** Con N worker, ognuno elabora 64/N frasi per passo. Così ogni passo usa sempre 64 frasi in totale, e i confronti tra diversi numeri di worker riguardano solo il modo di distribuire il lavoro, non l'algoritmo.
- **Un thread per processo.** Di default PyTorch usa tutti i core per ogni processo. Lo limitiamo a uno (`torch.set_num_threads(1)`), così "N worker" significa davvero "N core al lavoro".
- **Il cronometro si ferma durante la valutazione.** Il tempo misurato è solo quello di addestramento, non quello speso a calcolare l'F1 sulla validazione (due volte per epoca).
- **Parameter server sincrono e all-reduce fanno gli stessi calcoli.** Partono dagli stessi pesi, usano gli stessi dati nello stesso ordine e la stessa media dei gradienti. Infatti con 1 e 2 worker producono lo stesso F1, e con 4 un F1 molto vicino (cambia l'ordine delle somme, quindi gli arrotondamenti): è una verifica di correttezza. Cambia solo **come** i gradienti vengono messi insieme: un server centrale che riceve tutto, oppure uno scambio diretto tra i processi.
- **Scambi sparsi.** Un mini-batch contiene solo una piccola parte delle parole del vocabolario: le altre righe della tabella dei vettori non servono al calcolo e hanno gradiente zero, quindi non si trasmettono. Cambia la quantità di dati, non l'algoritmo.
  - *Parameter server*: il worker sceglie in anticipo il prossimo mini-batch e comunica al server quali righe gli servono. Riceve solo i pesi di quelle righe e invia solo i loro gradienti.
  - *All-reduce*: i processi si accordano sulle righe usate da almeno uno di loro (circa 11 KB) e si scambiano solo quelle.

## Cosa aspettarsi dai risultati

- **La comunicazione pesa.** Il modello ha circa 770.000 parametri, cioè circa 3 MB. Trasmetterli tutti a ogni passo limiterebbe molto lo speedup: gli scambi sparsi riducono i dati, ma restano le attese tra worker e il costo di preparare i messaggi. Il batch predefinito è 64 frasi: rispetto a 32, il numero di scambi si dimezza.
- **Speedup.** Nelle nostre misure, su un MacBook Air con 10 core (4 ad alte prestazioni) collegato all'alimentazione, lo speedup è circa 1,3 con 2 worker e tra 1,2 e 1,4 con 4. Resta lontano da quello ideale (N worker = N volte più veloce): il tempo di calcolo diminuisce, ma si aggiungono comunicazione e attese. Distribuire conviene di più quando il calcolo prevale, per esempio con modelli che richiedono più calcolo a parità di parametri. A batteria il Mac può essere molto più lento: lo speedup allora sembra migliore, ma solo perché rallenta il calcolo.
- **Sincrono e asincrono.** L'asincrono non aspetta i più lenti e fa più aggiornamenti, ma con gradienti "vecchi" (staleness). Gli esperimenti `lento` e `guasti` mostrano quando conviene l'uno e quando l'altro.
- **Qualità.** Con 5 epoche l'F1 sul test è intorno a 0,77–0,78, e scende a 0,75–0,76 per l'asincrono con 4 worker. Lo stato dell'arte supera 0,90, ma si ottiene con modelli pre-addestrati di grandi dimensioni. Qui l'obiettivo è confrontare le configurazioni distribuite a parità di modello, non battere lo stato dell'arte.

## Versione distribuita con docker compose

Lo stesso parameter server, con lo stesso codice (`parameter_server.py` e `worker.py`), ma ogni nodo gira in un **container separato**, con un proprio indirizzo di rete, e le connessioni sono socket TCP. Il dataset viene scaricato una sola volta, durante la costruzione dell'immagine. Ogni worker tiene solo il proprio shard, quindi in rete viaggiano solo pesi, gradienti e indici delle righe richieste.

```bash
docker compose up --build                       # la prima volta, o dopo aver cambiato il codice
docker compose up                               # sincrona, 4 worker, 2 epoche
MODALITA=asincrona docker compose up            # asincrona
WORKER=2 docker compose up                      # numero di worker diverso
LENTO=0 docker compose up                       # il worker 0 diventa lento
ELASTICO=0 docker compose up                    # sincrona senza elasticità
EPOCHE=1 docker compose up                      # durata diversa
```

Per **simulare un guasto reale**, durante l'addestramento lanciare da un secondo terminale:

```bash
docker kill parameter-server-worker-2
```

Il server se ne accorge perché la connessione cade. In modalità elastica o asincrona prosegue con i worker rimasti; con `ELASTICO=0` si ferma.

### Guasto del server e checkpoint

I guasti dei worker sono gestiti dall'elasticità, ma il parameter server è un **single point of failure**: se muore, tutto lo stato dell'addestramento è perso. Per questo, nella versione Docker, il server salva un **checkpoint** a ogni valutazione (quattro volte per epoca) e ogni volta che un worker muore. Il checkpoint sta in un **volume Docker**, uno spazio su disco gestito da Docker che resta anche se il container muore.

Il checkpoint contiene:
- i pesi del modello;
- lo stato dell'ottimizzatore Adam, che tiene memoria dei gradienti passati: senza, alla ripresa l'addestramento avrebbe un sussulto;
- i contatori (frasi elaborate e versione dei pesi);
- il numero di worker attivi: alla ripresa, il server aspetta solo quelli ancora vivi.

I worker non hanno stato da salvare, perché ricevono i pesi dal server. Il salvataggio è **atomico**: prima si scrive un file temporaneo, poi lo si rinomina, così un guasto a metà scrittura non corrompe il checkpoint precedente.

Per provarlo, durante l'addestramento lanciare da un secondo terminale:

```bash
docker kill parameter-server-server-1     # il server muore: i worker aspettano che riparta
docker compose start server               # il server riparte e riprende dal checkpoint
docker compose logs -f server             # segui il log: "Ripreso dal checkpoint: epoca ..."
```

A fine addestramento il checkpoint viene cancellato, così l'esecuzione successiva riparte da zero. Per ripartire da zero dopo un addestramento interrotto: `docker compose down -v` (l'opzione `-v` cancella anche il volume del checkpoint). Il pulsante «Avvia cluster» dell'interfaccia lo fa automaticamente. Per disattivare il checkpoint: `CHECKPOINT= docker compose up`.

Nell'all-reduce la situazione è diversa: ogni processo ha una copia completa del modello, quindi non esiste un singolo punto di guasto. Però, se un processo cade, la comunicazione degli altri fallisce con un errore: senza un meccanismo di ripresa, che qui non c'è, l'addestramento non può proseguire.

Altri comandi utili: `docker compose ps` (elenco dei container), `docker compose logs server` (log del solo server), `docker compose down -v` (rimuove i container e il checkpoint).

## Un dettaglio tecnico: consistenza della memoria tra processi

Ogni messaggio inviato con `send()` viene serializzato, cioè copiato in una sequenza di byte, nel momento dell'invio. Il worker riceve quindi sempre una **copia** dei pesi, e il server può aggiornare il proprio modello subito dopo senza rischi. Se invece server e worker condividessero gli stessi tensori in memoria, un worker potrebbe leggere pesi modificati a metà.

## Presentazione

L'interfaccia grafica si avvia con:

```bash
source ~/venv-ner/bin/activate
python -m streamlit run app.py
```

Il browser si apre su http://localhost:8501. Per la scheda ③ Docker Desktop deve essere aperto; conviene costruire prima le immagini con `docker compose build`. L'interfaccia ha tre schede:

| Scheda | Cosa mostra | Preparato prima | Cosa fare dal vivo |
|---|---|---|---|
| ① Prova il modello | il modello evidenzia persone, luoghi e organizzazioni in una frase | il modello addestrato | scrivere frasi: risposta immediata |
| ② Risultati | tabella, speedup, qualità nel tempo, worker lento, guasti | tutti gli esperimenti | commentare |
| ③ Cluster Docker dal vivo | server e worker in container, F1 in tempo reale | le immagini Docker | avviare il cluster, uccidere un worker, uccidere e riavviare il server |

Nella scheda ③ i pulsanti **kill** e **🔄 Riavvia** eseguono `docker kill` e `docker compose start` sui container, e il grafico si aggiorna ogni 2 secondi.
