# Models

Qui ci sono i moduli dei modelli: gli encoder pre-addestrati e le parti che alleniamo.
Nessuno di questi file si lancia da solo: li usano gli script di `datasets/` (per estrarre
le feature) e di `training/` (per allenare).

## Il quadro in una riga

    clip (8 frame)  --TimeSformer (congelato)-->  768 dim  --testa video-->  128 dim, norma 1
    frase           --MPNet (congelato)------->   768 dim  --testa testo-->  128 dim, norma 1

Le due uscite stanno nello stesso spazio: il prodotto scalare è il coseno, e il retrieval
ordina le clip per coseno con la frase.

## I file

| File | Cosa contiene | Si allena? | Chi lo usa |
| :--- | :--- | :---: | :--- |
| `timesformer.py` | `TimesformerEncoder`: l'encoder video (TimeSformer base, pre-addestrato su Kinetics-400) | No | `datasets/extract_features.py`, `datasets/full_pipeline.py`, la demo |
| `text_encoders.py` | Tre encoder di testo con la stessa interfaccia: `BertEncoder`, `MpnetEncoder`, `ClipTextEncoder` | No | `datasets/extract_text_features.py` |
| `heads.py` | `ProjectionHead` e `DualHead`: le due teste di proiezione | Sì | `training/task.py`, `training/overfit_check.py` |
| `text_finetune.py` | `MpnetTail`: gli ultimi N layer di MPNet, per il fine-tuning parziale (Extra 1) | Sì | `training/task.py` (`FinetuneTask`) |

## Encoder video: `timesformer.py`

- Riceve una lista di clip, ognuna fatta da 8 immagini.
- Il preprocessing (ridimensionamento e normalizzazione) è quello del checkpoint.
- Dell'uscita si tiene solo il token CLS, cioè un vettore da 768 dim che riassume la clip.
- È congelato: si usa una volta sola per estrarre le feature, che poi si salvano su disco.

## Encoder di testo: `text_encoders.py`

Tutti e tre hanno il metodo `encode(frasi)`, che restituisce un array (n, dim):

- **BERT** (`bert-base-uncased`, 768 dim): modello di linguaggio generico; il vettore della
  frase è la media dei token, senza il padding.
- **MPNet** (`all-mpnet-base-v2`, 768 dim): allenato in modo contrastivo su coppie di frasi,
  quindi frasi simili hanno vettori vicini. È quello scelto per il modello finale.
- **CLIP testo** (`clip-vit-base-patch16`, 512 dim): la parte testuale di CLIP, allenata
  insieme alle immagini.

Il dizionario `ENCODERS` associa a ogni nome (`bert`, `mpnet`, `clip`) la sua classe.
I vettori si salvano su disco così come escono dall'encoder. Al caricamento
(`utils/features.py`) le baseline li normalizzano a norma 1; il training invece li
standardizza con media e deviazione del train (`utils/dataset.py`).

## Teste di proiezione: `heads.py`

Una testa per modalità, con la stessa struttura:

    Linear(768, H) -> GELU -> Dropout(p) -> Linear(H, d) -> normalizzazione L2

- `DualHead` contiene le due teste, indipendenti (non condividono pesi).
- Configurazione finale: H = 1024, d = 128, p = 0.3, circa 1,84 milioni di parametri in totale.
- I valori di default nel codice (d = 256, p = 0.1) sono quelli della prima run: la
  configurazione finale arriva da `train.py` (vedi `experiments/configs/final.yaml`).

## Fine-tuning parziale: `text_finetune.py`

Serve all'Extra 1, dove si allenano anche gli ultimi N layer di MPNet (nel progetto N = 4).

- I primi 12 − N layer restano congelati: la loro uscita si calcola una volta sola e si salva
  (`datasets/extract_text_hidden.py`).
- `MpnetTail` riceve quell'uscita, esegue gli ultimi N layer, fa la media dei token veri e
  normalizza, come fa MPNet completo.
- I pesi partono da quelli pre-addestrati: all'inizio l'uscita coincide con le feature congelate.
- La tabella del bias di posizione resta congelata; il dropout interno di MPNet (0,1) è attivo
  in training.
- Con N = 4 i parametri allenabili sono circa 28 milioni (contro 1,84 milioni delle sole teste).