# Datasets

Qui ci sono gli script che portano dai video grezzi di EPIC-KITCHENS-100 alle feature
pronte per il training: scaricare, tagliare le clip, estrarre le feature video e testo,
creare lo split. Si lanciano una volta sola, in quest'ordine; i risultati finiscono in
`data/` (fuori da git).

## Il percorso dei dati

    annotazioni di retrieval (CSV)
      |
      |-- full_pipeline.py --> scarica i video, taglia le clip (cut_clips.py),
      |                        estrae le feature video (extract_features.py), cancella i video
      |                        => data/features/timesformer_k400_8f/timesformer_k400_8f.npz
      |
      |-- make_split.py    --> data/splits/split.csv (train / val / test)
      |
      |-- extract_text_features.py --> data/features/text/<encoder>.npz
      |-- extract_text_hidden.py   --> data/features/text/mpnet_hidden_L8.npz   (solo Extra 1)

Le feature video non dipendono dallo split; quelle di testo sì (leggono le frasi da
`split.csv`), quindi `make_split.py` va lanciato prima.

## I file

| File | Cosa fa | Output |
| :--- | :--- | :--- |
| `full_pipeline.py` | Tutto il video, a blocchi: scarica, taglia, estrae, cancella | feature video di tutte le 633 sessioni |
| `cut_clips.py` | Taglia i segmenti delle annotazioni in clip mp4 e sceglie gli 8 frame di ogni clip | `data/clips/clips/`, `data/clips/manifest/` |
| `extract_features.py` | Feature TimeSformer (768 dim) per ogni clip | `data/features/timesformer_k400_8f/` |
| `make_split.py` | Split train / val / test | `data/splits/split.csv`, `split_info.json` |
| `extract_text_features.py` | Feature delle frasi con un encoder di testo congelato | `data/features/text/<encoder>.npz` |
| `extract_text_hidden.py` | Uscita intermedia di MPNet per il fine-tuning (Extra 1) | `data/features/text/mpnet_hidden_L8.npz` |

Le cartelle:
- `epic-kitchens-100-annotations/`: le annotazioni ufficiali (CSV di retrieval, classi di
  verbi e nomi, informazioni sui video come gli fps).
- `epic-kitchens-download-scripts/`: lo script ufficiale di download, più
  `parallel_download.py`, scritto da noi, che scarica ogni video a pezzi in parallelo
  (il server limita la velocità di ogni singola connessione) e controlla l'md5.
- `dataset-exploration/`: lo studio iniziale dei partecipanti (quante clip, sessioni e
  classi ha ciascuno), usato per scegliere il primo subset.

## Video: `full_pipeline.py`, `cut_clips.py`, `extract_features.py`

Tutti i video pesano circa 1,1 TB, troppo per il disco. Per questo `full_pipeline.py`
lavora a blocchi di circa 10 GB:

1. scarica i video del blocco (mentre si elabora un blocco, si scarica il successivo);
2. ricontrolla l'md5, poi taglia le clip ed estrae le feature;
3. cancella clip e video solo se la sessione ha una feature per ogni clip delle annotazioni;
4. aggiorna il file unico delle feature.

Si può interrompere e rilanciare: le sessioni già complete si saltano.

Per ogni clip:
- **Taglio** (`cut_clips.py`): l'inizio e la fine si leggono dalle annotazioni e il segmento
  si taglia con ffmpeg, senza audio. Il file si scrive prima con un nome temporaneo e poi si
  rinomina, così un'interruzione non lascia clip a metà.
- **Frame**: si scelgono 8 frame distribuiti in modo uniforme dal primo all'ultimo. Per esempio
  una clip di 120 frame dà [0, 17, 34, 51, 68, 85, 102, 119]. Gli indici si scrivono nel
  manifest della sessione.
- **Feature** (`extract_features.py`): si leggono solo quegli 8 frame, si portano a lato corto
  224 e passano in TimeSformer; si salva il token CLS (768 dim) con il `narration_id` della
  clip. Un file per sessione, poi tutti uniti in un unico `.npz`.

Risultato: 76.885 feature, esattamente una per ogni clip delle annotazioni di retrieval
(67.217 train + 9.668 test).

`cut_clips.py` ed `extract_features.py` si possono lanciare anche da soli, su alcuni
partecipanti: è così che è stato fatto il primo subset.

## Split: `make_split.py`

    python src/datasets/make_split.py

- **Test**: tutte le clip del test ufficiale. Non si usano fino alla valutazione finale.
- **Val**: il 15% delle sessioni di train di ogni partecipante, scelte a caso con seed fisso.
- **Train**: il resto.

Il val è fatto di **sessioni intere** e non di clip a caso: clip vicine nella stessa sessione
si somigliano molto (stessa cucina, stessa luce), e un val di clip sparse darebbe risultati
troppo ottimisti.

Risultato: train 56.430 clip, val 10.787 (78 sessioni), test 9.668. Lo script stampa anche
quante clip di val e test hanno una coppia verbo + nome che non compare mai nel train
(le "combinazioni nuove": 399 nel val, 420 nel test).

## Testo: `extract_text_features.py` ed `extract_text_hidden.py`

    python src/datasets/extract_text_features.py --encoder mpnet bert
    python src/datasets/extract_text_hidden.py --layers 4

- Molte clip hanno la stessa frase ("turn on tap"): ogni frase diversa si codifica una sola
  volta (18.003 frasi per 76.885 clip) e poi il vettore si copia su tutte le sue clip.
- `extract_text_features.py` salva un vettore per clip, con il suo `narration_id`, nello stesso
  formato delle feature video, così si possono allineare.
- `extract_text_hidden.py` serve solo all'Extra 1: salva l'uscita del layer 8 di MPNet per ogni
  frase diversa (i layer 1–8 restano congelati, quindi basta calcolarla una volta). Alla fine
  controlla che gli ultimi 4 layer, applicati a quello che ha salvato, ridiano le stesse
  feature di `mpnet.npz`.