# Evaluation

Qui ci sono le metriche e tutti gli script che misurano, confrontano e disegnano i
risultati: le baseline, la scelta degli iperparametri, la valutazione finale sul test e
le analisi. Nessuno script allena le teste (quello lo fa `training/`); al massimo
ricaricano i checkpoint già salvati.

## Gli script in ordine di uso

| Fase | Script | Cosa fa | Split |
| :--- | :--- | :--- | :---: |
| Metriche | `metrics.py` | R@K e rango mediano, usate da tutti | - |
| Prima del training | `baseline_zero_shot.py` | Baseline con proiezioni casuali: il "pavimento" | test |
| | `linear_alignment.py` | Baseline lineare (ridge) testo → video, e scelta dell'encoder di testo | val (test una volta) |
| | `text_diagnostics.py` | Com'è organizzato lo spazio del testo, senza video | train + val |
| | `representation_similarity.py` | CKA: quanto si somigliano le strutture di video e testo | val |
| Training | `plot_training.py` | Curve di una run (loss, R@10, τ) | val |
| | `grid_results.py` | Risultati della griglia di iperparametri e scelta della config | val |
| Test finale | `evaluate_test.py`, `final_figures.py`, `encoder_compare.py` | (parte 2) | test |
| Analisi | `error_analysis.py`, `plot_tsne.py`, `zero_shot_sinonimi.py`, `demo_clip_esterne.py` | (parte 2) | test |
| Extra 1 | `finetune_eval.py` | (parte 2) | test |

Regola usata ovunque: **tutte le scelte si fanno sul val**; il test si usa una volta sola,
alla fine, con modelli già scelti.

## Le metriche: `metrics.py`

Il compito è **testo → video**: ogni frase è una query e cerca tra tutti i video dello split.
Si ordinano i video per similarità con la frase e si guarda il **rango del primo video
giusto** (1 = in cima).

- **R@K**: percentuale di query con il primo video giusto entro i primi K (K = 1, 5, 10).
- **Rango mediano**: la mediana di quei ranghi (più basso è meglio).

Cosa vuol dire "giusto" (due versioni, stessa similarità):
- **esatto**: solo il video della stessa clip (stesso `narration_id`);
- **classe**: ogni video con lo stesso verbo e lo stesso nome. È il **criterio principale**
  (classe R@10), perché frasi come "open fridge" descrivono tante clip uguali.

E su quali query:
- **tutte**, oppure solo le **combinazioni nuove**: clip la cui coppia verbo + nome non
  compare mai nel train (misura quanto il modello generalizza). Si cerca sempre tra tutti
  i video.

Il rango si calcola senza ordinare (sarebbe lento su 10.000 × 10.000): si prende la
similarità più alta tra i video giusti e si contano i video che la superano.

    similarità della frase:  [0.9, 0.2, 0.7, 0.5]
    video giusti:            [ no,  no,  sì,  sì]
    miglior giusto = 0.7  ->  video sopra 0.7: uno solo (0.9)  ->  rango = 2

## Prima del training

### `baseline_zero_shot.py`: il pavimento

Proietta video e testo con due matrici **casuali e indipendenti** (mai allenate) e misura il
retrieval esatto sul test. Deve uscire al livello del caso (R@K = K/N, rango mediano
(N+1)/2): è il punto di partenza, senza il quale un R@K del modello allenato non dice niente.
Si ripete su 10 seed e si fa la media.

Le due matrici hanno seed diversi apposta: video e testo hanno tutti e due 768 dimensioni,
quindi con lo stesso seed sarebbero identiche e il risultato non sarebbe più casuale.

### `linear_alignment.py`: la baseline lineare (ridge)

Il modello più semplice che impara qualcosa: una matrice W che porta il testo nello spazio
video, trovata con la **ridge regression** in forma chiusa (nessuna epoca):

    W = (TᵀT + λI)⁻¹ TᵀV        T = testo del train, V = video del train (standardizzati)

Poi ogni frase del val diventa un "video previsto" (testo · W) e si confronta con il coseno
con tutti i video del val. λ si sceglie sul val su una griglia (da 1 a 100.000), per ogni
encoder. È servito anche a **scegliere l'encoder di testo** (MPNet) e fa da riferimento in
tutte le tabelle: un modello allenato deve battere il ridge.

    python src/evaluation/linear_alignment.py --encoder mpnet bert         # griglia di λ sul val
    python src/evaluation/linear_alignment.py --encoder mpnet --split test # una volta, λ dal val

### `text_diagnostics.py` e `representation_similarity.py`: studio degli encoder

Due diagnostiche senza training, fatte sul primo subset per capire gli encoder di testo:
- `text_diagnostics.py`: **anisotropia** (coseno medio tra frasi a caso: vicino a 1 vuol dire
  che tutte le frasi stanno nella stessa zona e il coseno distingue poco) e **purezza dei
  vicini** (le 10 frasi più vicine hanno lo stesso verbo? lo stesso nome?).
- `representation_similarity.py`: **CKA lineare** tra video e testo. Non confronta i vettori
  direttamente (spazi diversi), ma le relazioni: se due clip si somigliano nel video, le loro
  frasi si somigliano anche nel testo? 0 = strutture scorrelate, 1 = stessa struttura.

I risultati sul subset sono in `experiments/archivio_v1/logs/subset4p/`.

## Training e scelta degli iperparametri

### `plot_training.py`

    python src/evaluation/plot_training.py <nome run>

Legge il CSV di log di una run e disegna quattro pannelli: loss di train e val, esatto R@10,
classe R@10 (con il ridge come riferimento) e τ. Una linea verticale segna l'epoca scelta.
Output: `figures/training_<nome run>.png`.

### `grid_results.py`

Legge le run finite della griglia (48 configurazioni, seed 0) e per ognuna prende l'epoca
migliore, la stessa salvata nel checkpoint. Produce:
- la tabella di tutte le run ordinate per classe R@10 (`experiments/results/griglia_risultati.csv`);
- gli **effetti principali**: per ogni valore di un iperparametro, la media su tutte le run con
  quel valore (`figures/griglia_effetti_principali.png`);
- due heatmap delle interazioni (batch × τ, lr × dropout);
- i **seed**: le prime 5 configurazioni rilanciate con i seed 1 e 2, media e deviazione
  (`griglia_seed.csv`, `griglia_seed.png`).

Regola di scelta: due configurazioni sono **alla pari** se la differenza delle medie è minore
della deviazione standard più grande delle due; tra quelle alla pari vince la più semplice
(d più piccolo, poi dropout più alto). Le prime 5 sono risultate tutte alla pari, e ha vinto
d = 128, dropout 0,3, lr 1e-4, batch 256, τ fissa.

## Il test finale

### `evaluate_test.py`: la tabella finale

    python src/evaluation/evaluate_test.py --split val     # prova generale: il test non si tocca
    python src/evaluation/evaluate_test.py --split test    # una volta sola

Valuta **tutti i modelli con lo stesso codice e le stesse metriche**, in una sola tabella:

| Modello | Cos'è |
| :--- | :--- |
| caso | similarità casuali (esatto: valore teorico K/N) |
| baseline | proiezioni casuali non allenate, media su 10 seed |
| ridge | baseline lineare, con il λ scelto sul val |
| MLP diag | teste allenate con la loss classica, 3 seed |
| MLP classe | teste allenate con la loss multi-positivo (**modello finale**), 3 seed |

- I checkpoint da valutare sono fissati prima in `experiments/final/manifest.json`, con
  l'impronta (sha256) di ogni file: se un checkpoint è cambiato, lo script si ferma.
- Oltre a "tutte" e "combinazioni nuove" misura due sottoinsiemi zero-shot: query con un
  **nome mai visto** nel train (24) e con un **verbo mai visto** (2).
- Con `--split val` ricalcola i numeri già noti dal training: se coincidono, il codice di
  valutazione è giusto e si può passare al test.
- Il test si valuta **una volta sola**: se `final_test.csv` esiste già, lo script si ferma.
- Output: `experiments/final/final_test.csv` (una riga per modello e seed, più media e
  deviazione standard) e `final_test_ranks.npz` (il rango di ogni query per ogni modello,
  riusato dalle figure e dalle analisi senza ricalcolare niente).

Risultati sul test (media su 3 seed):

| Modello | esatto R@10 | classe R@10 | combinazioni nuove, classe R@10 | rango mediano classe |
| :--- | :---: | :---: | :---: | :---: |
| baseline | 0,10 | 4,22 | 0,81 | 406 |
| ridge | 6,33 | 50,16 | 10,48 | 10 |
| MLP diag | 15,95 | 70,56 | 14,13 | 3,3 |
| MLP classe | 14,27 | **73,68** | **14,76** | **2,3** |

### `final_figures.py`: le figure del test

Quattro figure, tutte con gli stessi modelli e gli stessi colori:
- `test_recall_k.png`: la curva R@K al variare di K, da 1 a tutti i video;
- `test_risultati.png`: la tabella finale come barre, con la deviazione sui seed;
- `test_combinazioni_nuove.png`: R@10 su tutte le query contro le combinazioni nuove;
- `test_matrice_similarita.png`: matrice frasi × video "stile CLIP" su 30 clip (6 classi × 5
  clip). In ogni cella la probabilità che la frase scelga quel video (softmax con τ = 0,07).
  Mostra il compromesso della loss: diag concentra la probabilità sulla diagonale, classe la
  distribuisce su tutto il blocco della classe.

### `encoder_compare.py`: MPNet contro BERT

Non valuta niente: mette in una tabella i risultati di `evaluate_test.py` lanciato con
`--encoder mpnet` e `--encoder bert` (stessa config per tutti e due). È stato fatto dopo il
test, quindi è solo informativo: il modello finale resta MPNet. Si usa la stessa regola
"alla pari" della griglia. Output: `experiments/results/encoder_compare.csv`.

## Le analisi

### `error_analysis.py`: dove sbaglia il modello

Quattro figure in `figures/analisi_*.png`:
1. **per verbo**: classe R@10 dei 12 verbi più frequenti del test;
2. **per frequenza**: classe R@10 con le query divise per quante clip della loro classe ci
   sono nel train (0 / 1–10 / 11–100 / oltre 100);
3. **tipi di errore**: il primo video trovato (top-1) è della classe giusta? se no, ha
   sbagliato il verbo, il nome o tutti e due?
4. **coppie confuse**: le 10 coppie (classe cercata → classe trovata) più frequenti tra gli
   errori del modello finale.

Le figure 1 e 2 leggono i ranghi salvati; la 3 e la 4 ricalcolano le similarità dai checkpoint.

### `plot_tsne.py`: lo spazio appreso

t-SNE porta gli embedding da 128 a 2 dimensioni cercando di tenere vicini i punti vicini. Si
leggono solo i vicinati (chi sta accanto a chi), non le distanze tra gruppi né gli assi.
Video e frasi sono nello stesso t-SNE, perché lo spazio è condiviso; il colore è il verbo.
- `tsne_spazio_appreso_test.png`: MLP diag contro MLP classe;
- `tsne_zero_shot_test.png`: dove cadono le clip con combinazioni nuove;
- `tsne_perplexity_test.png`: lo stesso con perplexity 15, 30, 50; se i gruppi restano, la
  struttura è reale e non un effetto del parametro.

### `zero_shot_sinonimi.py`: parole mai viste

Le frasi del test vengono riscritte cambiando una parola con un sinonimo che **non compare
mai** in train e val (lo script lo controlla e si ferma se non è vero): 9 nomi (pan → skillet,
tap → faucet, ...) e 4 verbi (take → grasp, wash → cleanse, ...). MPNet conosce il sinonimo,
le teste no. Nessun training: si ricodificano solo le frasi e si confronta il risultato con la
frase originale. Per i verbi si cambia la parola solo se non è seguita da una particella
("take out" resta com'è). Output: `experiments/final/zero_shot_sinonimi.csv` e
`figures/zero_shot_sinonimi.png`.

Risultato (MLP classe, classe R@10): nomi 79,9 → 72,0, verbi 73,5 → 66,2. Scende, ma resta
molto sopra il ridge.

### `demo_clip_esterne.py`: video fuori da EPIC-KITCHENS

    python src/evaluation/demo_clip_esterne.py
    python src/evaluation/demo_clip_esterne.py --query "slice watermelon"

Prende 6 clip scaricate da Pexels (elencate in `experiments/demo/clips.csv`) e ripete la
stessa catena del progetto: 8 frame uniformi, TimeSformer, testa video; frase, MPNet, testa
testo. Disegna la matrice frasi × clip con le miniature (`figures/demo_clip_esterne.png`);
con `--query` stampa la classifica delle clip per una frase libera. Risultato: 4 frasi su 6
trovano la loro clip al primo posto, anche "cut watermelon", che contiene una parola mai vista.

## Extra 1: `finetune_eval.py`

Valuta sul test, una volta sola, i 3 modelli con gli ultimi 4 layer di MPNet allenati e li
confronta con il modello finale congelato (letto da `final_test.csv`, non rivalutato).
Calcola anche i costi: parametri allenabili, secondi per epoca, ore per run, memoria.

| | parametri allenabili | secondi per epoca | ore per run | classe R@10 test |
| :--- | :---: | :---: | :---: | :---: |
| congelato | 1,84 M | ~6 | 0,11 | 73,68 ± 0,40 |
| fine-tuning N = 4 | 30,19 M | 234 | 4,95 | 71,54 ± 0,66 |

Il fine-tuning costa circa 40 volte di più e va leggermente peggio (overfitting). Output:
`experiments/final/finetune_test.csv`, `finetune_costi.csv`, `figures/finetune_costo_vs_recall.png`.