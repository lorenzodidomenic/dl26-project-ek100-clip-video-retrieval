# Utils

Funzioni di supporto usate da quasi tutti gli script: caricare le feature già estratte,
allinearle e trasformarle nel Dataset PyTorch del training. Nessun file si lancia da solo.

## I file

| File | Cosa contiene | Chi lo usa |
| :--- | :--- | :--- |
| `features.py` | Lettura di `split.csv` e dei file di feature, allineati per clip | quasi tutti gli script di `evaluation/` e `dataset.py` |
| `dataset.py` | `FeaturePairs` e `HiddenPairs`: i Dataset del training, più le etichette dei positivi | `training/`, alcuni script di `evaluation/` |

## Caricare le feature: `features.py`

I file delle feature non hanno le righe nello stesso ordine: il video è salvato sessione per
sessione, il testo nell'ordine di `split.csv`. Per questo le righe si cercano sempre per
`narration_id` (l'identificativo della clip), mai per posizione. Un errore di allineamento
non darebbe nessun errore, ma renderebbe sbagliato ogni risultato.

- `load_split(split)`: le righe di `split.csv` di uno split (train, val o test).
- `load_pair(encoder, split)`: restituisce video (n, 768), testo (n, d) e i metadati della
  clip (id, partecipante, frase, classe del verbo, classe del nome). La riga i è la stessa
  clip in tutti e tre. Se una clip manca da un file di feature, si ferma con un errore.
- Di default normalizza ogni vettore a norma 1 (L2): serve alla baseline zero-shot e al ridge.
  Il training invece chiede le feature grezze (`normalize=False`) e le standardizza.
- `write_csv(path, righe)`: scrive una lista di dizionari in un CSV, creando la cartella.

## Il Dataset del training: `dataset.py`

`FeaturePairs(encoder, split)` è il Dataset usato in training. Ogni elemento è una clip:

    (feature video, feature testo, etichetta dei positivi)

- Le feature sono tutte in memoria: si caricano una volta sola con `load_pair`, non a
  ogni elemento.
- **Standardizzazione**: a ogni dimensione si toglie la media e si divide per la deviazione.
  Media e deviazione si calcolano solo sul train; val e test le ricevono dal train
  (`stats=ds_train.stats`), così nessuna informazione di val o test entra nel modello.
  Se si prova a calcolarle su val o test, si ferma con un errore.
- **Etichette dei positivi** (servono alla loss, vedi `training/loss.py`): due clip con la
  stessa etichetta sono positive tra loro.
  - `diag`: ogni clip ha un'etichetta sua, quindi la loss è la InfoNCE classica;
  - `frase`: stessa narrazione;
  - `classe`: stesso verbo e stesso nome.

  Nel train ci sono 56.430 clip, ma solo 14.078 frasi diverse e 3.357 coppie verbo + nome.

`HiddenPairs(split, keep)` serve all'Extra 1 (fine-tuning parziale di MPNet). È uguale a
`FeaturePairs`, ma il testo è l'uscita intermedia di MPNet (layer 12 − N), letta dal file
`mpnet_hidden_L<keep>.npz`. Le frasi hanno lunghezze diverse, quindi ogni elemento ha un
numero diverso di token.

`pad_collate` mette insieme un batch di `HiddenPairs`: allunga le frasi corte con del padding
fino alla più lunga del batch e costruisce una maschera (1 sui token veri, 0 sul padding),
così il padding non entra nella media.