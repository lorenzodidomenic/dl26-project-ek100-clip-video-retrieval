# Codice sorgente

Tutto il codice del progetto. Ogni cartella ha un suo README con i dettagli.

## Le cartelle

| Cartella | Cosa contiene | Si lancia? |
| :--- | :--- | :---: |
| `datasets/` | Dai video grezzi alle feature: download, taglio delle clip, feature video e testo, split | Sì, una volta sola |
| `models/` | Gli encoder congelati (TimeSformer, MPNet, BERT, CLIP testo), le teste di proiezione e gli ultimi layer di MPNet per l'Extra 1 | No |
| `utils/` | Caricamento delle feature allineate per clip e Dataset PyTorch | No |
| `training/` | Loss InfoNCE, modulo Lightning, training, griglia di iperparametri, test di overfit | Sì |
| `evaluation/` | Metriche, baseline, valutazione finale sul test, figure e analisi | Sì |

## Chi usa cosa

    datasets/  ──usa──>  models/ (encoder congelati)
        │
        └─ produce le feature in data/
                    │
    utils/  <── le legge ──┘
      │
      ├──>  training/    ──usa──>  models/ (teste)   ──>  checkpoint in experiments/
      │
      └──>  evaluation/  ──usa──>  training/ (ricarica i checkpoint), models/

- `models/` e `utils/` sono "librerie": non si lanciano, le importano gli altri.
- `datasets/`, `training/` ed `evaluation/` contengono gli script da lanciare.
- `evaluation/metrics.py` è usato anche da `training/`: le metriche sul val durante il training
  sono le stesse della valutazione finale.

## Come si lanciano gli script

Sempre dalla radice del progetto, con l'ambiente attivo:

    python src/training/train.py --config experiments/configs/final.yaml

Ogni script aggiunge da solo `src/` ai percorsi di Python, quindi gli import sono del tipo
`from models.heads import DualHead`, senza `src.` davanti. I percorsi dei dati
(`data/`, `experiments/`, `figures/`) sono calcolati a partire dalla posizione del file,
quindi non dipendono dalla cartella da cui si lancia.

L'ordine completo dei passi (dati → baseline → training → test → analisi) è nel README
principale, nella sezione della pipeline.