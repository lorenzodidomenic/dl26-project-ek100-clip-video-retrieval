# Training

Qui c'è tutto quello che serve per allenare le teste di proiezione: la loss, il modulo
Lightning, il ciclo di training, la griglia di iperparametri e un test di controllo.
Gli encoder restano congelati: si allenano solo le teste (e, nell'Extra 1, gli ultimi
layer di MPNet). Il test non si usa mai qui, solo train e val.

## I file

| File | Cosa contiene | Si lancia? |
| :--- | :--- | :---: |
| `loss.py` | La loss InfoNCE simmetrica, classica e multi-positivo, con la temperatura τ | No |
| `task.py` | `RetrievalTask` e `FinetuneTask`: i moduli Lightning (modello + loss + ottimizzatore + metriche di val) | No |
| `callbacks.py` | `MetricHistoryCallback`: storico per epoca, CSV di log e riga a schermo | No |
| `train.py` | Una run di training completa | Sì |
| `grid.py` | La griglia di iperparametri: lancia `train.py` una volta per configurazione | Sì |
| `overfit_check.py` | Test di controllo: le teste devono memorizzare poche coppie | Sì |

## La loss: `loss.py`

Per un batch di B coppie (video, frase) si costruisce la matrice delle similarità

    S = Z_testo · Z_video^T / τ        (B x B, riga = frase, colonna = video)

e si applica la cross-entropy in tutte e due le direzioni (frase → video e video → frase),
facendo la media delle due.

- **Classica (`diag`)**: per ogni riga l'unica coppia giusta è quella sulla diagonale; tutte
  le altre clip del batch sono negativi.
- **Multi-positivo (`frase` o `classe`)**: sono giuste tutte le clip del batch con la stessa
  etichetta (stessa frase, oppure stessa coppia verbo + nome). Il target di una riga è
  diviso in parti uguali tra i suoi positivi.

  Esempio con 4 clip ed etichette di classe [A, B, A, C]: la riga della clip 1 ha come
  target [0.5, 0, 0.5, 0], perché anche la clip 3 è "aprire frigo". Con la loss classica la
  clip 3 verrebbe spinta via come se fosse sbagliata.
- Se tutte le etichette del batch sono diverse, le due versioni danno esattamente la stessa loss.
- **Temperatura τ**: parte da 0,07 e può essere appresa (si impara log τ, così resta positiva,
  ed è tenuta tra 0,01 e 0,5) oppure restare fissa.

Il modello finale usa la loss multi-positivo per classe e τ fissa a 0,07.

## Il modulo Lightning: `task.py`

`RetrievalTask` tiene insieme le teste (`DualHead`), la loss e l'ottimizzatore, e dice a
Lightning cosa fare a ogni passo. Il ciclo vero (epoche, backward, early stopping,
checkpoint) lo gestisce `pl.Trainer`.

- **Train**: per ogni batch calcola la loss, loggata come `train/loss`.
- **Val**: per ogni batch calcola la loss e mette da parte gli embedding. A fine epoca
  costruisce la matrice frasi × video sull'intero val e calcola le metriche di retrieval
  (esatto, classe, combinazioni nuove). Non si possono fare batch per batch, perché ogni
  frase deve cercare tra tutti i video del val.
- **Ottimizzatore**: AdamW, con weight decay sulle teste ma non su τ.
- **Statistiche di standardizzazione** del train (media e deviazione): sono salvate dentro il
  checkpoint, così la valutazione sul test usa le stesse.

`FinetuneTask` (Extra 1) è la stessa cosa con in più `MpnetTail`: il testo arriva come
output intermedio di MPNet, passa negli ultimi N layer, si standardizza con le statistiche
del train e poi entra nella testa del testo. Gli strati di MPNet hanno un loro learning
rate (`--lr-text`, 1e-5), più piccolo di quello delle teste.

## Il log: `callbacks.py`

`MetricHistoryCallback` a ogni epoca:
- aggiunge le metriche allo storico `history`;
- riscrive il CSV `experiments/logs/train_<nome>.csv` (una riga per epoca);
- stampa una riga a schermo, con un asterisco se il criterio è migliorato.

Con il fine-tuning aggiunge al CSV due colonne: i secondi dell'epoca e la memoria di picco.

## Una run: `train.py`

    python src/training/train.py --config experiments/configs/final.yaml            # modello finale
    python src/training/train.py --config experiments/configs/final.yaml --seed 1   # altro seed
    python src/training/train.py --config experiments/configs/finetune.yaml         # Extra 1

- **Iperparametri**: valgono prima i default di `train.py`, poi il file YAML di `--config`,
  poi le opzioni scritte a mano (che vincono su tutto).
- **Dati**: il train viene mescolato a ogni epoca; il val ha sempre gli stessi batch, così
  le variazioni della loss di val dipendono solo dal modello.
- **Criterio**: classe R@10 sul val. L'early stopping si ferma dopo 10 epoche senza
  miglioramenti e si salva solo l'epoca migliore.
- **Nome della run**: costruito dagli iperparametri, per esempio
  `mpnet_h1024_d128_p0.3_lr0.0001_b256_taufix_posclasse_s0` (con `_ft4` per il fine-tuning).
- **Device**: CPU di default. Il modello è piccolo e su MPS lo stesso seed non garantisce lo
  stesso risultato.
- **Output**: il CSV in `experiments/logs/`, il checkpoint in `experiments/checkpoints/<nome>.ckpt`
  e la run su wandb (progetto `dl26-ek100-clip-retrieval`).

## La griglia: `grid.py`

Legge `experiments/configs/grid.yaml` (48 configurazioni: lr × dropout × τ × batch × d) e
lancia `train.py` una volta per configurazione, ognuna in un processo separato.

- Una run già finita (log completo e checkpoint presente) si salta: si può interrompere e
  rilanciare, e riparte dalla prima non finita.
- `--seeds 1 2 --only <nomi>` rilancia solo alcune configurazioni con altri seed.
- `--positives classe` rilancia le configurazioni scelte con la loss multi-positivo.
- `--dry-run` elenca le run e dice quali sono già fatte, senza lanciare niente.

## Il test di controllo: `overfit_check.py`

    python src/training/overfit_check.py
    python src/training/overfit_check.py --finetune-layers 4

Prende 256 coppie del train, con frasi tutte diverse, e allena le teste solo su quelle,
senza dropout. Se il codice è giusto il modello le memorizza: loss quasi zero e R@1 quasi
100%. Se non ci riesce c'è un bug, di solito coppie video-testo disallineate o la
diagonale della loss sbagliata. Le frasi devono essere diverse perché due frasi identiche
hanno lo stesso vettore, e il modello non può sapere quale dei due video è quello giusto.