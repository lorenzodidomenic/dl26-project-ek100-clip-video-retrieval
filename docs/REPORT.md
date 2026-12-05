# Vision-Language Alignment with CLIP for Video

- **Group ID**: Lorenzo Didomenico
- **Autore**: Lorenzo Didomenico (matricola 1000040210)

---

## 1. Introduzione e obiettivo

Cercare un video in un archivio di solito vuol dire cercare tra i suoi metadati: titoli,
tag, descrizioni scritte a mano. Il **retrieval testo → video** vuole potenziale la ricerca cercando nel
contenuto: data una frase libera, come "cut onion", restituire i video in cui si vede
quell'azione, ordinati dal più pertinente. Per farlo bisogna portare video e frasi in uno
**spazio comune** in cui un video e la frase che lo descrive siano vicini.

L'idea del progetto è quella di CLIP [2]: due encoder, uno per modalità, e una loss
contrastiva che avvicina le coppie giuste e allontana quelle sbagliate. Qui l'idea è
applicata ai video di **EPIC-KITCHENS-100** [1], che ha queste caratteristiche:
- i video sono **egocentrici** (girati dalla testa di chi cucina.
- le frasi sono **brevi e ripetitive** ("take plate", "open cupboard"): molte clip diverse
  hanno la stessa descrizione;
- molte azioni differiscono solo per la **direzione del movimento** ("take" e "put",
  "turn on" e "turn off"), con gli stessi oggetti e la stessa scena.

**Obiettivo.** Costruire un sistema di retrieval testo → video che, partendo da encoder
pre-addestrati e **congelati** (TimeSformer [3] per il video, MPNet [4, 5] per il testo),
alleni solo un piccolo modulo con una Contrastive Loss, e misurarne la
qualità con R@1, R@5, R@10 e su query **zero-shot** (combinazioni di verbo e nome, o
parole, mai viste in training).

**Ipotesi iniziale.** Le feature dei due encoder pre-addestrati contengono già
l'informazione necessaria, ma in spazi diversi e non allineati: una proiezione casuale non
funziona, una proiezione lineare allenata deve funzionare in parte, e un modulo non
lineare allenato con contrastive loss deve migliorare nettamente. Ci si aspetta inoltre che
la ripetizione delle frasi renda la contrastive loss classica poco adatta, perché tratta come
sbagliate clip che mostrano la stessa azione.

**Risultato principale.** Il modello finale trova un video della classe giusta tra i primi 10
nel **73,7%** delle query del test, contro il 50,2% della baseline lineare e il 4,2% della
proiezione casuale; il rango mediano del primo video giusto è circa 2.

## 2. Contributo e valore aggiunto

In sintesi: si è costruito un sistema di retrieval testo → video su EPIC-KITCHENS-100 con
encoder congelati e un modulo di allineamento MLP allenato con InfoNCE. I punti principali del progetto sono:

1. **Pipeline completa sul dataset intero.** Download, taglio, estrazione delle feature di
   tutte le 76.885 clip della challenge, a blocchi per stare in un disco da poche decine di GB,
   con controlli di integrità (md5, una feature per ogni clip).
2. **Loss multi-positivo per classe.** Una variante di InfoNCE in cui sono positive tutte le
   clip del batch con lo stesso verbo e lo stesso nome, motivata da un'analisi dei dati
   (nel 47% dei batch una riga ha un'altra clip della stessa classe). Migliora il criterio
   principale di circa 3 punti rispetto alla loss classica.
3. **Protocollo di valutazione rigoroso.** Tutte le scelte sul validation (fatto di sessioni
   intere), 3 seed per ogni configurazione con una regola di scelta esplicita, checkpoint
   finali fissati con la loro impronta sha256 e **test usato una volta sola**.
4. **Zero-shot su più livelli.** Oltre alle combinazioni verbo + nome nuove, un esperimento
   con **sinonimi mai visti** nelle frasi del test, che misura quanto il modello sfrutta la
   conoscenza linguistica dell'encoder congelato.
5. **Analisi degli errori e fine-tuning (obiettivi extra).** Analisi delle coppie verbo + nome
   più confuse e fine-tuning parziale di MPNet, con misura dei costi computazionali.

## 3. Dati utilizzati

### 3.1 Provenienza

Il progetto usa **EPIC-KITCHENS-100** [1], un dataset di video egocentrici in cui 37 persone
svolgono attività quotidiane nella propria cucina. Si usano le annotazioni della challenge
**Multi-Instance Retrieval**: ogni clip è un breve segmento di video associato a una frase in
inglese che descrive l'azione (*narrazione*, per esempio "open cupboard") e a due etichette, la
**classe del verbo** (97 classi) e la **classe del nome** (300 classi). In questo lavoro due clip
sono "della stessa azione" se hanno lo stesso verbo e lo stesso nome; questa coppia è chiamata
*classe*.

Le annotazioni di retrieval contengono **76.885 clip** (67.217 nel train ufficiale e 9.668 nel
test ufficiale), tratte da **633 sessioni** video di 34 partecipanti. Le clip sono brevi (durata
mediana 1,6 s, 95% sotto gli 11 s) e le frasi molto corte (circa 3 parole in media).

### 3.2 Preparazione dei dati

I video completi occupano molto spazio disco. Per ottimizzare è stata quindi scritta una
pipeline che lavora a blocchi di circa 10 GB: scarica i video del blocco (in parallelo, con
verifica dell'md5), taglia le clip secondo i tempi delle annotazioni, ne estrae le feature e
cancella i video, solo dopo aver verificato che ogni clip della sessione abbia la sua feature.
Così sono state estratte le feature di tutte le 76.885 clip.

Le prime prove (pipeline, baseline, primo training) sono state fatte su un sottoinsieme di
4 partecipanti; **tutti i risultati riportati sono sul dataset completo**.

Preprocessing:
- **video**: da ogni clip si prendono 8 frame distribuiti in modo uniforme dal primo all'ultimo,
  con il lato corto portato a 224 pixel; ritaglio e normalizzazione sono quelli del modello
  pre-addestrato;
- **testo**: le frasi si usano così come sono; ogni frase distinta si codifica una sola volta;
- **feature**: prima del training ogni dimensione è standardizzata con media e deviazione
  standard calcolate **solo sul train** e applicate identiche a validation e test.

Non si è usata data augmentation: le feature sono estratte una volta sola da encoder congelati.

### 3.3 Split

- **Test**: il test ufficiale della challenge, usato una sola volta per la valutazione finale.
- **Validation**: per ogni partecipante il 15% delle sue sessioni di train, scelte a caso con seed
  fisso (78 sessioni).
- **Train**: le sessioni di train rimanenti.

Il validation è formato da **sessioni intere** e non da clip a caso: clip vicine nella stessa
sessione si somigliano molto (stessa cucina, luce, oggetti), e un validation di clip sparse
darebbe risultati troppo ottimistici.

**Tabella 1**: statistiche degli split.

| | Train | Validation | Test |
| :--- | ---: | ---: | ---: |
| Clip | 56.430 | 10.787 | 9.668 |
| Sessioni | 417 | 78 | 138 |
| Frasi distinte | 14.078 | 3.606 | 3.835 |
| Classi verbo + nome | 3.357 | 1.315 | 1.352 |
| Clip con combinazione verbo + nome assente dal train | – | 399 | 420 |
| Clip con un nome mai visto nel train | – | 28 | 24 |
| Clip con un verbo mai visto nel train | – | 1 | 2 |

Due caratteristiche dei dati condizionano le scelte successive:
- **le frasi si ripetono molto**: nel train ci sono 56.430 clip ma solo 14.078 frasi distinte
  ("turn on tap" compare 876 volte). Nel test il 73,6% delle query ha la stessa identica frase di
  almeno un'altra clip: per queste nessun modello può distinguere la clip esatta, perché la frase
  produce lo stesso vettore;
- **verbi e nomi del test sono quasi tutti già visti**: solo 24 clip hanno un nome nuovo e 2 un
  verbo nuovo. Le combinazioni verbo + nome nuove (420 clip) sono invece abbastanza numerose da
  dare una misura affidabile della generalizzazione.

## 4. Metodologia e architettura

### 4.1 Architettura

**Figura 1**: schema del sistema. Gli encoder sono congelati; si allenano solo le due teste.

```
clip (8 frame) --> TimeSformer (congelato) --> 768 dim --> testa video --> 128 dim, norma 1 --+
                                                                                              +--> coseno
frase          --> MPNet (congelato) ------> 768 dim --> testa testo --> 128 dim, norma 1 --+
```

- **Encoder video**: TimeSformer base [3], pre-addestrato su Kinetics-400 [11]. Di ogni clip si
  tiene il token CLS dell'ultimo strato (768 dimensioni).
- **Encoder testo**: MPNet (`all-mpnet-base-v2`) [4, 5], un modello di frasi allenato in modo
  contrastivo su coppie di frasi; il vettore della frase è la media dei token (768 dimensioni).
  È stato scelto con la baseline lineare sul validation, contro BERT [6] (sul sottoinsieme
  iniziale anche contro la parte testuale di CLIP): con il ridge, classe R@10 di 52,9 per MPNet
  contro 49,6 per BERT.
- **Teste di proiezione** (il modulo di allineamento della traccia): una MLP per video e una per testo, con
  la stessa struttura e pesi indipendenti:

  `Linear(768, 1024) → GELU → Dropout(0,3) → Linear(1024, 128) → normalizzazione L2`

  Dopo la normalizzazione il prodotto scalare tra due vettori è il loro coseno. In totale le
  teste hanno 1,84 milioni di parametri (Tabella 2).

**Tabella 2**: parametri per strato. Uno strato `Linear(in, out)` ha in × out pesi più out bias;
GELU, Dropout e normalizzazione L2 non hanno parametri.

| Componente | Strato | Parametri | Allenato |
| :--- | :--- | ---: | :---: |
| Encoder video | TimeSformer base (intero) | 121.258.752 | no |
| Encoder testo | MPNet: embedding | 23.841.024 | no |
| | MPNet: 12 layer transformer (7.087.872 ciascuno) | 85.054.464 | no |
| | MPNet: bias di posizione relativa + pooler (non usato) | 590.976 | no |
| Testa video | Linear(768, 1024): 768 × 1024 + 1024 | 787.456 | sì |
| | GELU, Dropout(0,3) | 0 | – |
| | Linear(1024, 128): 1024 × 128 + 128 | 131.200 | sì |
| | Normalizzazione L2 | 0 | – |
| Testa testo | stessa struttura della testa video | 918.656 | sì |
| Loss | temperatura τ (fissa a 0,07) | 1 | no |
| **Totale allenato, modello finale** | due teste | **1.837.312** | |
| Extra 1 (sezione 5.5) | + ultimi 4 layer di MPNet (4 × 7.087.872) | 28.351.488 | sì |
| **Totale allenato, fine-tuning** | due teste + 4 layer di MPNet | **30.188.800** | |

Le parti allenate sono circa lo 0,8% dei parametri totali (circa 232 milioni): quasi tutto il lavoro
di rappresentazione è affidato agli encoder pre-addestrati.

### 4.2 Loss

Per un batch di B coppie (video, frase) si calcola la matrice delle similarità

  S = Z_testo · Z_videoᵀ / τ  (B × B, riga = frase, colonna = video)

e si applica la cross-entropy nelle due direzioni (frase → video e video → frase), facendo la
media: è la **InfoNCE simmetrica** [7] usata da CLIP. Nella versione classica (*diag*), per ogni
riga l'unico video giusto è quello sulla diagonale e tutti gli altri del batch sono negativi.

Su EPIC-KITCHENS questo crea un problema: in un batch di 256 clip il 25% delle righe ha un'altra
clip con la **stessa frase** e il 47% un'altra clip della **stessa classe**. La loss classica le
spinge via come se fossero sbagliate; con frasi identiche chiede addirittura una cosa impossibile,
perché lo stesso vettore di testo dovrebbe scegliere due video diversi.

Si è quindi usata una **variante multi-positivo** [8, 9]: ogni clip ha un'etichetta e sono
positive tutte le coppie del batch con la stessa etichetta; il target di una riga è la
distribuzione uniforme sui suoi positivi. Per esempio, con etichette [A, B, A, A] il target della
prima riga è [1/3, 0, 1/3, 1/3]. Si sono confrontate tre etichette: *diag* (InfoNCE classica),
*frase* (stessa narrazione) e *classe* (stesso verbo e nome). Se tutte le etichette del batch sono
diverse, la variante coincide con la loss classica.

La temperatura τ può essere appresa (si impara log τ, limitata tra 0,01 e 0,5) oppure fissa a 0,07.

### 4.3 Baseline

- **Caso**: similarità casuali. Per il retrieval esatto si usa il valore teorico (R@K = K/N,
  rango mediano (N+1)/2).
- **Proiezione casuale** (obiettivo minimo 1): le feature dei due encoder congelati passano per
  due strati lineari **non allenati** (pesi casuali indipendenti, 256 dimensioni) e si confrontano
  con il coseno. Media su 10 seed.
- **Ridge** (baseline lineare allenata): una matrice W porta il testo nello spazio video,
  W = (TᵀT + λI)⁻¹TᵀV, in forma chiusa sulle feature standardizzate del train; λ = 1000 scelto sul
  validation. Fa da riferimento: un modello non lineare deve batterla.

### 4.4 Metriche e definizione di zero-shot

Il compito è **testo → video**: ogni frase è una query che cerca tra **tutti** i video dello split
(9.668 nel test). Si ordinano i video per coseno e si guarda il rango del primo video giusto:
- **R@K** (K = 1, 5, 10): percentuale di query con il primo video giusto entro i primi K;
- **rango mediano**: la mediana di quei ranghi.

Ogni metrica è calcolata in due versioni:
- **esatto**: giusto solo il video della stessa clip;
- **classe**: giusto ogni video con lo stesso verbo e lo stesso nome (in media circa 50 per query).
  **Classe R@10 è il criterio principale**: con frasi così ripetute la versione esatta misura in
  gran parte l'impossibilità di distinguere clip con la stessa frase.

**Zero-shot.** Le teste vedono in training solo le frasi del train; si definiscono quattro
sottoinsiemi di query del test su cui misurare la generalizzazione:
1. **combinazione nuova** (420 query): verbo e nome visti nel train, ma mai insieme;
2. **nome mai visto** (24 query) e **verbo mai visto** (2 query) in nessuna frase di train;
3. **sinonimi mai visti**: frasi del test riscritte sostituendo una parola con un sinonimo che
   non compare in nessuna frase di train e validation (9 nomi, per esempio pan → skillet e
   tap → faucet, e 4 verbi, per esempio take → grasp). MPNet conosce il sinonimo dal
   pre-addestramento, le teste no. Non serve nessun training aggiuntivo.

In tutti i casi si cerca comunque tra tutti i video del test.

### 4.5 Training e protocollo

- **Ottimizzazione**: AdamW [13] (weight decay 1e-2 sulle teste, non su τ), learning rate 1e-4,
  batch 256, fino a 200 epoche con **early stopping** dopo 10 epoche senza miglioramento di classe
  R@10 sul validation; si salva l'epoca migliore. Il training usa PyTorch Lightning, con log su
  Weights & Biases.
- **Hardware**: un portatile (CPU a 8 core, 8 GB di RAM). Le feature sono estratte una volta sola;
  il training delle teste gira su CPU in circa 6 s per epoca (7 minuti per run).
- **Controllo preliminare**: un test di overfit su 256 coppie (le teste devono memorizzarle, loss
  vicino a zero e R@1 vicino al 100%) per escludere errori di allineamento tra video e frasi.
- **Protocollo di scelta**: tutte le scelte si fanno sul validation, con 3 seed (0, 1, 2) per ogni
  configurazione candidata. Due configurazioni sono **alla pari** se la differenza delle medie è
  minore della deviazione standard più grande delle due; tra quelle alla pari vince la più semplice
  (d più piccolo, dropout più alto, τ fissa). I 6 checkpoint finali (loss diag e classe, 3 seed)
  sono fissati in un file manifest con la loro impronta sha256 prima di toccare il test, che si
  valuta **una volta sola**.

**Tabella 3**: configurazione finale e come è stata scelta.

| Iperparametro | Valore | Scelto con |
| :--- | :--- | :--- |
| Encoder di testo | MPNet | ridge sul validation |
| Dimensione nascosta H | 1024 | fissata |
| Dimensione dello spazio comune d | 128 | griglia di 48 configurazioni + seed |
| Dropout | 0,3 | griglia + seed |
| Learning rate | 1e-4 | griglia + seed |
| Batch | 256 | griglia, poi mini-griglia con la loss classe |
| τ | fissa a 0,07 | griglia, poi mini-griglia |
| Loss | multi-positivo per classe | ablation diag / frase / classe, 3 seed |

## 5. Risultati e discussione

### 5.1 Scelta del modello sul validation

**Griglia di iperparametri.** Con la loss classica si sono provate 48 configurazioni
(lr {1e-4, 1e-3} × dropout {0,1, 0,3} × τ {fissa, appresa} × batch {128, 256, 512} × d {128, 256}).
Tutte battono il ridge (52,9) e stanno in un intervallo stretto, da 68,2 a 71,7 di classe R@10. Gli
effetti principali sono piccoli: lr 1e-4 e τ fissa valgono circa +0,8 punti ciascuno, dropout 0,3
circa +0,5; batch e d quasi niente. Le prime 5 configurazioni, rilanciate con 3 seed, sono risultate
**tutte alla pari** (le differenze erano sotto il rumore tra seed): ha vinto la più semplice,
d = 128, dropout 0,3, lr 1e-4, batch 256, τ fissa, che era anche quella con la media più alta
(72,17 ± 0,56).

**Ablation della loss.** Con questa configurazione si sono confrontate le tre loss (Tabella 4).

**Tabella 4**: validation, media ± deviazione standard su 3 seed.

| Loss | classe R@10 | esatto R@10 | combinazioni nuove, classe R@10 |
| :--- | :---: | :---: | :---: |
| ridge (riferimento) | 52,89 | 6,09 | 8,27 |
| diag (InfoNCE classica) | 72,17 ± 0,56 | **15,89 ± 0,22** | 17,38 ± 1,88 |
| frase | 72,07 ± 0,59 | 15,75 ± 0,18 | 16,71 ± 1,88 |
| **classe** | **75,51 ± 0,62** | 13,80 ± 0,05 | **17,46 ± 1,04** |

La loss *classe* guadagna circa 3,3 punti sul criterio principale, ben oltre la deviazione tra
seed. La loss *frase* invece è equivalente a *diag*: trattare come positive le frasi identiche
toglie la contraddizione, ma non insegna al modello che "open cupboard" e "open the cupboard" sono
la stessa azione. Il prezzo della loss *classe* è sull'**esatto** (−2 punti): se il modello
impara che tutte le clip della stessa classe sono equivalenti, smette di distinguere tra loro.
È il compromesso atteso, e coerente con il criterio scelto.

Una mini-griglia con la loss classe (batch {128, 256, 512} × τ {fissa, appresa}) ha confermato
batch 256 e τ fissa: quattro configurazioni alla pari (da 74,8 a 75,5), batch 128 peggiore.

### 5.2 Risultati finali sul test

**Tabella 5**: test (9.668 query), testo → video. MLP: media ± deviazione standard su 3 seed.

| Modello | esatto R@1 | esatto R@5 | esatto R@10 | classe R@1 | classe R@5 | classe R@10 | rango mediano (classe) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| caso | 0,01 | 0,05 | 0,10 | 0,68 | 2,95 | 5,14 | 235 |
| proiezione casuale | 0,01 | 0,05 | 0,10 | 0,45 | 2,28 | 4,22 ± 1,53 | 406 |
| ridge | 1,07 | 3,85 | 6,33 | 16,67 | 37,59 | 50,16 | 10 |
| MLP, loss diag | **2,94** ± 0,06 | **10,24** ± 0,47 | **15,95** ± 0,26 | 32,77 ± 1,26 | 60,40 ± 1,11 | 70,56 ± 0,45 | 3,3 |
| **MLP, loss classe (finale)** | 2,57 ± 0,08 | 9,14 ± 0,15 | 14,27 ± 0,27 | **37,34** ± 2,10 | **64,86** ± 1,36 | **73,68** ± 0,40 | **2,3** |

I risultati confermano l'ipotesi iniziale, gradino per gradino:
- la **proiezione casuale** è al livello del caso (rango mediano esatto 4.773 contro 4.834 atteso):
  gli encoder congelati da soli non sono allineati, e serve un training;
- il **ridge** porta già la classe R@10 al 50%: le feature contengono molta informazione, e anche
  una mappa lineare ne recupera una parte;
- le **MLP** aggiungono oltre 20 punti di classe R@10 e più che raddoppiano l'esatto R@10 (da 6,3
  a circa 15), con il rango mediano di classe che scende da 10 a 2–3: la non linearità e la loss
  contrastiva fanno la differenza;
- tra le due MLP vale lo stesso compromesso visto sul validation: *diag* è migliore sull'esatto,
  *classe* sulla classe, soprattutto a K piccolo (classe R@1 37,3 contro 32,8): la loss
  multi-positivo non trova più video giusti, ma **li porta più in cima** alla lista.

I valori assoluti sull'esatto restano bassi (R@10 circa 15%). Non è soprattutto un limite del
modello: nel 73,6% delle query la stessa frase descrive anche altre clip del test, che per il
modello sono indistinguibili dalla clip esatta.

![Matrice di similarità](../figures/test_matrice_similarita.png)

**Figura 2**: probabilità che una frase scelga ciascun video (softmax dei coseni con τ = 0,07) su
30 clip del test, 6 classi × 5 clip con frasi diverse, scelte prima del test e solo in base ai
metadati. A sinistra la loss diag, a destra la loss classe (seed 0). Con *diag* la probabilità si
concentra sulla diagonale (la clip esatta); con *classe* si distribuisce sull'intero blocco della
classe.

### 5.3 Zero-shot

**Tabella 6**: test, classe R@10 (rango mediano tra parentesi) sui sottoinsiemi zero-shot. MLP:
media su 3 seed.

| Sottoinsieme | query | caso | ridge | MLP diag | MLP classe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| tutte | 9.668 | 5,1 (235) | 50,2 (10) | 70,6 (3) | **73,7** (2) |
| combinazione verbo + nome nuova | 420 | 0,7 (2.743) | 10,5 (475) | 14,1 (157) | **14,8** (192) |
| nome mai visto | 24 | 0 (1.072) | 0 (**67**) | 0 (702) | 4,2 (343) |
| verbo mai visto | 2 | 0 | 0 | 0 | 0 |

**Combinazioni nuove.** È la misura zero-shot principale. Tutti i modelli calano molto (da 73,7 a
14,8 per il modello finale), ma restano lontani dal caso (0,7): il modello compone in parte verbo e
nome visti separatamente. Il crollo mostra però che gran parte della prestazione viene dalle classi
già viste (vedi anche la sezione 5.4).

**Nomi e verbi mai visti.** Con 24 e 2 query i numeri sono troppo pochi per conclusioni solide, e
va detto esplicitamente: il test di EPIC-KITCHENS non permette di misurare bene questo caso. È
comunque interessante che sui nomi nuovi il **ridge** abbia un rango mediano molto migliore delle
MLP (67 contro 343–702): la mappa lineare conserva meglio la struttura generale dello spazio di
MPNet, mentre le MLP si specializzano sulle parole del train.

**Sinonimi mai visti.** Per misurare meglio la generalizzazione sulle parole si sono riscritte le
frasi del test con sinonimi assenti da train e validation (1.886 frasi per i nomi, 1.671 per i
verbi).

![Zero-shot con sinonimi](../figures/zero_shot_sinonimi.png)

**Figura 3**: classe R@10 con la frase originale e con il sinonimo mai visto, per nomi e verbi.

| Modello | nomi: originale → sinonimo | verbi: originale → sinonimo |
| :--- | :---: | :---: |
| ridge | 52,0 → 49,2 | 50,9 → 31,6 |
| MLP diag | 77,0 → 56,1 | 70,4 → 59,9 |
| **MLP classe** | 79,9 → **72,0** | 73,5 → **66,2** |

Il modello finale perde circa 8 punti ma resta nettamente il migliore: le teste sfruttano la
conoscenza dei sinonimi già presente in MPNet. La loss *classe* è molto più robusta di *diag* sui
nomi (−8 contro −21): allenare il modello a raggruppare frasi diverse della stessa azione lo rende
meno legato alle parole esatte. Il ridge regge sui nomi ma crolla sui verbi.

### 5.4 Analisi degli errori (obiettivo extra)

**Per frequenza della classe.** Si sono divise le query del test in base a quante clip della loro
classe ci sono nel train (modello finale e ridge, seed 0).

![Recall per frequenza](../figures/analisi_recall_per_frequenza.png)

**Figura 4**: classe R@10 in funzione di quante volte la classe della query compare nel train.

| Clip della classe nel train | query | ridge | MLP classe |
| :--- | :---: | :---: | :---: |
| 0 (combinazione nuova) | 420 | 10,5 | 15,7 |
| 1–10 | 1.165 | 14,1 | 33,6 |
| 11–100 | 3.033 | 31,8 | 62,9 |
| oltre 100 | 5.050 | 72,8 | 94,8 |

È il risultato più netto dell'analisi: il modello è quasi perfetto sulle classi frequenti e debole
su quelle rare. La distribuzione è molto sbilanciata (nel train 1.069 classi su 3.357 hanno una sola
clip) e la metà delle query del test appartiene a classi viste più di 100 volte: la media del 73,7%
nasconde quindi due comportamenti molto diversi.

**Tipi di errore.** Per ogni query si è confrontato il primo video trovato con la frase cercata
(seed 0).
Il modello finale prende la classe giusta al primo posto nel 38% delle query; negli altri casi
sbaglia più spesso il **verbo** (nome giusto, verbo sbagliato: 23%) che il nome (verbo giusto, nome
sbagliato: 14%), e solo nel 26% sbaglia tutti e due. Il ridge sbaglia tutti e due nel 50% dei casi.
Anche per verbo la differenza è chiara: verbi come *open* (91%), *turn-on* (89%) e *wash* (86%)
vanno molto bene, mentre *insert* (42%) e *remove* (40%) sono i più deboli tra i 12 più frequenti.

![Coppie confuse](../figures/analisi_coppie_confuse.png)

**Figura 5**: le 10 confusioni più frequenti del modello finale (classe cercata → classe del primo
video trovato), colorate per tipo di errore.

Le confusioni più frequenti sono quasi tutte **azioni opposte sullo stesso oggetto**:
*turn-off tap → turn-on tap* (143 query su 154), *take plate → put plate* (114 su 142),
*put spoon → take spoon* (98 su 118), *take spatula → put spatula*. Le altre riguardano oggetti
simili (*take fork → take spoon*, *take oil → take bottle*). La spiegazione più probabile è nella
rappresentazione del video: 8 frame e il token CLS di un modello pre-addestrato su Kinetics
descrivono bene **quali oggetti** ci sono nella scena, molto meno **in che direzione** si muove la
mano; prendere e posare un piatto mostrano gli stessi oggetti. Lo conferma la visualizzazione t-SNE [12]
dello spazio appreso (`figures/tsne_spazio_appreso_test.png`): video e frasi sono mescolati, senza
separazione tra modalità, e *wash* forma una regione propria, mentre *take* e *put* sono
sovrapposti.

### 5.5 Fine-tuning parziale dell'encoder di testo (obiettivo extra)

L'obiettivo extra chiede di passare dagli encoder congelati al fine-tuning, misurando i costi. Con
le risorse disponibili (un portatile senza GPU dedicata, video cancellati dopo l'estrazione) si è
fatto un **fine-tuning parziale del testo**: si allenano anche gli **ultimi 4 dei 12 strati di
MPNet** (learning rate 1e-5), insieme alle teste, con la stessa configurazione del modello finale.
L'uscita dei primi 8 strati, che resta fissa, è calcolata una volta sola e salvata, così a ogni
passo si eseguono solo gli strati allenati. Il confronto sul test è informativo: tutte le scelte
sono state fatte sul validation e il modello finale resta quello congelato.

**Tabella 7**: costi e risultati (3 seed).

| | parametri allenabili | secondi per epoca | ore per run | memoria di picco | classe R@10 val | classe R@10 test | esatto R@10 test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| encoder congelato (finale) | 1,84 M | 6 | 0,11 | non misurata | **75,51** ± 0,62 | **73,68** ± 0,40 | **14,27** ± 0,27 |
| fine-tuning, ultimi 4 strati | 30,19 M | 234 | 4,95 | 1,9 GB | 74,32 ± 0,74 | 71,54 ± 0,66 | 12,49 ± 0,10 |

![Costo contro recall](../figures/finetune_costo_vs_recall.png)

**Figura 6**: R@10 sul test contro le ore di training per run (scala logaritmica).

Il fine-tuning costa circa **40 volte** di più per epoca e 16 volte più parametri allenabili, e va
**leggermente peggio** su tutte le metriche, anche sulle combinazioni nuove (10,8 contro 14,8). I log
di training mostrano un divario maggiore tra train e validation: all'epoca migliore la loss di train
è simile a quella del modello congelato (da 1,15 a 1,60 contro da 1,29 a 1,58), ma la loss di
validation resta più alta (da 3,74 a 3,81 contro da 3,59 a 3,69). Con frasi brevi e molto ripetute,
28 milioni di parametri in più tendono ad adattarsi alle frasi del train invece di generalizzare. Per questo compito, e con questi dati, l'encoder di testo
pre-addestrato è già sufficiente; è più probabile che il margine di miglioramento stia dal lato del
video (sezione 5.4).

### 5.6 Esempio qualitativo: video fuori da EPIC-KITCHENS

Come prova qualitativa, il modello finale è stato applicato a 6 clip di cucina scaricate da Pexels,
mai viste e girate in condizioni diverse da EPIC-KITCHENS, con la stessa catena di elaborazione
(`figures/demo_clip_esterne.png`). In 4 casi su 6 la frase trova la sua clip al primo posto, anche
"cut watermelon", che contiene una parola mai vista in training. I due errori (*crack egg* →
*pour cream*, *pour cream* → *put minced meat*) riguardano azioni che avvengono tutte in una padella,
in linea con l'analisi della sezione 5.4.

### 5.7 Altri risultati

- **MPNet contro BERT sul test** (confronto fatto dopo la valutazione finale, quindi solo
  informativo, con la stessa configurazione): MPNet è migliore per tutti i modelli (MLP classe 73,7
  contro 70,3 di classe R@10; ridge 50,2 contro 45,6).
- Le figure complete della griglia, delle curve R@K, del t-SNE e delle analisi per verbo sono nella
  cartella `figures/`; le tabelle complete in `experiments/`.

## 6. Conclusioni e limiti

Il progetto ha costruito un sistema di retrieval testo → video su EPIC-KITCHENS-100 con encoder
congelati e un modulo di allineamento MLP allenato con InfoNCE. Il modello finale trova un video
della classe giusta tra i primi 10 nel 73,7% delle query del test, con rango mediano circa 2, contro
il 50,2% della baseline lineare e il livello del caso della proiezione non allenata. La loss
multi-positivo per classe, motivata dalla ripetizione delle frasi nel dataset, è la scelta che ha
contato di più dopo il passaggio da lineare a non lineare. Il fine-tuning parziale dell'encoder di
testo non ha migliorato i risultati a fronte di un costo circa 40 volte maggiore.

**Limiti.**
- **Encoder video congelato e poco temporale**: 8 frame per clip e un modello pre-addestrato su
  Kinetics (video non egocentrici) distinguono male azioni opposte sullo stesso oggetto, che sono la
  prima fonte di errore.
- **Classi rare**: le prestazioni dipendono fortemente da quante volte la classe compare nel train
  (dal 95% al 16%); la media nasconde questa differenza.
- **Zero-shot su parole nuove poco misurabile**: il test contiene solo 24 clip con nomi nuovi e 2
  con verbi nuovi. L'esperimento con i sinonimi compensa in parte, ma usa sinonimi scelti a mano.
- **Metrica**: si è usato R@K come chiede la traccia; la challenge ufficiale usa mAP e nDCG con una
  rilevanza semantica più graduata, quindi i numeri non sono confrontabili con la classifica.
- **Fine-tuning solo parziale**: solo testo, un solo numero di strati (4) e un solo learning rate;
  la memoria del modello congelato non è stata misurata.
- **Confronto MPNet–BERT fatto dopo il test**: è dichiarato come informativo e non ha cambiato il
  modello finale.

**Lavori futuri.** : fine-tuning dell'encoder video. Dal lato dei dati, un protocollo zero-shot con classi tenute fuori dal train in modo
controllato e tecniche contro lo sbilanciamento delle classi (per esempio campionamento bilanciato
dei batch).

## 7. Informazioni aggiuntive

### 7.1 Suddivisione del lavoro

Il progetto è stato svolto da una sola persona.
- **Lorenzo Didomenico**: tutte le fasi del progetto, cioè analisi del dataset e scelta dei dati,
  pipeline di download ed estrazione delle feature, baseline, training e scelta degli iperparametri,
  valutazione, analisi degli errori, obiettivi extra, documentazione, relazione e slide.

### 7.2 Uso dell'intelligenza artificiale

Durante il progetto è stato usato **Claude Code** (Anthropic) come supporto:
- nella scrittura di funzioni di utilità e di codice riusabile;
- nella scrittura delle funzioni per i grafici;
- nella scrittura della documentazione.

---

## Riferimenti

1. D. Damen et al., *Rescaling Egocentric Vision: Collection, Pipeline and Challenges for
   EPIC-KITCHENS-100*, International Journal of Computer Vision, 2022.
2. A. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*
   (CLIP), ICML 2021.
3. G. Bertasius, H. Wang, L. Torresani, *Is Space-Time Attention All You Need for Video
   Understanding?* (TimeSformer), ICML 2021.
4. K. Song et al., *MPNet: Masked and Permuted Pre-training for Language Understanding*,
   NeurIPS 2020.
5. N. Reimers, I. Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*,
   EMNLP 2019.
6. J. Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language
   Understanding*, NAACL 2019.
7. A. van den Oord, Y. Li, O. Vinyals, *Representation Learning with Contrastive Predictive
   Coding*, arXiv 2018.
8. P. Khosla et al., *Supervised Contrastive Learning*, NeurIPS 2020.
9. A. Miech et al., *End-to-End Learning of Visual Representations from Uncurated Instructional
   Videos* (MIL-NCE), CVPR 2020.
10. K. Q. Lin et al., *Egocentric Video-Language Pretraining* (EgoVLP), NeurIPS 2022.
11. W. Kay et al., *The Kinetics Human Action Video Dataset*, arXiv 2017.
12. L. van der Maaten, G. Hinton, *Visualizing Data using t-SNE*, JMLR 2008.
13. I. Loshchilov, F. Hutter, *Decoupled Weight Decay Regularization* (AdamW), ICLR 2019.
