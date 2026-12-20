# Registro decisioni — PenaltyVisual

Qui c'è solo quello che vale oggi, diviso per argomento. La data è quella della decisione.
Gli esperimenti conclusi sono riassunti in "Strade chiuse". Il diario completo, con tutti i
passaggi intermedi, resta nella cronologia git: `git show 790fcda:DECISIONS.md`.

## Stato al 2026-12-20

- **Dataset:** 716 clip annotate in `data/penalty_clips/`, numerate da 1 a 716 senza buchi; 701 hanno i ritagli per l'addestramento. Le 646–716 sono state aggiunte il 2026-12-20: nessun risultato qui sotto le comprende.
- **Risultato:** nessun modello batte la baseline più semplice, cioè prevedere la direzione dal solo piede del tiratore (sinistra/destra 56,4% su 530 clip).
- **Pista aperta:** nelle inquadrature diagonali il fine-tuning ha dato un indizio (AUC 0,635 su 243 clip). Il sottogruppo è stato scelto guardando i risultati, quindi va confermato su clip diagonali nuove, usate solo come verifica.
- **Prossimo passo:** verificare la pista aperta sulle 51 clip `diagonal` tra le 646–716, prima di usarle per addestrare; poi ripetere le prove su tutte le 716.

## Obiettivo e regole di valutazione

### Solo informazioni disponibili fino al contatto (2026-11-28, aggiornata il 2026-12-18)
- **Decisione:** il modello vede i 32 frame che finiscono nel momento del contatto piede–pallone, e nessuno dopo.
- **Alternative:** includere 8 frame dopo il calcio, come il paper di riferimento (arXiv:2507.12617).
- **Motivazione:** dopo il contatto si vede il pallone in volo, cioè la risposta (data leakage).

### Come si misura un risultato (2026-12-18)
- **Decisione:** cross-validation con i filmati separati (`run_train_kfold.py`, gruppi in `data/clip_groups.csv`) e confronto con il solo piede, non solo con la classe più frequente.
- **Motivazione:** con i filmati mescolati tra i fold il modello può riconoscere la partita o il tiratore invece del gesto. Separandoli, l'AUC del fine-tuning è scesa da 0,592 a 0,549.
- **Gruppi (2026-12-20):** `data/clip_groups.csv` mette insieme le clip della stessa partita e quelle delle raccolte con lo stesso tiratore, riconosciute a vista. Un gruppo non viene mai diviso tra addestramento e verifica. Sostituisce i blocchi da 20 numeri consecutivi: i risultati precedenti non si possono rifare identici fold per fold.
- **Addestramento sul Mac (2026-12-20):** lo script usa anche la GPU del Mac, con precisione standard: quella ridotta dava gradienti infiniti.
- **Limiti:** le raccolte con tiratori diversi restano un gruppo unico, per prudenza. Lo stesso tiratore può ancora comparire in gruppi diversi, se gioca in più partite.

### Metadata: solo il piede (2026-11-28)
- **Decisione:** l'unico metadata dato al modello è `foot`.
- **Alternative:** usare tutti i campi annotati.
- **Motivazione:** `in_out` si conosce solo dopo il tiro. `fake` e `run_speed` richiedono annotazione manuale. `camera_angle` e `player_visibility` descrivono la ripresa, non il tiratore. Restano nel CSV per l'analisi degli errori.

### Etichetta `side` (2026-11-28, precisata il 2026-12-17)
- **Decisione:** `side` (left / center / right) è la colonna della porta in cui va il pallone, come nella griglia dell'annotatore. Il punto di vista è quello di chi tira, che coincide con destra e sinistra sullo schermo (corretto il 2026-12-20: prima qui e nel README c'era scritto "del portiere", ma le etichette non sono cambiate).
- **Verifica:** 4 clip controllate alla cieca, 4 coerenti.

### Nomi delle inquadrature (2026-12-20)

- **Decisione:** `camera_angle` dice dove si trova la telecamera. `lateral`: tribuna, con la porta a destra nell'immagine. `diagonal`: la stessa ripresa in speculare, con la porta a sinistra. `side` (nuovo): quasi all'altezza della linea di porta. `frontal`: alle spalle del tiratore, con la porta di fronte.
- **Motivazione:** le clip 700–704 hanno una visuale che mancava. Nelle annotazioni esistenti `lateral` e `diagonal` seguono il lato della porta in 519 clip su 544 misurabili.
- **Alternative:** rinominare in `goal_left` e `goal_right`; scartata per tenere i nomi già usati.
- **Da sapere:** l'indizio sulle inquadrature diagonali potrebbe dipendere dal lato della porta, non dall'angolo.

## Dati

### Controllo delle etichette (2026-12-20)

- **Metodo:** tre agenti hanno guardato le 716 clip senza vedere le annotazioni. Accordo: piede 693 su 716, lato 556 su 702, esito 664 su 706 (esclusi i casi illeggibili). I disaccordi più forti sono stati riguardati uno per uno.
- **Decisione:** corrette 33 clip: piede in 18, lato in 11, esito in 6 (due clip hanno più di una correzione). Elenco e immagini in `diagnostics/label_check/`; versione precedente in `data/replaced_originals/annotations_before_label_check_20261220.csv`.
- **Limite:** il confine tra centro e lati resta soggettivo. Dei 122 tiri annotati al centro, gli agenti ne vedevano 74 a sinistra o a destra; ne sono stati corretti solo 5, quelli chiari.
- **Da sapere:** i risultati riportati in questo file usano le etichette precedenti.

### I video si possono correggere, gli originali si tengono (2026-12-18)
- **Decisione:** video e annotazioni si possono modificare per pulire il dataset. Prima di ogni modifica la versione precedente va messa da parte: clip scartate in `data/removed_duplicates/`, originali delle clip tagliate in `data/replaced_originals/`.
- **Alternative:** non toccare mai i video e gestire i difetti nel codice (scartata: ogni script dovrebbe occuparsene).
- **Motivazione:** `data/penalty_clips/`, `data/annotations.csv` e `data/kick_frames.csv` contengono lavoro manuale che non si può rigenerare.

### Pulizia fatta (2026-12-18)
- **Duplicati:** 25 clip tolte dal dataset, le prime 17 (numeri vecchi: 181, 192, 194, 203, 232–241, 243, 377, 441), più 8 il 2026-12-20 (vedi "Stesso rigore più volte"), elenco in `data/removed_duplicates/removed_duplicates.csv`. Lo stesso rigore in train e test gonfia i risultati.
- **Due rigori in una clip:** la 410 (in origine 427) tiene il primo, il secondo è la 411.
- **Stacchi di scena:** in 18 clip è stata tolta la parte prima dello stacco (numeri attuali: 115, 136, 146, 190, 194, 196, 258, 286, 309, 318, 323, 331, 332, 340, 566, 569, 571, 574). Gli altri stacchi sono fuori dai 32 frame usati. Il 2026-12-20 tolti anche i primi 2 fotogrammi della 567 e i primi 15 della 554, di un'altra scena.

### Tutte le clip a 25 fotogrammi al secondo (2026-12-19)
- **Decisione:** 75 clip a 30, 50 o 60 fotogrammi al secondo sono state portate a 25. Aggiornati `kick_frame` e ritagli. Originali e tabella precedente in `data/replaced_originals/before_25fps/`.
- **Motivazione:** il modello riceve sempre 32 fotogrammi. A 60 al secondo coprivano 0,5 secondi di rincorsa, a 25 ne coprono 1,3: la stessa azione sembrava più lenta.
- **Come:** si tengono fotogrammi originali, senza crearne di nuovi, e quello del contatto è sempre tra questi.
- **Alternative:** scegliere i fotogrammi in base al tempo dentro gli script (scartata: ogni script dovrebbe farlo).
- **Conseguenza:** i risultati in "Strade chiuse" sono stati misurati prima di questa correzione. L'effetto non è stato misurato.
- **Limiti:** in 11 di queste clip il video inizia meno di 32 fotogrammi prima del tiro (prima erano 6): i mancanti ripetono il primo. Nella 582 il tiratore entra nell'inquadratura solo a metà della rincorsa. Risoluzione e audio delle altre clip non sono uniformi, ma non influiscono sui 32 fotogrammi.

### Clip riordinate e rinumerate (2026-12-20)
- **Decisione:** le 645 clip originali sono 1–645, le 71 aggiunte dopo 646–716, video per video. La prossima è la 717. Tre clip sono state riportate accanto alla loro partita o serie (oggi 105, 190 e 411).
- **Come ritrovare un numero vecchio:** `data/renumbering_20261220.csv`: `old` è il numero originale, `intermediate` quello usato per poche ore il 2026-12-20, `new` quello attuale.
- **Restano con i numeri originali:** gli archivi `data/removed_duplicates/` e `data/replaced_originals/`, i risultati precedenti in `diagnostics/` e il diario nella cronologia git. Attenzione: per i 16 numeri che erano buchi (192, 194, 203, 232–241, 243, 377, 441) la clip in `removed_duplicates/` è un altro rigore rispetto a quella in tabella.
- **Alternative:** lasciare i buchi (scartata: ordine confuso); riempirli con clip nuove (provata e scartata: metteva clip di altri filmati in mezzo alle vecchie); mescolare i numeri (scartata: il modello non vede i nomi dei file).
- **Regola da qui in poi:** non si rinumera più. Se si toglie una clip, il buco resta.
- **Verifica:** le rinumerazioni sono state fatte su una copia e controllate in modo indipendente (contenuto dei file, annotazioni, momento del tiro, ritagli confrontati con i video) prima di sostituire `data/`.

### Stesso rigore più volte (2026-12-20)
- **Copie tolte:** 5 (uguale alla 367) e 490 (uguale alla 142), numeri originali: stessa ripresa ma ingrandita e con altri colori. Le annotazioni non coincidevano; corrette a vista: 142 in alto a destra, 367 gol.
- **Stesso rigore da due telecamere:** 6 riprese tolte, una per rigore (restano 533, 535, 591, 593, 595, 597). Di norma resta la ripresa principale e si toglie quella da dietro (numeri originali 552, 612, 615, 618, 621). Eccezione la 535: resta quella da dietro, con 43 fotogrammi prima del tiro, e si toglie quella di lato (numero originale 554), che iniziava dal nero e ne aveva solo 12. Nella 595 la finta è stata corretta in "no".

### Momento del calcio in `data/kick_frames.csv` (2026-12-18)
- **Decisione:** `kick_frame` è il primo frame in cui il pallone ha lasciato il dischetto, controllato a vista per ogni clip. Ha la precedenza sulla stima automatica.
- **Stima automatica:** `BallDepartureAnalyzer` segue il pallone fermo, compensa il movimento della telecamera e trova quando parte. La distanza minima pallone–tiratore resta solo come ripiego: era in anticipo di oltre 2 frame nel 52% delle 423 clip confrontate.
- **Alternative:** fidarsi solo della stima automatica (scartata: alcune clip sbagliate di molti frame).
- **Limiti:** precisione attesa circa 1 frame, senza una seconda verifica. 15 clip sono `uncertain` (errore possibile di 2–4 frame) e 15 `no_kicker`.

### Ritagli sul tiratore in `data/kicker_crops/` (2026-11-28, rifatti il 2026-12-18)
- **Decisione:** quadrato che segue il tiratore, ridimensionato a 224×224, dai frame originali. Dimensione e posizione usano solo le detection precedenti al calcio. Dove YOLO perde il tiratore, `KickerGapFiller` lo segue con `checkpoints/yolo11x-pose.pt`.
- **Anteprime:** `previews/` contiene un'immagine per clip con 8 dei 32 fotogrammi, creata sempre insieme al ritaglio. In `data/` stanno i dati e le loro anteprime, in `diagnostics/` solo analisi e resoconti.
- **Alternative:** ritaglio centrale standard di MViTv2 (scartata: tagliava fuori il tiratore); frame di `ContextConstraint` (scartata: lo sfondo è la mediana di tutto il video e può contenere informazioni successive al tiro).
- **Limiti:** in 268, 307, 341, 576 e 622 alcuni frame mostrano un'altra persona; nella 548 il tiratore esce dal bordo alla fine; 533 e 536 iniziano dal nero. 20 clip hanno meno di 16 frame veri.

### Estrazione automatica dei rigori dai video lunghi (2026-12-19)
- **Decisione:** `scripts/data/extract_penalties.py run` cerca i rigori nei video di `data/videos/` e salva le clip in `data/new_clips/clips/` (1280×720, 25 fps, H.264, senza audio). Non modifica mai `data/penalty_clips/`: le clip ci si spostano a mano dopo l'annotazione.
- **Come trova i rigori:** nelle riprese con erba e poche persone servono due segnali insieme: qualcuno scatta e il pallone lascia il punto in cui era fermo vicino al tiratore. Scarta come replay le inquadrature diverse da quella principale e, tra due tiri a meno di 14,5 secondi, quello più lento.
- **Numerazione:** dopo l'ultimo numero usato. `data/new_clips/clips.csv` dice da quale video viene ogni clip, finché la cartella esiste.
- **Alternative:** indicare a mano inizio e fine (più lento); usare solo lo scatto delle persone (scartata: creava clip di gente che cammina e sbagliava il momento del tiro).
- **Verifica:** su 5 video trova tutti i 44 rigori, senza clip sbagliate. Le regole sono state corrette guardando questi stessi video: su altri il risultato può essere peggiore.
- **Provenienza delle 646–716:** un video per gruppo: 646–658, 659–670, 671–680, 681–689, 690–699, 700–704 (una partita ciascuno) e 705–716 (raccolta dei Mondiali 2018). Dopo l'unione al dataset, il 2026-12-20, i video scaricati e `data/new_clips/` sono stati eliminati.
- **Da sapere sulle clip nuove:** nelle raccolte di partite diverse molti rigori vicini vengono scartati come replay. Le 646–670 vengono da una prima versione, con alcuni tempi corretti a mano. Le 681–689 hanno le bande nere ai lati. Dalla 714 sono stati tolti i primi 32 fotogrammi, di un'altra scena: il controllo automatico non li aveva segnalati. Il momento del tiro è stato controllato a vista su tutte; in 681, 682, 688 e 689 resta incerto. Una è stata tolta perché uguale alla 255 (raccolta dei Mondiali 2018).
- **Limiti:** salta i rigori durante la partita; nelle compilation non riconosce i replay.

### Controllo delle clip prima di annotarle (2026-12-20)
- **Decisione:** `scripts/data/check_clips.py` cerca doppioni, video illeggibili o in un altro formato, cambi di inquadratura nei fotogrammi usati dal modello, righe mancanti nelle tabelle e clip che iniziano tardi. Segnala soltanto, non modifica niente. Risultati in `diagnostics/clip_check/`.
- **Doppioni:** si confronta ciò che si muove, non l'aspetto, perché due rigori della stessa partita hanno lo stesso sfondo. Ritrova i 17 doppioni noti, senza falsi allarmi su 742 clip (soglia 0,5: doppioni da 0,53, altre coppie fino a 0,47). Non riconosce lo stesso rigore ripreso da un'altra telecamera, né la stessa ripresa ingrandita: i due casi del 2026-12-20 sono stati trovati confrontando i ritagli del tiratore. Lo stesso confronto, fatto su 708 clip (tutte quelle con un ritaglio), ne ha trovato un terzo, 255, tolto dalle clip nuove. Da aggiungere allo script.
- **Clip corte o di bassa qualità:** si tengono, sono solo un'informazione.
- **Alternative scartate:** accorciare le clip (il modello usa già solo i 32 fotogrammi prima del tiro); ridurre la risoluzione (il tiratore è già piccolo, si perderebbero dettagli).

### Annotatore (2026-12-02)
- **Decisione:** in `html/` si può segnare il contatto piede–pallone, salvato in secondi nella colonna `contact_time` (in Python: frame = round(t × fps)). È facoltativo.
- **Motivazione:** renderlo obbligatorio bloccava la revisione delle altre annotazioni. Il browser non conosce in modo affidabile il numero del frame.

### Copia dei dati su Backblaze B2 (2026-12-17, regole del 2026-12-18)
- **Decisione:** `scripts/data/sync_data.sh` ha due comandi: `push` rende il bucket identico al computer, `pull` rende il computer identico al bucket. Mostrano l'elenco delle modifiche e chiedono conferma. Le chiavi stanno in `.env`.
- **Alternative:** Google Drive (scartata: il token scade ogni 7 giorni); una copia che non elimina mai (scartata: i file superati tornavano sugli altri computer).
- **Attenzione:** prima di un `pull`, fare il `push` dei file nuovi, altrimenti vengono tolti da `data/` e spostati in `sync_backup/`. È successo il 2026-12-19. Prima di un `push`, controllare che sul computer non manchi niente: ciò che manca viene eliminato dal bucket.

## Codice e repository

### Tutti i percorsi nella configurazione (2026-11-28, estesa il 2026-12-19)
- **Decisione:** i percorsi di file e cartelle stanno solo in `configs/config.yaml` (sezione `paths`, più i pesi in `yolo`), mai nel codice. Le opzioni da riga di comando servono solo a cambiarli per un singolo lancio. Le cartelle da copiare su Backblaze stanno in `.env` (`SYNC_FOLDERS`).
- **Pubblico e personale:** su GitHub vanno `configs/config.example` e `.env.example`; i file reali sono ignorati da git. Una voce nuova si aggiunge in entrambi.
- **Percorsi relativi** alla radice del progetto: lo stesso file funziona su ogni computer. Se una voce manca o è sbagliata, lo script si ferma e dice quale.
- **Alternative:** un file per ogni percorso (scartata: troppi posti dove guardare); JSON (scartata: non ammette commenti).
- **Motivazione:** i percorsi erano ripetuti in una dozzina di script, e spostare una cartella voleva dire cercarli nel codice. Due configurazioni divergenti avevano già causato un training non funzionante.
- **Conseguenza:** i `config.yaml` e `.env` sugli altri computer vanno aggiornati partendo dagli esempi.

### Script divisi per scopo (2026-12-16)
- **Decisione:** `scripts/` contiene punti di ingresso corti, in sottocartelle per scopo; la logica riutilizzabile sta in `src/penalty_visual/`. Gli output delle analisi vanno in `diagnostics/`, ignorata da git perché contiene fotogrammi TV.

### Python 3.12 (2026-12-20)
- **Decisione:** un solo ambiente con Python 3.12, sul Mac e su Modal; minimo richiesto 3.11. Le librerie principali restano alle stesse versioni.
- **Motivazione:** Python 3.9 non è più aggiornato e il client di Modal richiede almeno 3.11.
- **Corretto:** `requirements.txt` chiedeva una versione di OpenCV inesistente.

### Training su GPU a noleggio con Modal (2026-12-20)
- **Decisione:** `scripts/train/run_modal.py` lancia lo script di training, invariato, su una A10 per ogni fold, tutte insieme. Impostazioni nella sezione `modal` della configurazione.
- **Alternative:** Mac (troppo lento e sempre sotto sforzo), Kaggle (gratis, con sessioni limitate), RunPod (macchina da spegnere a mano), AWS e Google Cloud (più configurazione), ricalcolare una volta sola la parte congelata (meno variazioni casuali delle immagini).
- **Motivazione:** si paga solo il tempo usato, con un credito mensile gratuito e un tetto di spesa.
- **Limiti:** ogni fold si ferma dopo `max_hours`. Se Modal interrompe una macchina, quel fold riparte da capo. I dati vanno solo in un volume privato.

### Colori e device di MViTv2 (2026-11-28)
- **Decisione:** i frame di OpenCV (BGR) si convertono in RGB. Per gli embedding si usa CUDA, oppure la CPU in locale.
- **Motivazione:** MViTv2 è pre-addestrato su RGB. MPS non implementa `max_pool3d` e con il ripiego su CPU non era più veloce.

### Nome del progetto (2026-12-11)
- **Decisione:** PenaltyVisual, pacchetto Python `penalty_visual`.
- **Eccezione:** in `scripts/data/download_dataset.py` resta il workspace Roboflow `penaltyvision`, finché non si verifica l'ID sul sito.

### Nessuna ripresa TV nel repository pubblico (2026-12-14)
- **Decisione:** niente fotogrammi delle clip, né come immagini né negli output dei notebook, che si svuotano prima del commit. L'immagine del README è disegnata solo dai rilevamenti.
- **Motivazione:** le clip sono riprese televisive e non si possono ripubblicare.
- **Conseguenza:** la cronologia git è stata riscritta. Le copie clonate prima del 2026-12-14 vanno riallineate con `git fetch`, `git reset --hard origin/main` e `pip install -e .`, e da lì non si deve fare push.

### README (2026-12-11)
- **Decisione:** "Results" riporta solo numeri misurati in questo repository; quelli del paper stanno in una sezione separata, con citazione.

### Dove si tiene traccia del lavoro (2026-11-28)
- **Decisione:** Todoist contiene solo la roadmap; decisioni e stato stanno in questo file.

## Strade chiuse

Le percentuali vanno confrontate solo dentro la stessa riga: cambiano le clip e il modo di dividerle.

| Strada | Clip | Compito | Modello | Solo piede | Classe più frequente |
|---|---|---|---|---|---|
| Embedding MViTv2 congelati, ritagli fino al contatto | 638 | 3 classi | 37,8% | 46,9% | 42,5% |
| Embedding MViTv2 congelati, ritagli fino al contatto | 638 (solo tiri a sinistra o destra) | sinistra/destra | 47,4% | 56,4% | 51,1% |
| Fine-tuning di MViTv2-S, filmati mescolati | 638 | 3 classi | 42,8% | 46,9% | 42,5% |
| Fine-tuning di MViTv2-S, filmati separati | 530 | sinistra/destra | 52,8% | 56,4% | 51,1% |
| Posa MediaPipe (la migliore: 3D), filmati separati | 391 | sinistra/destra | 55,6% | 57,5% | non riportata |
| Posa MediaPipe (la migliore), filmati separati | 475 | 3 classi | 44,4% | 47,4% | non riportata |

### Embedding MViTv2 congelati (chiusa il 2026-12-18)
- **Esito:** nessun segnale, né con i ritagli vecchi né con quelli che arrivano al contatto. Il test funziona: dagli stessi embedding si riconosce l'inquadratura (accuratezza bilanciata 85%), ma descrivono poco i dettagli del corpo.

### Posa del tiratore con MediaPipe (chiusa il 2026-12-18)
- **Esito:** non batte il solo piede e non gli aggiunge niente (insieme 56,4% contro 57,5%). Tra i soli destri resta un indizio debole (AUC 0,573), probabilmente ottimista perché è la migliore di più versioni provate.
- **Già provato:** posa 2D, profondità grezza, coordinate 3D, YOLO-Pose (sceglieva spesso la persona sbagliata).
- **Non provato:** modelli di posa specifici per lo sport; feature che descrivono la dinamica del gesto, invece della mediana.

### Fine-tuning di MViTv2-S sui ritagli (chiusa il 2026-12-18)
- **Esito:** con i filmati separati AUC 0,549 (IC 95% 0,498–0,599), non distinguibile con sicurezza dal caso. Aggiunto al piede non lo migliora (55,2% contro 56,4%).
- **Per inquadratura (analisi esplorativa):** diagonale AUC 0,635 (0,560–0,708; 243 clip), laterale 0,479 (0,412–0,545; 257 clip).
- **Alternative:** provare altri iperparametri sulle stesse clip (scartata: con così pochi dati si rischia di scegliere una configurazione che va bene per caso).

### Cosa non è dimostrato
Questi risultati valgono per questi modelli e queste clip. Non dimostrano che dal gesto non si possa prevedere la direzione.
I numeri del 16 e 17 dicembre, presenti nel diario completo, non vanno usati come confronto: includevano duplicati e finestre spesso chiuse prima del tiro.
