# Registro decisioni — PenaltyVisual

Qui c'è solo quello che vale oggi, diviso per argomento. La data è quella della decisione.
Gli esperimenti conclusi sono riassunti in "Strade chiuse". Il diario completo, con tutti i
passaggi intermedi, resta nella cronologia git: `git show 790fcda:DECISIONS.md`.

## Stato al 2026-12-27

- **Dataset:** 821 clip annotate in `data/penalty_clips/`, numerate da 1 a 821 senza buchi; 688 sono tiri a sinistra o a destra, 676 quelle usate nelle prove.
- **Risultato:** il modello video con tutti i blocchi addestrati batte il solo piede (56,2%): 68,6% fino al contatto, 65,4% un fotogramma prima. È cross-validation con le partite separate: manca la conferma su clip mai usate. Vedi "Prossime prove sul modello video".
- **Perché prima non funzionava:** si addestravano solo gli ultimi 2 blocchi su 16. I risultati negativi del fine-tuning riportati più sotto valgono solo per quella configurazione.
- **Per inquadratura:** forte nelle diagonali (75,1% al contatto), presente nelle laterali (67,8%, non dimostrato un fotogramma prima), sotto il caso nelle frontali (35,2%, 54 clip): per ora non sono coperte.
- **Altre strade:** posa del tiratore, portiere e misure in metri sul campo non battono il piede.
- **Prossimo passo:** raccogliere partite nuove (stima: almeno 200–250 rigori) per la conferma.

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
- **Decisione:** `side` (left / center / right) è la colonna della porta in cui va il pallone. Il punto di vista è quello di chi tira, che coincide con destra e sinistra sullo schermo (corretto il 2026-12-20: prima qui e nel README c'era scritto "del portiere", ma le etichette non sono cambiate).
- **Verifica:** 4 clip controllate alla cieca, 4 coerenti.
- **Tolta l'altezza (2026-12-26):** si annota solo left / center / right, senza la griglia 3×3. Nessun modello usava l'altezza, e prima di prevederla bisogna saper prevedere il lato. Tolta da `annotations.csv`, dalla pagina, dagli script e dal README. La pagina apre anche i vecchi CSV con la colonna `height`. Le altezze già annotate restano in `data/annotations_with_height_20261226.csv`.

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
- **Aggiornamento 2026-12-23:** archivi `data/removed_duplicates/` e `data/replaced_originals/` eliminati perché non servono più: il dataset attuale è quello corretto. I riferimenti a queste cartelle nel resto del file sono storici. Per le modifiche future la regola resta: prima si mette da parte la versione precedente.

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

- **Clip `no_kicker` riviste (2026-12-21):** abbassare la soglia di YOLO da 0,25 a 0,15 non recupera nessuna clip: in 546, 550, 553, 554 e 570 il tiratore non viene rilevato nemmeno a 0,05. Con la pipeline attuale 7 clip danno un ritaglio, ma in 4 (059, 063, 460, 563) inquadra la persona sbagliata (steward, avversario): ritagli tolti. Recuperata solo la 060. Per 059, 062, 063, 460 e 563 il momento del calcio è stato verificato a vista e resta in tabella, con stato `no_kicker`, per un recupero futuro (tiratore indicato a mano). La 545 è un rigore in cui il tiratore scivola e cade mentre calcia: tiro valido, ma il rilevatore lo segue in pochi fotogrammi e resta `no_kicker`. Restano 14 `no_kicker`. Controllo sui ritagli del dataset: nelle 58 clip in cui il pallone rilevato cade fuori dal ritaglio e in 64 delle 392 senza pallone rilevato, scelte a caso, il ritaglio mostra sempre il tiratore.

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
- **Limiti:** salta i rigori durante la partita; nelle compilation riconosce i replay solo da maglia e tempo.
- **Aggiornamento del 2026-12-23:** lo script perdeva 15 rigori su 5 video nuovi: 13 ripresi da dietro il tiratore (scambiati per primi piani: persone alte il 25–32% dell'immagine, limite 20%), uno in un'inquadratura sotto i 3 secondi, uno scambiato per il replay di una finta partenza. Ora il limite è 35% e bastano 2,5 secondi. I replay si riconoscono anche dalla maglia: stessa maglia entro 18 secondi = stesso rigore, maglia diversa = altro rigore (almeno 8 secondi). Tra i candidati vicini vince quello con il pallone visto partire, poi la telecamera principale, poi lo scatto più veloce. Tolto il limite di tempo di YOLO, che con il computer lento scartava i rilevamenti. Verifica sugli stessi 5 video: tutti i rigori trovati, una clip sbagliata (un tiratore che aspetta).
- **Prove di stress (2026-12-23, due soli rigori alterati apposta):** non trova nulla con neve o buio; se non vede il cambio di scena (dissolvenza, tremolio) unisce due rigori e ne trova uno.
- **Criterio scelto dall'utente (2026-12-23):** meglio perdere un rigore che tenere una clip sbagliata. Nessun controllo a mano delle clip: nel dubbio lo script scarta da solo, anche se impiega più tempo.
- **Secondo controllo automatico (2026-12-23):** `extract_penalties.py run` ora fa cerca → verifica → ritaglia. La verifica (`PenaltyVerifier`, sezione `verify` della configurazione) tiene una clip solo se: il pallone è fermo e poi parte, il tiratore è visibile, ci sono almeno 32 fotogrammi prima del tiro e 15 dopo, non c'è un cambio di scena, si vedono porta e portiere, non è lo stesso filmato di una clip già in uso. Nel dubbio scarta e scrive il motivo in `candidates.csv`.
- **Misura della verifica:** 0 scene sbagliate accettate su 90 (60 scene di gioco o esultanza, 30 clip tagliate prima del tiro); 95 rigori veri tenuti su 110 (86%). La regola sul cambio di scena è stata corretta dopo aver visto questi dati (prima 92 su 110), e YOLO può aver visto alcune di queste clip in addestramento: su video nuovi può andare peggio. I replay da un'altra telecamera passano la verifica: li ferma solo la prima ricerca, con maglia e inquadratura.
- **Prova completa:** sui 5 video nuovi `run` arriva da solo alle stesse 29 clip scelte a mano, in 23 minuti sul Mac. Sono gli stessi video usati per correggere la ricerca.
- **Alternativa scartata:** un foglio con le scene dubbie da controllare a mano (richiede lavoro umano).
- **Provenienza delle 717–762 (unite il 2026-12-21):** 717–735 da una raccolta della Premier League (un gruppo per rigore, g706–g723; 718 e 733, stesso tiratore, nello stesso gruppo), 736–743 da Chelsea–Eintracht 2019 (g724), 744–753 da Colombia–Inghilterra 2018 (g725), 754–762 da Inghilterra–Giappone U17 2017 (g726). Numeri vecchi, video e secondi in `data/renumbering_new_clips_20261221.csv`; tabelle precedenti in `data/replaced_originals/before_new_clips_20261221/`. Etichette proposte in automatico e corrette a mano: `side` e `height` proposti erano sbagliati in 14 e 10 clip su 46. Il momento del tiro è controllato a vista su tutte; la stima automatica sbagliava in 7.
- **Clip unite il 2026-12-26 (711–713, 763–789):** 711–713 e 763–767 da Siviglia–Benfica 2014 (g727), 768 e 775–787 da Chelsea–Villarreal 2021 (g728), 769–774 e 788 da Giappone–USA 2011 (g729), 789 da Valencia–Bayern 2001 (g730). Le prime tre riempiono i numeri rimasti vuoti. Etichette dell'utente, momento del tiro controllato a vista su tutte. Numeri vecchi, video e secondi in `data/renumbering_new_clips_20261226.csv`; clip e tabelle precedenti in `data/backup_20261226/`.
- **Solo piede sulle clip unite il 2026-12-26:** 15 giuste su 27 a sinistra o a destra (55,6%), come sulle altre (355 su 635, 55,9%). La calibrazione del campo è stata fatta su Modal: sul Mac una clip non era finita dopo 5 minuti.
- **Confronto rifatto su tutto il dataset (2026-12-26):** 676 tiri a sinistra o a destra, 72 gruppi, fold nuovi. Solo piede 56,2%; piede e metri del tiratore 58,0%; con i metri del portiere 58,3% (AUC 0,594). Portiere dall'immagine 55,6%, posa 53,1%. Differenza dal piede: +1,8 punti (intervallo 95% da +0,2 a +3,6) e +2,1 (da -0,2 a +4,2): indizio, non una prova, perché i modelli confrontati sono sei. Il guadagno è tutto nelle diagonali (57,2% contro 52,9% su 325); nelle laterali è zero (61,0% per entrambi su 292). Sulle 53 clip aggiunte oggi: 33 giuste contro 31. Risultati in `diagnostics/wholebody_probe/pitch_20261226/` e `pose_keeper_20261226_b/`.
- **Seconda unione del 2026-12-26 (790–821):** 790–799 e 820 dalla finale di Champions 2008 (g389, come la 537), 800–802 e 821 dalla finale di FA Cup 2005 (g731), 803–818 da Liverpool–Chelsea (g732), 819 da Valencia–Bayern 2001 (g730, come la 789). Direzione e correzioni dell'utente, gli altri campi proposti in automatico; momento del tiro controllato a vista. Numeri vecchi in `data/renumbering_new_clips_20261226_b.csv`, copie in `data/backup_20261226_b/`. Il solo piede ne indovina 16 su 26.
- **Rigori recuperati (2026-12-26):** su 7 video nuovi lo script scartava 3 rigori veri. Cause: maglia riconosciuta male (erba e pelle contavano quanto la stoffa), un rigore tolto come replay di un altro poi scartato, limite di 32 fotogrammi prima del tiro troppo alto. Ora il colore si legge dalla metà più colorata dei pixel, un candidato tolto per colpa di uno scartato viene ricontrollato e bastano 28 fotogrammi. I tre sono le clip 819–821 (prima 848–850).
- **Verifica delle correzioni:** sui 5 video di prima escono le stesse 29 clip; sui 7 nuovi le 30 di prima più i 3 recuperati e il doppione della 192, ora fermato dal filtro più largo. Le regole sono state corrette su questi stessi video.
- **Uso delle 717–762:** test separato per verificare l'indizio sulle diagonali (`--test_groups g706 … g726`), non per l'addestramento, finché non si decide diversamente.

### Controllo delle clip prima di annotarle (2026-12-20)
- **Decisione:** `scripts/data/check_clips.py` cerca doppioni, video illeggibili o in un altro formato, cambi di inquadratura nei fotogrammi usati dal modello, righe mancanti nelle tabelle e clip che iniziano tardi. Segnala soltanto, non modifica niente. Risultati in `diagnostics/clip_check/`.
- **Doppioni:** si confronta ciò che si muove, non l'aspetto, perché due rigori della stessa partita hanno lo stesso sfondo. Ritrova i 17 doppioni noti, senza falsi allarmi su 742 clip (soglia 0,5: doppioni da 0,53, altre coppie fino a 0,47). Non riconosce lo stesso rigore ripreso da un'altra telecamera, né la stessa ripresa ingrandita: i due casi del 2026-12-20 sono stati trovati confrontando i ritagli del tiratore. Lo stesso confronto, fatto su 708 clip (tutte quelle con un ritaglio), ne ha trovato un terzo, 255, tolto dalle clip nuove. Da aggiungere allo script.
- **Doppioni, nuovo metodo (2026-12-24):** il confronto precedente non riconosceva la stessa ripresa con ritaglio, colori, logo o qualità diversi (sfuggite 815 = 197 e 831 = 830). Ora l'inquadratura della seconda clip viene prima allineata a quella della prima, poi si fa la media di due misure: ciò che si muove e lo sfondo, che resta allineato solo se la telecamera si muove allo stesso modo. Soglia 0,76: doppioni noti da 0,79, rigori diversi fino a 0,73. La soglia è scelta sugli stessi casi. Una prima versione aveva mancato 713 = 751 (barra nera e lampo colorato sull'immagine) e 820 = 537: ora le trova. Le riprese da un'altra telecamera restano fuori.
- **Doppioni tolti dal dataset (2026-12-24):** 711 (= 744) e 712 (= 749), stessa Colombia–Inghilterra 2018 presa da due video; restano 744 e 749, senza scritte e con più rincorsa. Erano in gruppi diversi, quindi lo stesso rigore poteva finire in train e test; nella prova sulle 717–762 la 749 era già nell'addestramento come 712. Clip, file derivati e tabelle precedenti in `data/removed_duplicates/20261224/`. I numeri 711 e 712 restano vuoti fino alla prossima unione. La 713, stessa partita, passa dal gruppo g705 al g725; le altre clip di g705 sono di altre partite e restano dov'erano.
- **Sostituite con la versione più pulita (2026-12-24):** la 713 (con scritte) è tolta, resta la 751. Il video della 537 (colori troppo chiari) è sostituito da quello della clip nuova 820: stesse etichette e stesso gruppo, `kick_frame` da 55 a 63 controllato a vista, ritagli, pose e portiere rifatti. Versione precedente in `data/removed_duplicates/20261224_b/`. Anche il 713 resta vuoto fino alla prossima unione.
- **Filtro iniziale più largo (2026-12-26):** prima dell'allineamento si scartano le coppie troppo diverse a colpo d'occhio. La soglia passa da 0,92 a 0,80: con quella vecchia sfuggiva un rigore del video 2 già presente come 192 (somiglianza finale 0,89). Ripetuto il confronto su tutte le coppie tra 0,80 e 0,885 (36.248): nessun altro doppione, la più alta arriva a 0,67.
- **Clip corte o di bassa qualità:** si tengono, sono solo un'informazione.
- **Alternative scartate:** accorciare le clip (il modello usa già solo i 32 fotogrammi prima del tiro); ridurre la risoluzione (il tiratore è già piccolo, si perderebbero dettagli).

### Annotatore (2026-12-02)
- **Decisione:** in `html/` si può segnare il contatto piede–pallone, salvato in secondi nella colonna `contact_time` (in Python: frame = round(t × fps)). È facoltativo.
- **Motivazione:** renderlo obbligatorio bloccava la revisione delle altre annotazioni. Il browser non conosce in modo affidabile il numero del frame.

### Copia dei dati su Backblaze B2 (2026-12-17, regole del 2026-12-18)
- **Decisione:** `scripts/data/sync_data.sh` ha due comandi: `push` rende il bucket identico al computer, `pull` rende il computer identico al bucket. Mostrano l'elenco delle modifiche e chiedono conferma. Le chiavi stanno in `.env`.
- **Alternative:** Google Drive (scartata: il token scade ogni 7 giorni); una copia che non elimina mai (scartata: i file superati tornavano sugli altri computer).
- **Attenzione:** prima di un `pull`, fare il `push` dei file nuovi, altrimenti vengono tolti da `data/` e spostati in `sync_backup/`. È successo il 2026-12-19. Prima di un `push`, controllare che sul computer non manchi niente: ciò che manca viene eliminato dal bucket.
- **Spazio (2026-12-26):** Backblaze conserva le vecchie versioni dei file cancellati o sostituiti, senza una scadenza: 3,2 GB su 8,7. Eliminate per sempre quelle di `data/videos` e `data/kicker_crops` (ora 6,0 GB); restano quelle di clip e annotazioni. I video scaricati non si copiano più (`SYNC_EXCLUDE` in `.env`): servono solo all'estrazione e occupano molto. Alternativa scartata: pagare più spazio.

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

### GIF ridisegnate, senza fotogrammi TV (2026-12-23)
- **Decisione:** nel README tre GIF di `scripts/diagnostics/render_schematic.py`: tiratore, portiere e campo ridisegnati da pose e calibrazione, stop al contatto con la previsione, poi il lato annotato. Due giuste e una sbagliata (clip 585, 173, 590), scelte perché si leggono bene, con la percentuale complessiva scritta accanto (56,8% dopo la correzione del 2026-12-27, GIF ridisegnate). Dopo il contatto i giocatori continuano il movimento misurato: sono pose estratte solo per il disegno, in `output/schematic/after_contact/`, e il modello non le vede. Il volo del pallone non è misurato, e la didascalia lo dice.
- **Alternative scartate:** partite in chiaro (gratis da vedere, non da ripubblicare); video liberi su Wikimedia Commons (riprese dagli spalti, tiratore piccolo; il migliore è la finale di Coppa di Russia 2026, CC BY 4.0); Mixkit (solo dettagli di gambe e pallone).
- **Da sapere:** ogni GIF va confrontata a occhio con la clip vera. In 20 clip su 734 (2,7%, stima automatica) il riquadro del portiere salta all'ultimo fotogramma prima del contatto, segno di una persona sbagliata: verificato a vista nella 559 e nella 470.

### README (2026-12-11)
- **Decisione:** "Results" riporta solo numeri misurati in questo repository; quelli del paper stanno in una sezione separata, con citazione.

### Dove si tiene traccia del lavoro (2026-11-28)
- **Decisione:** Todoist contiene solo la roadmap; decisioni e stato stanno in questo file.

## Risultati

### Cross-validation sul dataset pulito (2026-12-20)
Fine-tuning di MViTv2-S, sinistra/destra, 5 fold con le partite separate, modello dell'ultima epoca. Intervalli al 95%, ricampionando le partite intere.

| Prova | Clip | Modello | Solo piede | Classe più frequente | AUC del modello |
|---|---|---|---|---|---|
| Tutto il dataset | 586 | 57,0% (52,6–61,4) | 56,0% (52,2–59,4) | 51,7% | 0,602 (0,556–0,658) |
| Addestrato sulle 1–645, provato sulle 646–716 | 56 | 60,7% (50,0–74,5) | 51,8% (40,0–63,3) | 55,4% | 0,663 (0,523–0,825) |

- **Conclusione:** il modello non batte il solo piede: la differenza è di 1 punto, con intervallo da -3,8 a +6,5.
- **Segnale debole:** l'AUC sopra 0,5 dice che qualcosa nelle immagini c'è. Viene dalle diagonali (AUC 0,672, 0,601–0,750, 285 clip), non dalle laterali (0,523, 0,457–0,609, 270 clip). Sulle 40 diagonali nuove è 0,711 (0,497–0,962): un indizio, non una conferma.
- **Senza gli ultimi 3 fotogrammi (0,12 secondi):** accuratezza 52,4%, AUC 0,575 (0,530–0,633); diagonali 0,604 (0,543–0,677). Il segnale cala ma non sparisce. Questa prova non distingue se la parte persa sia il movimento finale della gamba o un pallone già in moto in qualche clip.
- **Overfitting:** la loss di test sale da 0,697 a 0,733 mentre quella di addestramento scende. Le probabilità sono gonfiate: sopra l'80% il modello ha ragione nel 64% dei casi.
- **Rincorsa e finte:** `run_speed` e `fake` annotate a mano non aggiungono niente al piede (55,1% contro 56,0%).
- **Non provato:** coprire lo sfondo attorno al tiratore; misurare lunghezza e angolo della rincorsa, che la finestra di 1,3 secondi può tagliare.

### Analisi degli errori (2026-12-21)
`scripts/diagnostics/error_analysis.py` sulle predizioni della cross-validation del 2026-12-20 (586 clip) e della prova sulle clip nuove. Risultati in `diagnostics/error_analysis/`. Intervalli al 95%, ricampionando le partite intere; il piede è calcolato sugli stessi fold, con gli stessi numeri del training.

| Inquadratura | Clip | Modello | Solo piede | Differenza | AUC |
|---|---|---|---|---|---|
| Diagonale | 285 | 63,2% (55,1–70,2) | 52,3% | +10,9 (+3,2 / +18,2) | 0,672 (0,593–0,747) |
| Laterale | 270 | 51,9% (46,0–58,3) | 60,4% | −8,5 (−13,8 / −0,5) | 0,523 (0,461–0,610) |

- **Conclusione:** l'unico fattore che conta è l'inquadratura. Nelle diagonali il modello batte il piede, nelle laterali tira a caso e fa peggio del piede; sul totale le due cose si compensano. Piede, visibilità, finta, velocità, altezza ed esito non mostrano differenze: gli intervalli si sovrappongono.
- **Quando è sicuro (oltre l'80%, 129 clip):** ha ragione nel 74% delle diagonali e nel 53% delle laterali.
- **Ipotesi scartate:** il piede d'appoggio visibile solo nelle diagonali (allora nelle laterali avrebbero dovuto funzionare i mancini: AUC 0,458 su 50 clip); i tiratori lenti o con la finta (quando è sicuro sbaglia meno su di loro: 67% e 72% di giuste).
- **I 12 errori più sicuri:** 10 sono laterali, quasi tutti destri che tirano a destra previsti a sinistra. In 3 (190, 300, 302) il tiratore è piccolo e sfocato. 3 vengono dal gruppo g412, che da solo ha 108 clip, il 18% del dataset.
- **Prova sulle clip nuove 717–762** (addestrato sulle 1–716, 38 tiri a sinistra o a destra, 18 gruppi): modello 57,9%, piede 57,9%, classe più frequente 65,8%, AUC 0,585 (0,237–0,799). Diagonali 63,0% contro 59,3% del piede su 27 clip e 9 partite. Va nella stessa direzione ma non dimostra niente: con così poche partite l'intervallo copre tutto.
- **Laterali specchiate (2026-12-21):** `run_train_kfold.py --mirror lateral` ribalta i ritagli delle laterali e scambia sinistra e destra, così tutte le clip sono viste dallo stesso lato; stessi fold e impostazioni del 2026-12-20, clip 717–762 escluse (`--exclude_groups`). Laterali 51,5% (AUC 0,463, 0,402–0,521) contro 51,9% prima; diagonali 59,3% (AUC 0,602, 0,545–0,661) contro 63,2%; totale 56,0%, uguale al piede. Lo specchio non porta il segnale dalle diagonali alle laterali e lo indebolisce dove c'era. Il calo nelle diagonali può essere in parte la variabilità tra due training: è un solo run. Ipotesi "è solo il verso dell'immagine" scartata.
- **Non spiegato:** perché il modello funzioni solo in un'inquadratura. Il centro non è misurato: il modello distingue solo sinistra e destra.

### Posa whole-body del tiratore (2026-12-21)
Posa RTMW (133 punti, talloni e punte) negli ultimi fino a 75 fotogrammi prima del calcio (`scripts/pose/extract_wholebody.py`, calcolata su GPU), grandezze nel sistema del tiratore e regressione logistica (`scripts/diagnostics/probe_wholebody.py`), sulle stesse 586 clip e gli stessi fold della cross-validation video. Intervalli al 95% ricampionando le partite.

| Modello | Accuratezza | Meno il piede | AUC |
|---|---|---|---|
| Solo piede | 56,0% | — | 0,534 |
| Solo posa | 57,0% (52,2–61,9) | +1,0 (−3,8 / +5,8) | 0,578 (0,526–0,640) |
| Piede + posa | 56,5% (52,0–61,5) | +0,5 (−4,0 / +5,6) | 0,580 (0,532–0,640) |
| Media video + posa (esplorativa) | 59,0% (55,7–63,2) | +3,1 (−1,1 / +8,8) | 0,616 (0,564–0,681) |

- **Correzione (2026-12-22):** in questa prima versione busto e gamba d'appoggio, vettori quasi verticali, erano proiettati su assi che nelle inquadrature oblique puntano verso il basso dello schermo: un corpo dritto risultava inclinato. Misurati con la sola componente orizzontale (`probe_wholebody.py` attuale), la posa del tiratore scende al 53,8% (49,6–58,4), AUC 0,543 (0,489–0,589), 2,2 punti sotto il piede; l'inclinazione del busto passa da AUC 0,426 a 0,505. La tabella sopra e i punti sotto valgono solo per la prima versione: il segnale veniva in buona parte dal difetto. La media video + posa non è più valida.
- **Conclusione:** la soglia del 65% non è raggiunta e la posa del tiratore non batte il piede.
- **Prova di fattibilità:** a un'altezza mediana di 102 pixel anche, ginocchia, caviglie e spalle sono affidabili; la direzione del piede (tallone → punta, 3–6 pixel) no. Il 91% dei ritagli era già ingrandito: uno zoom non porta informazione nuova.
- **Diverso dal video:** con le grandezze nel sistema del tiratore la posa funziona in modo simile nelle due inquadrature (AUC 0,592 diagonali, 0,562 laterali), mentre il video funziona solo nelle diagonali.
- **Grandezze più informative (da sole, esplorativo, 30 provate):** posizione del piede d'appoggio lungo la rincorsa (AUC 0,576) e inclinazione del busto avanti/indietro (0,426): contano più le grandezze lungo la rincorsa che quelle laterali.
- **Video e posa insieme:** le probabilità sono poco correlate (0,15). La media arriva al 59,0%; nelle diagonali 61,4% contro 52,3% del piede (+9,1, da +3,7 a +16,0). È stata scelta dopo aver visto i risultati: va confermata su clip nuove.

### Portiere prima del contatto (2026-12-22)
`scripts/pose/extract_keeper.py`, calcolato su Modal (`scripts/pose/run_keeper_modal.py`). Negli ultimi 25 fotogrammi prima del calcio: la porta con Grounding DINO (prompt "soccer goal"), il portiere come la persona tra i pali (`yolo11x-pose` sulla zona della porta ingrandita, escluso il tiratore), poi la sua posa con RTMW. Porta trovata nel 100% dei fotogrammi, portiere nel 94,9%, assente in 3 clip. Prova a vista su 20 clip: 17 portieri trovati, mai una persona sbagliata. Rilevatore del portiere allenato apposta (scartato): non serviva, la regola sulla porta basta.

Grandezze nel sistema del tiratore, divise per la larghezza della porta o l'altezza del portiere: posizione rispetto al centro della porta, spostamento e velocità laterali nell'ultimo secondo, abbassamento, busto e peso spostati di lato, larghezza di gambe e braccia. Stesse 586 clip e stessi fold della cross-validation video, intervalli al 95% ricampionando le partite.

| Modello | Accuratezza | Meno il piede | AUC |
|---|---|---|---|
| Solo piede | 56,0% | — | 0,534 |
| Portiere + piede | 54,3% (50,6–58,3) | −1,7 (−5,3 / +1,0) | 0,553 (0,504–0,598) |
| Tiratore + portiere + piede | 53,1% (49,2–56,4) | −2,9 (−7,4 / +0,7) | 0,546 (0,489–0,588) |

- **Conclusione:** il portiere non aiuta a prevedere il lato rispetto al piede.
- **Indizio debole e coerente:** posizione, spostamento e velocità del portiere verso un lato vanno nella stessa direzione (AUC tra 0,448 e 0,454, ciascuna da sola): il tiro tende ad andare dalla parte opposta. Effetto piccolo, esplorativo.
- **Limiti:** posizioni misurate nell'immagine, non in metri sul campo; il portiere è spesso alto 30–60 pixel, quindi la sua posa è approssimativa.
- **Passo possibile:** misurare in metri sul terreno con la geometria della scena (porta larga 7,32 m, dischetto a 11 m; `cv2.findHomography` o calibrazione del campo come in SoccerNet).

### Controllo: il modello video sa leggere il corpo? (2026-12-23)
Stessa cross-validation del 2026-12-20 (fine-tuning di MViTv2-S, stessi ritagli e gruppi, clip 717–762 escluse), ma con il piede del tiratore come risposta (`--label foot`): un dettaglio del corpo che nei ritagli c'è di sicuro. 702 clip, 78% destri.

- **Risultato:** accuratezza 82,5% (la classe più frequente fa 78%), AUC 0,819; diagonali 0,855, laterali 0,851. La loss di test scende da 0,60 a 0,43 durante l'addestramento, mentre con il lato del tiro saliva.
- **Conclusione:** il procedimento sa imparare un dettaglio del corpo dai ritagli. Se il lato del tiro non si impara, il limite è nell'informazione presente prima del contatto in queste riprese, non nella pipeline.
- **Da sapere:** nelle 31 frontali l'AUC è 0,139, cioè quasi sempre al contrario: il modello usa un indizio legato all'inquadratura (la gamba dal lato della telecamera), non il piede in sé. È un motivo in più per misurare in metri sul campo.
- **Controllo sulle pose:** la velocità della rincorsa misurata dalla posa un secondo prima del calcio distingue "fast" da "slow" annotati con AUC 0,779 (diagonali 0,825, laterali 0,706): le pose misurano cose vere.

### Calibrazione del campo (prova del 2026-12-23)
- **Strumento:** No Bells Just Whistles (CVPRW 2024, github.com/mguti97/No-Bells-Just-Whistles), pesi "single view" allenati su SoccerNet. Riconosce punti e linee del campo e calcola la telecamera, quindi la trasformazione dall'immagine al terreno in metri.
- **Prova su 20 fotogrammi del contatto:** campo ricostruito bene in 7 diagonali su 8 (fallisce una ripresa ravvicinata), 8 laterali su 8, 0 frontali su 4. Circa 6,5 secondi a fotogramma sulla CPU del Mac: il calcolo su tutte le clip va su GPU (Modal).
- **Licenza:** il codice è GPL v2, il progetto MIT. Non va copiato nel repository: si scarica a parte (sul Mac in una cartella esterna, su Modal dentro l'immagine) e il nostro codice lo richiama.
- **Frontali:** escluse per ora (circa il 5% delle clip). Da migliorare in seguito: le riprese frontali sono sempre più usate.
- **Scopo:** posizioni in metri di tiratore, pallone e portiere, uguali in ogni inquadratura: lunghezza e angolo della rincorsa, piede d'appoggio rispetto al dischetto, spostamento del portiere dal centro della porta.

### Misure in metri sul campo (2026-12-23)
**Numeri superati:** la misura del piede d'appoggio era sbagliata, vedi la sezione del 2026-12-27 qui sotto.

Calibrazione su GPU (Modal, `scripts/pose/run_pitch_modal.py`) di 704 clip diagonali e laterali, ogni 5 fotogrammi negli ultimi 3 secondi; misure con `scripts/diagnostics/probe_pitch.py` sulle stesse 586 clip e gli stessi fold della cross-validation video. Intervalli al 95% ricampionando le partite.

- **Qualità della calibrazione:** calibrate 508 clip su 586; in 483 il pallone fermo cade entro 1,5 m dal dischetto (mediana 28 cm): solo queste hanno le misure, le altre restano con il piede. La sinistra del tiratore risulta dalla stessa parte del campo in 94% di 144 clip, a conferma della regola sull'inquadratura.
- **Misure:** lunghezza della rincorsa nella finestra, posizione laterale di partenza, angolo e velocità di arrivo, frenata finale; piede d'appoggio rispetto al pallone; portiere rispetto al centro della porta, distanza dalla linea, spostamento nell'ultimo secondo. Valori realistici (rincorsa mediana 4,9 m nella finestra, arrivo a circa 30° e 3,8 m/s).

| Modello | Accuratezza | Meno il piede | AUC | Diagonali / laterali |
|---|---|---|---|---|
| Solo piede | 56,0% | — | 0,534 | — |
| Piede + tiratore in metri | 57,5% (53,7–61,7) | +1,5 (−0,4 / +3,6) | 0,600 (0,558–0,637) | 0,579 / 0,612 |
| Piede + tiratore + portiere in metri | 57,5% (53,1–61,0) | +1,5 (−1,2 / +3,9) | 0,603 (0,557–0,640) | 0,579 / 0,620 |

- **Conclusione:** il miglior risultato finora e il primo che funziona allo stesso modo nelle due inquadrature, ma non batte il piede con sicurezza e resta lontano dal 65%.
- **Errore trovato e corretto:** il modello di posa scambia caviglia sinistra e destra nel 54% delle clip (74% nelle diagonali, 34% nelle laterali). Nella prima versione il piede d'appoggio era preso per etichetta e sembrava la grandezza migliore (AUC 0,593); preso come la caviglia più lontana dal pallone al contatto scende a 0,538. Lo stesso scambio rende inaffidabili le grandezze di `probe_wholebody.py` che distinguono la gamba d'appoggio da quella che calcia.
- **Grandezze più informative (da sole, esplorativo):** frenata finale (AUC 0,442), velocità di arrivo (0,453), posizione del portiere (0,454): chi arriva più veloce tende a tirare sul lato opposto a quello naturale, chi frena meno sul lato naturale (la direzione della velocità era scritta al contrario, corretta il 2026-12-27).

### Perché i metri non aggiungono niente nelle laterali (2026-12-27)
Analisi esplorativa sulle stesse 676 clip e gli stessi fold di `pitch_20261226/`. Prima prova con uno script fuori dal repository; la correzione è poi entrata in `probe_pitch.py` (ultimo punto).

- **L'accuratezza nasconde un segnale debole:** nelle laterali il piede da solo fa già il 61,0%, perché il lato naturale è più frequente (61,0% contro 52,9% nelle diagonali), e il modello cambia risposta solo in 18 clip su 292. L'AUC però sale da 0,530 a 0,619 (+0,088, da +0,028 a +0,142).
- **Errore di misura trovato:** le caviglie erano proiettate sul prato come se stessero a terra. Con la telecamera a circa 11° (16 m di altezza, 80 m di distanza), 10 cm di altezza diventano circa mezzo metro, in versi opposti nelle due inquadrature. Anche la regola "piede d'appoggio = caviglia più lontana dal pallone" sbaglia, perché il piede che calcia è alto e sembra lontano: il 54% di scambi riportato sopra è quindi sovrastimato.
- **Correzione provata:** posizione della telecamera ricavata dall'omografia, caviglie a 10 cm (20 cm nella rincorsa), piede d'appoggio = caviglia più ferma negli ultimi 4 fotogrammi. Cade in una zona plausibile (0–80 cm di lato, entro 60 cm avanti o indietro) nell'83% delle laterali e nel 76% delle diagonali, contro 6% e 4%. Controllo indipendente dal lato del tiro.
- **Effetto sulle previsioni:** nessun miglioramento. Totale 55,6% contro 58,3% (piede 56,2%), AUC 0,585 contro 0,594 (differenza da −0,043 a +0,016). Laterali: 59,2%, AUC 0,623. Diagonali: 53,2% contro 57,2%, cioè il guadagno sul piede scende da +4,3 a +0,3 punti.
- **Conclusione:** il 58,3% non va presentato come un miglioramento: il vantaggio non resiste alla correzione della misura. Resta un segnale debole nelle laterali, stabile prima e dopo la correzione, che non basta a battere il piede in accuratezza.
- **Correzione in `probe_pitch.py` (2026-12-27):** risultati in `pitch_20261227/` (676 clip) e `pitch_v3/` (le 586 della tabella del README); quelli vecchi restano. Su 676: 56,1% contro 56,2% del piede (−0,1, da −3,1 a +2,5), AUC 0,593; diagonali 53,8%, laterali 59,6%. Su 586: 56,8% (52,1–60,6), +0,9 (−2,1 / +3,6), AUC 0,593; senza portiere 56,3%, AUC 0,575. Piccole differenze dalla prima prova: ora il piede d'appoggio resta vuoto se manca uno degli ultimi 4 fotogrammi. README e GIF aggiornati con `pitch_v3/`.

### Prossime prove sul modello video, regole fissate prima (2026-12-27)
- **Obiettivo:** 60% su tutti i tiri a sinistra o a destra, partite separate, battendo il solo piede. Il modello vede solo fino al contatto.
- **Prova 0, controllo (non è una previsione):** stesso MViTv2-S e stesse impostazioni del 2026-12-20, 16 fotogrammi consecutivi, 8 prima e 8 dopo il calcio. Serve a sapere se il modello legge il lato quando il tiro è già partito. Fotogrammi consecutivi perché il pallone resta nel ritaglio solo 1 o 2 fotogrammi. Ritagli in `output/control_crops/`, separati da quelli veri (`save_kicker_crops.py --after 8 --frames 17`).
- **Lettura decisa prima:** AUC da 0,75 in su, il modello funziona e l'informazione manca prima del calcio; sotto 0,65, problema nella pipeline o nel ritaglio, da risolvere prima di cambiare rete; in mezzo, prova ripetuta con un ritaglio più largo.
- **Esito della prova 0 (2026-12-27):** AUC 0,630 (0,587–0,674), accuratezza 59,0% (54,8–62,7) su 675 clip: sotto la soglia di 0,65, quindi problema nella pipeline o nel ritaglio. Diagonali 0,716 (0,659–0,776, 325 clip), laterali 0,558 (0,493–0,621, 291 clip). Risultati in `output/finetune/control_after8_20261227/`.
- **Controllo sulla prova 0 (esplorativo):** la sola direzione del pallone dopo il calcio (rilevamenti YOLO, regressione logistica, stessi fold) dà AUC 0,737 nelle laterali (257 clip), dove il modello video fa 0,574 sulle stesse clip; nelle diagonali 0,790 contro 0,734 (264 clip). Contando solo il pallone dentro il ritaglio, visibile in 242 clip su 675: laterali 0,674 contro 0,545 (82 clip), diagonali 0,712 contro 0,663 (120 clip). La risposta nei fotogrammi c'è, spesso fuori dal ritaglio, e nelle laterali il modello la perde.
- **Conseguenza:** le prove 1 e 2 aspettano. Il risultato negativo nelle laterali non dimostra che prima del calcio manchi l'informazione.
- **Prova 0 bis (2026-12-27):** identica, con il ritaglio largo il doppio (`--scale 3`, `output/control_crops_wide/`), stesse 675 clip. Il pallone resta visibile più a lungo ma il tiratore è alto la metà. Lettura decisa prima: AUC da 0,75 in su, il colpevole era il ritaglio; sotto 0,65, è la rete o il modo di addestrarla; in mezzo, contano tutti e due.
- **Esito della prova 0 bis (2026-12-27):** AUC 0,595 (0,544–0,645), accuratezza 55,9%: sotto 0,65, quindi il limite è nella rete o in come la si addestra, non nel ritaglio stretto. Laterali 0,558 (come prima), diagonali 0,656 contro 0,716 del ritaglio stretto (differenza da −0,097 a −0,019). Risultati in `output/finetune/control_after8_wide_20261227/`. Il ritaglio stretto resta quello da usare.
- **Prova 0 ter (2026-12-27):** come la 0 bis (ritaglio largo, stesse 675 clip, stessi fold), ma si addestrano tutti i 16 blocchi invece degli ultimi 2 (`--trainable_blocks 16`), senza cambiare altro. Ipotesi: i blocchi congelati, pre-addestrati su Kinetics, scartano la direzione. Lettura decisa prima: AUC da 0,75 in su, ipotesi confermata; sotto 0,65, il freno sono i pochi dati o il tipo di rete; in mezzo, confermata solo se la differenza dalla 0 bis ha l'intervallo tutto sopra zero.
- **Esito della prova 0 ter (2026-12-27): ipotesi confermata.** AUC 0,828 (0,784–0,869), accuratezza 75,7% (71,5–79,3), contro AUC 0,595 con 2 blocchi (differenza da +0,187 a +0,276). Laterali 0,814 (0,730–0,872), diagonali 0,880 (0,834–0,924), frontali 0,457 (54 clip, non le legge). La loss di test scende per la prima volta sotto 0,693 (0,562). Risultati in `output/finetune/control_after8_wide_blocks16_20261227/`. È un controllo: il modello vede il tiro partito, non è una previsione.
- **Conseguenza:** tutti i fine-tuning precedenti addestravano solo 2 blocchi, quindi i loro risultati negativi non dimostrano che prima del calcio manchi l'informazione. Vanno rifatti con tutti i blocchi. Vale anche per la conclusione del 2026-12-23 ("il limite è nell'informazione"), che si basava sul piede.
- **Prova 1:** ultimi 16 fotogrammi consecutivi prima del contatto, mancini specchiati, risposta "lato naturale o opposto". Aggiornata il 2026-12-27 dopo la prova 0 ter, prima di vedere risultati: tutti i 16 blocchi, ritaglio stretto, 676 clip (`pre_contact_blocks16_20261227`). Una seconda corsa identica senza gli ultimi 3 fotogrammi (`pre_contact_blocks16_drop3_20261227`) è solo una verifica: se il risultato crolla, si controlla che in qualche clip il pallone non sia già in moto. Conta la prima corsa, con la regola qui sotto.
- **Esito della prova 1 (2026-12-27):** 66,6% (62,1–71,0) su 676 clip contro 56,2% del solo piede: +10,4 punti (+6,6 / +14,4), AUC 0,733 (0,671–0,784). Laterali 67,1% (+6,2, da +1,1 a +11,4), diagonali 68,9% (+16,0, da +10,0 a +22,8), frontali 50,0% (54 clip). Uno dei 5 fold non si è addestrato (51,5%, loss ferma a 0,68). Rispetta la regola, ma non è confermata.
- **Verifica senza gli ultimi 3 fotogrammi:** 52,8%, AUC 0,523: crollo completo. Quasi tutto il segnale sta negli ultimi 0,12 secondi, contatto compreso.
- **Il pallone era già in moto?** Controllo a vista, alla cieca, su 60 clip a caso: nell'ultimo fotogramma visto dal modello pallone già partito in 1, piede sul pallone o quasi in 16, pallone fermo e piede staccato in 35, illeggibili 8. Da correggere il `kick_frame` della 643, segnata "checked" e da cercare le altre. Il controllo riduce il sospetto ma non lo esclude.
- **Seconda verifica della prova 1 (lanciata il 2026-12-27):** stesse impostazioni senza l'ultimo fotogramma e senza gli ultimi due (`pre_contact_blocks16_drop1_20261227`, `..._drop2_20261227`). Lettura decisa prima: se senza l'ultimo fotogramma la differenza dal piede resta tutta sopra zero, il segnale non dipende dal pallone già in moto; se sparisce, il 66,6% vale solo con l'istante dell'impatto e non va presentato come previsione.
- **Esito della seconda verifica (2026-12-27):** senza l'ultimo fotogramma 60,4% (+4,1 punti sul piede, da +0,1 a +8,6; AUC 0,641, 0,591–0,689), senza gli ultimi due 55,8% (−0,4, da −4,9 a +4,5; AUC 0,578). La regola è rispettata per un soffio: il segnale non dipende solo dal pallone in moto, ma cresce verso l'impatto (52,8 → 55,8 → 60,4 → 66,6%). Il guadagno viene dalle diagonali (+8,0, da +1,6 a +14,9); nelle laterali non è dimostrato (+2,1, da −3,0 a +7,6).
- **Training instabile:** il fold 3 non impara nemmeno le clip di addestramento (57% contro 91–96% degli altri) in tre corse su quattro. Si riconosce senza guardare il test. Da risolvere prima della corsa definitiva.
- **Controllo del momento del calcio (2026-12-27):** pagina locale con uno slider in `output/kick_review/` (807 clip, da 8 fotogrammi prima a 4 dopo), fuori da git e dal bucket. Un controllo automatico segnala 212 dei 676 tiri a sinistra o a destra, quasi sempre a torto: guardate a vista, 20 restano sospette (8 forse in ritardo, 12 forse in anticipo). `kick_frames.csv` si corregge solo dopo la revisione dell'utente.
- **Correzioni dell'utente (2026-12-27):** 11 `kick_frame` cambiati (019, 082, 286, 329, 372, 497, 730: −1; 643: −2; 282, 420, 746: +1), 567 non leggibile e lasciata com'è. Ritagli di queste clip rifatti. Prima versione in `data/backup_20261227/`. Pose, portiere e calibrazione di queste clip usano ancora il momento vecchio: da rifare prima di riusare le misure in metri.
- **Altre 11 correzioni (2026-12-27, approvate dall'utente):** 067, 069, 125, 156, 240, 246, 250, 513, 525, 573, 584, tutte −1: nell'ultimo fotogramma visto dal modello il pallone era già in moto. In totale 22 clip corrette. Se l'utente ha segnato l'istante in cui il piede colpisce il pallone, e non quello in cui si muove, il modello si ferma al massimo un fotogramma prima: nessun rischio di vedere la risposta.
- **Regola per l'istante tra due fotogrammi:** `kick_frame` è il primo fotogramma in cui il pallone si muove, anche solo come scia; il modello si ferma a quello prima.
- **Più fotogrammi al secondo (scartato):** 818 clip su 821 sono a 25 fps e gli originali più veloci non ci sono più. Crearli per interpolazione mescolerebbe il fotogramma prima e quello dopo l'impatto, cioè la risposta. In alternativa ogni risultato si riporta due volte: al contatto e un fotogramma prima.
- **Idea dell'utente, da provare dopo la revisione:** far riconoscere al modello anche il momento dell'impatto. Serve sui video nuovi, dove nessuno lo segna a mano.
- **Corse definitive della prova 1, regole fissate prima del lancio (2026-12-27):** stesse impostazioni della prova 1, con le 22 clip corrette e una regola per i fold che non partono. A metà training (epoca 8 di 15), se il modello indovina meno del 70% delle proprie clip di addestramento, il fold ricomincia con un altro seed, al massimo 2 volte (`--restart_below 0.7`). La scelta non guarda mai le clip di test e il numero di ripartenze resta in `results.json`. Due corse: al contatto (`final_contact_20261227`) e un fotogramma prima (`final_before1_20261227`). I loro risultati sostituiscono 66,6% e 60,4%, anche se sono più bassi. Resta da fare la conferma su clip mai usate.
- **Esito delle corse definitive (2026-12-27), 676 clip, solo piede 56,2%:**
  - al contatto: 68,6% (64,6–72,8), +12,4 punti sul piede (+8,0 / +17,2), AUC 0,750 (0,708–0,795);
  - un fotogramma prima: 65,4% (61,9–69,0), +9,2 punti (+4,0 / +14,6), AUC 0,699 (0,653–0,738).
  - Tutte e due rispettano la regola. Sostituiscono 66,6% e 60,4%. Risultati in `output/finetune/final_contact_20261227/` e `final_before1_20261227/`.
- **Per inquadratura (al contatto / un fotogramma prima):** diagonali 75,1% / 69,5% (+22,2 / +16,6 sul piede, tutti e due sopra zero); laterali 67,8% / 65,1% (+6,8, da +1,7 a +12,9 / +4,1, da −3,0 a +11,6: un fotogramma prima non è dimostrato); frontali 35,2% / 40,7%, sotto il caso (54 clip, causa non nota).
- **Ripartenze:** fold 3 e 4 (contando da 0) in tutte e due le corse, 1 o 2 volte ciascuno; alla fine tutti i fold imparano le proprie clip (87–97%).
- **Limite:** la scelta di addestrare tutti i blocchi è nata da controlli sulle stesse clip. Serve la conferma su clip mai usate.
- **Alternativa scartata:** tenere la corsa migliore tra più seed, perché sceglierebbe guardando il test.
- **Analisi delle frontali (2026-12-27, esplorativa):** 54 clip da 13 gruppi; annotazioni riviste a vista, nessun errore trovato, telecamera sempre dietro il tiratore. Il modello non legge il lato nemmeno quando vede il tiro partito (AUC 0,457, contro 0,814 nelle laterali e 0,880 nelle diagonali): in questa inquadratura non ha imparato a leggerlo. 33 delle 54 clip stanno nello stesso fold, dove per imparare ne restano 21 frontali su 540. Causa probabile, non dimostrata: troppo pochi esempi, e la regola imparata nelle altre inquadrature non vale qui. L'andare sotto il caso può essere sfortuna: l'intervallo dell'AUC (0,167–0,532) comprende 0,5.
- **Senza le frontali (calcolato dopo aver visto i risultati, non sostituisce il dato principale):** 622 clip, 71,5% (68,1–75,7) al contatto e 67,5% (64,3–71,5) un fotogramma prima, contro 56,6% del piede.
- **Frontali dichiarate non coperte (2026-12-27):** README e Notion dicono che per ora il modello vale per laterali e diagonali. Il risultato principale resta quello su tutte le clip (68,6%); quello senza frontali (71,5%) sta accanto, indicato come calcolato a posteriori. Nella conferma sulle partite nuove si riportano tutti e due. Alternativa: raccogliere molte più frontali e riaddestrare, rimandata.
- **Prova 2, ultima:** un modello video auto-supervisionato congelato (V-JEPA 2 o VideoMAE V2) con una testa piccola.
- **Quando una prova vale:** solo se l'intervallo al 95% della differenza dal piede è tutto sopra zero, poi conferma su clip mai usate. Nessun'altra variante.
- **Alternative scartate:** reti più grandi addestrate per intero (la loss di test non è mai scesa sotto quella del caso, 0,693); indovinare a occhio i rigori come "tetto" (un modello può vedere più di una persona).
- **In sospeso:** curva con il 25, 50, 75 e 100% delle clip.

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

### Fine-tuning di MViTv2-S sui ritagli (misura del 2026-12-18, rifatta il 2026-12-20 in "Risultati")
- **Esito:** con i filmati separati AUC 0,549 (IC 95% 0,498–0,599), non distinguibile con sicurezza dal caso. Aggiunto al piede non lo migliora (55,2% contro 56,4%).
- **Per inquadratura (analisi esplorativa):** diagonale AUC 0,635 (0,560–0,708; 243 clip), laterale 0,479 (0,412–0,545; 257 clip).
- **Alternative:** provare altri iperparametri sulle stesse clip (scartata: con così pochi dati si rischia di scegliere una configurazione che va bene per caso).

### Cosa non è dimostrato
Questi risultati valgono per questi modelli e queste clip. Non dimostrano che dal gesto non si possa prevedere la direzione.
I numeri del 16 e 17 dicembre, presenti nel diario completo, non vanno usati come confronto: includevano duplicati e finestre spesso chiuse prima del tiro.
