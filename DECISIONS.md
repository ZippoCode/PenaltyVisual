# Registro decisioni — PenaltyVisual

## 2026-11-28 — Approccio: embedding MViTv2 + MLP (non pose + LSTM)

- **Decisione:** proseguire con la pipeline attuale: embedding video MViTv2-S (Kinetics-400) per le fasi rincorsa e calcio + classificatore MLP a 3 classi (left / center / right).
- **Alternative:** piano originale su Todoist, keypoint MediaPipe + Two-Stream LSTM, classificazione binaria.
- **Motivazione:** la pipeline attuale è già implementata fino agli embedding (383 clip); con un dataset piccolo un backbone pre-addestrato usato come feature extractor è più robusto di un LSTM addestrato da zero. Il flusso pose resta come possibile ablation finale.

## 2026-11-28 — Una clip per fase (`running_clips: 1`)

- **Decisione:** usare `running_clips: 1` e `kicking_clips: 1`, coerente con gli embedding già presenti in `data/embeddings/` (tutti di shape `(1, 768)`, generati il 17/10/2025 con l'estrattore "mean").
- **Alternative:** rigenerare gli embedding con 2 clip per la rincorsa (estrattore "total", come nel paper di riferimento). Richiede di rielaborare i 383 video con MViTv2 su CPU (job lungo, durata non misurata).
- **Motivazione:** permette di ottenere subito un primo risultato. Il confronto 1 clip vs 2 clip è rimandato al task di ablation.

## 2026-11-28 — Config unica `configs/config.yaml`

- **Decisione:** un solo file di configurazione locale `configs/config.yaml` (ignorato da git), derivato da `configs/config.example`. Rimosso il vecchio `configs/training.yaml`, incompatibile con le classi di config attuali. I checkpoint del classificatore vanno in `checkpoints/classifier/`, separati dai pesi YOLO.
- **Alternative:** correggere e mantenere `training.yaml` accanto a `config.yaml`.
- **Motivazione:** gli script `.sh` cercano già `configs/config.yaml`; due file di config divergenti erano la causa del training non funzionante.

## 2026-11-28 — Dati da preservare

- **Decisione:** `data/penalty_clips/` e `data/annotations.csv` sono gli unici artefatti non rigenerabili e non vanno mai modificati o cancellati. Tutto il resto (embedding, checkpoint, output, config) si può rigenerare.

## 2026-11-28 — Metadata in input: solo `foot`

- **Decisione:** il modello riceve come metadata solo il piede del tiratore (one-hot, 2 valori). `metadata_size: 2`.
- **Alternative:** tutti i 6 campi annotati (16 valori): foot, in_out, camera_angle, player_visibility, run_speed, fake.
- **Motivazione:** `in_out` si conosce solo dopo il calcio (data leakage). `fake` e `run_speed` richiedono annotazione manuale e dovrebbero già essere catturati dall'embedding della rincorsa. `camera_angle` e `player_visibility` descrivono la ripresa, non il tiratore. Misurato sul dataset: solo `foot` cambia in modo visibile la distribuzione delle direzioni (mancini: right 53%, center 25%; destri: left 41%, right 43%). Gli altri campi restano nel CSV per l'error analysis.

> Nota: la decisione "Una clip per fase" sopra resta valida, ma gli embedding in `data/embeddings/` sono superati: vengono rigenerati in `data/embeddings_crop/` con le scelte qui sotto.

## 2026-11-28 — Crop quadrato centrato sul tiratore

- **Decisione:** prima di MViTv2 ogni frame viene ritagliato con un quadrato che segue il tiratore (`kicker_crop: true`, lato = `crop_scale` 1.5 × dimensione mediana del box YOLO, centro interpolato e smussato), poi ridimensionato a 224×224. Codice in `processing/kicker_crop.py`.
- **Alternative:** lasciare il pre-processing standard di MViTv2 (resize del lato corto a 256 + center crop 224).
- **Motivazione:** sui frame 16:9 delle riprese TV il center crop tagliava fuori il tiratore, che di solito è piccolo e lontano dal centro. Il primo training sugli embedding vecchi era sotto la baseline (43,1% contro ~45% della classe maggioritaria) e un probe di regressione logistica non trovava segnale. Con il crop il tiratore (gambe, anche, piede d'appoggio) e il pallone sono ben visibili (verificato a vista su 3 clip).

## 2026-11-28 — La fase di calcio finisce al contatto

- **Decisione:** la fase di calcio usa i 16 frame prima del contatto e nessuno dopo (`kick_frames_before: 16`, `kick_frames_after: 0`, configurabili). Rincorsa = i 32 frame precedenti (`runup_frames: 32`).
- **Alternative:** includere frame dopo il contatto, come il paper di riferimento (arXiv 2507.12617, che include 8 frame dopo il calcio).
- **Motivazione:** lo scopo è predire la direzione con le sole informazioni disponibili fino al contatto; i frame successivi mostrano il pallone in volo (data leakage).
- **Limite noto:** il frame del contatto è stimato in automatico (distanza minima pallone–tiratore). Su 3 clip di prova ha sbagliato una volta (penalty_001: stimato 75, reale ~85–92, con camera in movimento). La frequenza dell'errore sulle 383 clip va misurata con i fogli in `data/model_inputs/`.

## 2026-11-28 — Input del modello salvati per ispezione

- **Decisione:** con `save_model_inputs: true` per ogni clip si salvano in `data/model_inputs/<clip>/` i frame esattamente come li riceve MViTv2 (`running.mp4`, `kicking.mp4`, in H.264) e un riepilogo `sheet.jpg`.
- **Motivazione:** nella versione precedente non si vedeva cosa entrava nel modello, ed è così che il problema del center crop era passato inosservato.

## 2026-11-28 — Colori RGB e device per MViTv2

- **Decisione:** i frame letti con OpenCV (BGR) vengono convertiti in RGB prima di MViTv2. MViTv2 gira su CPU in locale e su CUDA quando disponibile; MPS non viene usato.
- **Motivazione:** MViTv2 è pre-addestrato su RGB. MPS non implementa `max_pool3d`; con il fallback su CPU non era più veloce (misurato) e gli embedding risultavano identici (differenze ~1e-6).

## 2026-11-28 — Convenzione dell'etichetta `side`

- **Decisione:** `side` (left / center / right) indica dove va il pallone, dal punto di vista del portiere.
- **Verifica:** controllo alla cieca su 4 clip (005, 008, 015, 026): 4/4 coerenti con le annotazioni. Nelle inquadrature TV laterali o diagonali il punto di vista dello schermo e quello del portiere coincidono.

## 2026-11-28 — Dove si tiene traccia del lavoro

- **Decisione:** Todoist contiene solo la roadmap (cosa fare e in che ordine). Le decisioni e lo stato del lavoro stanno in questo file, versionato su GitHub, così sono visibili da ogni macchina (es. il server GPU).

## 2026-12-02 — Dataset ampliato e pulizia: si spostano i file, non si cancellano

- **Decisione:** il dataset passa da 383 a 669 clip (circa 286 annotate a mano in passato e recuperate). Durante la pulizia le clip scartate vengono **spostate** fuori da `data/penalty_clips/`, mai cancellate, e il CSV viene salvato prima di ogni modifica (`data/annotations_backup_20261202.csv`).
- **Alternative:** cancellare direttamente clip e righe del CSV.
- **Motivazione:** `penalty_clips/` e `annotations.csv` non si possono rigenerare (vedi "Dati da preservare"); spostare permette di tornare indietro.

## 2026-12-02 — Duplicati rimossi e penalty_427 divisa in due

- **Decisione:** 13 clip duplicate spostate in `data/removed_duplicates/` (elenco e clip tenuta in `data/removed_duplicates.txt`). Fra annotazioni discordanti di due duplicati si tiene quella verificata a vista (es. 242 tenuta, 192 rimossa). `penalty_427` conteneva due rigori: ora contiene solo il primo (frame 0–109) e il secondo (frame 110–214) occupa lo slot libero `penalty_181`. Originale in `data/replaced_originals/`.
- **Alternative:** tenere i duplicati; scartare la 427 intera.
- **Motivazione:** un duplicato può finire sia in train sia in test e gonfiare i risultati (leakage). Il controllo automatico (dHash del frame centrale) ne ha trovati quasi tutti; il caso 192/242 è emerso solo dal controllo degli stacchi, quindi il controllo per hash da solo non basta.
- **Stato:** 657 clip in `data/penalty_clips/`. Restano da fare: annotare la 181, ricontrollare la riga della 427, riempire gli slot liberi (192, 232–241, 243) con clip nuove.

## 2026-12-02 — Stacchi di inquadratura: gestirli nella pipeline, non tagliando i video

- **Decisione:** gli stacchi a metà clip (elenco in `data/scene_cuts.txt`) non si correggono modificando i video, ma nella pipeline: si useranno solo i frame dopo l'ultimo stacco prima del calcio. Da implementare.
- **Alternative:** tagliare a mano le clip con ffmpeg.
- **Motivazione:** tagliare i video tocca dati non rigenerabili e va rifatto per ogni clip nuova; una regola nella pipeline vale per tutte. Trovati: 16 clip con un primo piano prima del rigore (gruppo A), 7 con la fine del rigore precedente (gruppo B), 3 con un possibile replay dopo il tiro da verificare a vista (027, 035, 441). Gli stacchi nei primi o ultimi ~15 frame (52 clip) sono dissolvenze, probabilmente innocue, non verificate a vista.

## 2026-12-02 — Annotatore: contatto facoltativo, filtro "Not annotated", video muto

- **Decisione:** in `html/` l'annotatore ha i pulsanti ±1 frame e "Mark contact", che salva l'istante del contatto piede–pallone in secondi nella colonna `contact_time` (in Python: frame = round(t × fps)). Il contatto è **facoltativo**. Aggiunti il filtro "Not annotated" e il video muto di default.
- **Alternative:** contatto obbligatorio per salvare; salvare il numero di frame invece dei secondi.
- **Motivazione:** il contatto obbligatorio bloccava la revisione delle clip già annotate; si segnerà in un secondo passaggio. Il browser lavora in secondi e non conosce in modo affidabile il numero di frame, quindi la conversione si fa in Python dove l'fps del video è noto.

## 2026-12-11 — README: risultati propri separati da quelli del paper

- **Decisione:** la sezione "Results" del README riporta solo risultati misurati in questo repo (383 clip, split 70/15/15, 43,1% contro ~45% della classe maggioritaria). La tabella del paper di riferimento (Freire-Obregón et al., arXiv:2507.12617) è in una sezione separata "Reference results", con citazione completa. Sistemate anche le parti superate: classificazione a 3 classi, metadata solo `foot`, crop sul tiratore, struttura del progetto, `pip install -e .`, k-fold segnalata come non funzionante.
- **Motivazione:** prima il README presentava i numeri del paper come se fossero del progetto. I numeri si aggiornano solo dopo un nuovo training sul dataset pulito.

## 2026-12-11 — Nome del progetto: PenaltyVisual

- **Decisione:** il nome del progetto è PenaltyVisual, come il repository GitHub. Il pacchetto Python passa da `penalty_vision` a `penalty_visual` (cartella `src/penalty_visual/`); dopo un `git pull` serve `pip install -e .`.
- **Eccezione:** il workspace Roboflow `penaltyvision` in `scripts/data/download_dataset.py` resta com'è finché non viene rinominato sul sito, altrimenti il download si rompe. I vecchi log restano con il vecchio nome.

## 2026-12-14 — Nessuna ripresa TV nel repository pubblico

- **Decisione:** nel repository non si pubblicano fotogrammi delle clip, né come immagini o GIF né negli output salvati dei notebook (si svuotano prima del commit). L'immagine del README è `docs/assets/penalty-replay.svg`, disegnata solo dai rilevamenti. Anche la cronologia git è stata ripulita e il repository GitHub ricreato con lo stesso nome: messaggi, autori e date dei commit sono invariati, gli hash no.
- **Alternative:** per il README, fotogrammi da un video con licenza libera (Pexels, già usato sul sito); per la cronologia, pulire solo i file attuali oppure chiedere al supporto GitHub di eliminare i vecchi commit.
- **Motivazione:** le clip sono riprese televisive e non si possono ripubblicare. L'animazione mostra una clip del dataset senza usarne i fotogrammi. Pulire solo i file attuali lasciava le immagini scaricabili dai vecchi commit, anche dopo il force push; ricreare il repository le ha eliminate subito, senza perdite (nessuna stella, fork, issue o pull request).
- **Conseguenza:** le copie clonate prima di questa data non si aggiornano con `git pull`: servono `git fetch`, `git reset --hard origin/main` e `pip install -e .`. Da quelle copie non si deve fare push, perché riporterebbe online la vecchia cronologia.
- **Nota:** l'animazione stima il calcio prolungando all'indietro il volo della palla (metodo descritto sul sito), mentre il codice di questo repository usa ancora la distanza minima palla–tiratore. Da valutare se portare qui il nuovo metodo prima di rigenerare gli embedding.

## 2026-12-16 — Embedding con il crop rigenerati con l'attuale stima del calcio

- **Decisione:** gli embedding delle 669 clip vengono rigenerati con il crop sul tiratore in `data/embeddings_crop/`, usando ancora la stima attuale del frame di calcio (distanza minima palla–tiratore). Il nuovo metodo (prolungamento all'indietro del volo della palla) è un task separato.
- **Alternative:** portare prima il nuovo metodo di stima del calcio e rigenerare una sola volta.
- **Motivazione:** la diagnostica del 16/12 (3 clip) ha misurato che negli embedding attuali il tiratore è alto ~33 px su 224 e in una clip su tre esce dal centre crop in 34 frame su 48; con il crop è ~161 px e sempre visibile. Rigenerare subito permette di verificare se il crop fa comparire il segnale; se il nuovo metodo verrà adottato, gli embedding si rigenerano di nuovo (solo tempo macchina).

## 2026-12-16 — Script in sottocartelle per scopo; analisi in `diagnostics/`

- **Decisione:** gli script stanno tutti in `scripts/`, divisi per scopo: `data/` (ex `build_dataset/`: raccolta ed etichettatura delle clip), `embeddings/`, `train/`, `diagnostics/` (ispezione degli input e probe degli embedding). La logica riutilizzabile resta in `src/penalty_visual/`; gli script sono punti di ingresso corti. Gli output delle analisi vanno nella cartella `diagnostics/` nella root, ignorata da git (`/diagnostics/` nel `.gitignore`, ancorata alla root per non escludere `scripts/diagnostics/`).
- **Alternative:** cartelle ad hoc nella root per ogni tipo di script (`training/`, `data_tools/`, ...); lasciare gli script sciolti in `scripts/`.
- **Motivazione:** è la convenzione più diffusa nei progetti ML (es. Cookiecutter Data Science): la root resta corta e leggibile e gli script si trovano per scopo. Le analisi contengono fotogrammi TV, quindi restano fuori dal repository pubblico.

## 2026-12-16 — Nuova strada: keypoint della posa del tiratore

- **Decisione:** dopo il probe negativo sugli embedding MViTv2 si passa ai keypoint della posa del tiratore (17 punti per frame, estratti nel crop già calcolato dal tracking) con un piccolo classificatore. In parallelo resta il task sulla nuova stima del frame di calcio. Il fine-tuning di un modello video sui crop viene esplorato in un task separato a sforzo limitato, per capire se porterebbe risultati significativi.
- **Alternative:** fine-tuning end-to-end di un modello video come strada principale (costo alto, rischio di overfitting con 669 clip); spremere gli embedding attuali (embedding per frame, probe non lineare), con poche possibilità dopo il probe lineare negativo.
- **Motivazione:** misurato il 16/12 su 669 clip: probe lineare sugli embedding con crop 40,2% contro baseline 42,3%; il solo piede del tiratore dà 46,8% (10-fold). Nei paper di riferimento il segnale viene dalla posa e da reti addestrate sul compito: Ranasinghe et al. 68% con la sola posa (singolo test set di ~113 clip, probabilmente ottimista); Freire-Obregón et al. con embedding MViTv2 congelati 51,6% contro 47,3% della classe più frequente, usando anche piede e lato del campo. Il codice per la posa (`detection/pose_detector.py`, MediaPipe) e YOLO-Pose (`ultralytics`) sono già disponibili.

## 2026-12-16 — Dati, diagnostica e checkpoint sincronizzati su Google Drive con rclone

- **Decisione:** le cartelle ignorate da git (`data/`, `diagnostics/`, `checkpoints/`) si sincronizzano con Google Drive tramite rclone (remote `gdrive:`, cartella `PenaltyVisual/`) con lo script `scripts/data/sync_data.sh push|pull [--force] [--dry-run] [cartelle]`. Di base copia solo i file che mancano sulla destinazione e non sovrascrive mai quelli presenti; alla fine elenca quelli presenti su entrambi i lati con contenuto diverso (confronto per hash MD5, quindi i file identici non vengono segnalati anche se hanno date diverse). Con `--force` sovrascrive anche i file diversi, senza backup. Non cancella mai file su nessuno dei due lati. Se il remote non risponde (es. token scaduto) lo script si ferma con un errore invece di saltare le cartelle. rclone usa un client OAuth personale (progetto Google Cloud `rclone-penaltyvisual`), non quello condiviso di rclone.
- **App OAuth in modalità Testing:** per pubblicarla Google richiede homepage e privacy policy pubbliche; si è scelto di restare in Testing con il proprio account come test user. Conseguenza: il token scade ogni 7 giorni. Si rinnova dal Mac (`rclone config reconnect gdrive:`) e si copia il `rclone.conf` sul server, dove il login via browser non funziona senza tunnel.
- **Alternative:** pubblicare l'app con un mini sito (es. GitHub Pages) per homepage e privacy policy, senza scadenza settimanale ma con 15–30 minuti di setup ed esito incerto; client condiviso di rclone (fortemente limitato dal 2027); `rclone sync`, che rende identica la destinazione ma cancella i file mancanti; `rclone copy` semplice, che sovrascrive ogni file diverso anche se la destinazione è più recente (verificato con un test); `--force` con backup della versione sostituita, scartato perché complica lo script per un caso raro e scelto esplicitamente.
- **Motivazione:** i dati (~1 GB, con riprese TV) non possono stare nel repository pubblico, ma servono una copia di sicurezza e un modo per spostarli tra macchine. Nessuna sovrascrittura senza `--force` e nessuna cancellazione: un comando lanciato nel verso sbagliato o dimenticato non può far perdere dati.

## 2026-12-17 — Sync dei dati su Backblaze B2 invece di Google Drive

- **Decisione:** `scripts/data/sync_data.sh` copia `data/`, `diagnostics/` e `checkpoints/` su un bucket privato Backblaze B2 (`b2:penaltyvisual-zippo`, region EU Central) invece che su Google Drive. Remote e chiave stanno in `.env` (ignorato da git, permessi 600; modello in `.env.example`): `SYNC_REMOTE` e le variabili `RCLONE_CONFIG_B2_*` che rclone legge direttamente. Le regole dello script restano le stesse della voce del 16/12: copia solo i file mancanti, elenca quelli diversi, sovrascrive solo con `--force`, non cancella mai.
- **Alternative:** restare su Google Drive pubblicando l'app OAuth (servono homepage e privacy policy su un dominio proprio: GitHub Pages su `zippocode.github.io`, esito non garantito) o in modalità Testing con rinnovo del token ogni 7 giorni; Cloudflare R2 (10 GB gratis, serve una carta); MEGA (20 GB, collegamento rclone meno stabile); OneDrive e Dropbox (5 e 2 GB, troppo piccoli).
- **Motivazione:** la chiave B2 non scade e non richiede browser né rinnovi; B2 è fatto per i backup e di default conserva le versioni precedenti dei file sovrascritti. Limite: 10 GB gratuiti (dati attuali ~1 GB), poi ~6 $/TB al mese.
- **Conseguenza:** la copia su Google Drive del 16/12 (`gdrive:PenaltyVisual`) non viene più aggiornata; il token Drive scade il 23/12.

## 2026-12-17 — Posa del tiratore: MediaPipe su ritaglio stretto, soglia 0,1 e filtro di qualità
- **Decisione:** keypoint estratti con MediaPipe Pose (33 punti, `model_complexity=2`) su un ritaglio stretto attorno al riquadro del tiratore (margine 15%, alto 384 px). Le clip con meno di 40 frame utilizzabili sono state ricalcolate con soglia di detection/tracking 0,1 (al posto di 0,5); il nuovo file sostituisce il vecchio solo se migliore. Un frame conta come "utilizzabile" se anche, ginocchia e caviglie hanno visibilità media ≥ 0,3. Il "Fatto quando" del task passa dal 95% all'80% delle clip con almeno 24/48 frame utilizzabili.
- **Alternative:** YOLO-Pose (`yolo11x-pose`) sul ritaglio quadrato 1,5× (sceglie la persona sbagliata, es. clip 011), con scelta della persona per sovrapposizione col riquadro (fallisce su giocatori sfocati o di spalle, es. 208: 0/48) e sul ritaglio stretto (instabile, es. 147); soglia unica 0,5 (142 clip senza frame utilizzabili); contare tutte le pose trovate senza filtro (a soglia bassa MediaPipe restituisce scheletri con visibilità ~0,01).
- **Motivazione:** misurato su 659 clip: frame utilizzabili dal 67,2% al 79,0%; clip con almeno 24/48 frame da 464 (70%) a 534 (81%); clip a zero da 142 a 69, più 10 clip senza tiratore rilevato. La clip di controllo 259 resta invariata. Le clip residue sono troppo sfocate o piccole (es. 445). Limite noto: il ritaglio può includere un altro giocatore e MediaPipe può posarlo (clip 025, primi frame); il filtro di qualità non lo esclude, servirà un controllo che lo scheletro stia nel riquadro del tiratore.

## 2026-12-17 — Probe sui keypoint: nessun segnale sulla direzione con la posa 2D
- **Decisione:** con le feature della posa 2D attuali la direzione del tiro non è prevedibile meglio delle baseline; la posa così com'è non diventa il nuovo ingresso del modello.
- **Come è stato misurato:** `scripts/diagnostics/probe_keypoints.py --probe`, 10-fold stratificata (seed 42) sulle 491 clip con almeno 24/48 frame validi. Frame validi = gambe con visibilità ≥ 0,3 e scheletro nella posizione attesa dentro il riquadro del tiratore (toglie 1 975 frame su 24 988; i 12 scartati guardati a vista erano tutti sbagliati). Feature: mediana su rincorsa e calcio di posizioni di spalle, anche, ginocchia, caviglie e piedi (relative al centro delle anche, in lunghezze di busto) e angoli (busto, linea spalle/anche, torsione, ginocchia), più direzione della rincorsa dal riquadro. Probe lineare (logistic regression con C scelto in CV interna, valori estremi tagliati ai percentili 1–99) e random forest; test di permutazione con 200 permutazioni.
- **Risultati (3 classi / sinistra-destra):** classe più frequente 42,2% / 51,4%; solo piede 46,0% / 56,1%; embedding MViTv2 37,2% / 49,6%. Posa in coordinate schermo: lineare 44,4% (p=0,08) / 52,8% (p=0,22), random forest 45,8% / 57,6%. Posa con rincorsa allineata (clip specchiate quando il tiratore corre verso la sinistra dello schermo, 308 su 659): lineare 41,8% (p=0,38) / 50,9% (p=0,43), random forest 43,8% / 50,4%. Con anche l'etichetta scambiata nelle clip specchiate (ipotesi "side riferito allo schermo"): nessun segnale (p=0,35 / 0,98). Nessuna variante batte "solo piede".
- **Etichetta:** `side` è dove il tiratore manda la palla (colonna L/C/R della griglia della porta nello strumento di annotazione), indipendente dal portiere e dalla telecamera; documentato nel README.
- **Alternative:** concludere sulle sole coordinate schermo (scartato: la telecamera riprende da lati diversi, 179/222 riprese diagonali con rincorsa verso sinistra e 206/235 laterali verso destra, quindi le feature non erano confrontabili); usare tutte le 659 clip riempiendo le feature mancanti (scartato: diluisce il segnale).
- **Limiti e possibili cause:** posa 2D da riprese TV con punti di vista diversi (la direzione sinistra/destra della porta in molte inquadrature è in profondità, non orizzontale); feature riassunte con la mediana (perde la dinamica dell'ultimo passo); kick frame stimato e tagli di scena non gestiti; 491 clip. Da valutare nei task successivi: posa 3D (`world_landmarks` di MediaPipe), feature negli ultimi frame prima del contatto, fine-tuning video (strada B).
