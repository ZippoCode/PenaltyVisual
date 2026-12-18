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

## 2026-11-28 — Dati da preservare (superata il 2026-12-18)

> **Superata:** i video e le annotazioni si possono correggere e sostituire. Vedi "I video si possono correggere" (2026-12-18).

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

## 2026-12-02 — Stacchi di inquadratura: gestirli nella pipeline, non tagliando i video (superata il 2026-12-18)

> **Superata:** gli stacchi si tolgono tagliando i video. Vedi "I video si possono correggere" (2026-12-18).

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

## 2026-12-17 — Prova veloce posa 3D: segnale debole ma stabile; si prosegue con la posa 3D completa prima della strada B
- **Decisione:** ri-estrarre i keypoint salvando anche le coordinate 3D di MediaPipe (`pose_world_landmarks`) in `data/keypoints3d/` e rifare il probe; la strada B (fine-tuning video) resta il task successivo.
- **Misurato:** scheletro 3D ricostruito dalla profondità grezza `z` già salvata (convertita in pixel con la larghezza del ritaglio), ruotato attorno alla verticale in modo che la linea delle anche in rincorsa sia l'asse x; feature mediane su rincorsa, calcio e ultimi 6 frame. Stesse 491 clip, 10-fold ripetuta su 5 divisioni: random forest su tutte le finestre 48,6% (46,6–50,5) a 3 classi e 60,4% (57,8–61,5) sinistra/destra, contro solo piede 46,0% / 56,1% e posa 2D 45,8% / 57,6%; probe lineare con test di permutazione p=0,02 / 0,01. Solo rincorsa 47,0% / 58,9%; solo ultimi 6 frame 39,9% / 48,8%.
- **Inferito:** il segnale viene quasi tutto dalla rincorsa; i frame vicini al contatto sono probabilmente troppo mossi. Nella posa media la differenza tra tiri a sinistra e a destra è di circa 0,09 lunghezze di busto in 3D (piede e spalla destri più in fuori nei tiri a sinistra) contro 0,03 in 2D. La `z` grezza deforma lo scheletro (visto a vista su 259 e 048).
- **Alternative:** passare subito alla strada B (scartata per ora: costa 2–3 task e parte da zero, mentre la posa 3D completa costa circa 1 task e parte da un segnale misurato); fermarsi alla `z` grezza (scartata: rumorosa).

## 2026-12-17 — Strada della posa chiusa: si passa alla strada B (fine-tuning video)
- **Decisione:** la posa del tiratore estratta con MediaPipe non diventa l'ingresso del modello; il prossimo lavoro è il fine-tuning di un modello video sui ritagli del tiratore (strada B).
- **Misurato:** ri-estrazione completa con le coordinate 3D di MediaPipe (`world_keypoints`, in `data/keypoints3d/`; i frame 2D utilizzabili sono identici all'estrazione precedente in tutte le 659 clip). Stesse 491 clip, 10-fold ripetuta su 5 divisioni: 3D world random forest 43,9% (3 classi) / 53,8% (sinistra/destra), solo rincorsa 45,1% / 56,2%, lineare 41,4% / 50,7% (permutazione p=0,21 / 0,19), contro solo piede 46,0% / 56,1%. Il vantaggio della profondità grezza `z` (48,6% / 60,4%) sparisce con le coordinate 3D pulite. Tipo di inquadratura e verso della rincorsa insieme al piede danno 46,9% / 57,7%.
- **Inferito (non dimostrato):** il vantaggio della `z` grezza veniva probabilmente dal punto di vista della telecamera (larghezza del ritaglio, prospettiva) più che dalla posa. Con riprese TV e 669 clip, nessuna delle tre versioni della posa (2D, `z` grezza, 3D world) batte stabilmente il solo piede.
- **Alternative:** insistere sulla posa con un modello più accurato di MediaPipe (es. specifico per lo sport) — scartata per ora: richiede installazione e configurazione, risultato incerto; usare la `z` grezza come ingresso — scartata: il guadagno non regge con dati 3D migliori.

## 2026-12-18 — Un'unica cartella per i keypoint
- **Decisione:** cancellata la vecchia `data/keypoints/` (solo posa 2D) e rinominata `data/keypoints3d/` in `data/keypoints/`. Dove le voci precedenti citano `data/keypoints3d/`, ora i file sono in `data/keypoints/`.
- **Alternative:** tenere entrambe le cartelle (scartata: doppione).
- **Motivazione:** confronto campo per campo su tutte le 659 clip: i dati vecchi erano tutti contenuti, identici, nella cartella nuova, che in più ha `world_keypoints`. Gli script usano già `data/keypoints/` come percorso predefinito.

## 2026-12-18 — Ritagli per il fine-tuning: 32 frame originali, solo prima del calcio
- **Decisione:** `scripts/embeddings/save_kicker_crops.py` salva in `data/kicker_crops/` i 32 frame che precedono il calcio stimato, ritagliati sul tiratore dai frame originali. Dimensione e posizione del ritaglio usano solo le detection precedenti al calcio.
- **Alternative:** salvare 48 frame come nella pipeline degli embedding (scartata: la finestra "calcio" è la seconda metà della rincorsa ripetuta, non contiene frame nuovi); usare i frame di `ContextConstraint` (scartata: lo sfondo è la mediana di tutto il video, quindi può contenere informazioni successive al tiro, e l'incollaggio lascia bordi artificiali e altri giocatori tagliati).
- **Correzione alle voci del 17/12 sulla posa:** i "48 frame" per clip sono al massimo 32 distinti, e la finestra "rincorsa" comprende anche i frame del calcio. L'affermazione che il segnale venisse "quasi tutto dalla rincorsa" e non dal calcio non è quindi dimostrata. Le accuratezze misurate restano valide.
- **Limiti noti:** 140 clip su 659 hanno meno di 32 frame prima del calcio stimato (35 ne hanno meno di 16): i mancanti sono riempiti ripetendo il primo. In `penalty_001` il calcio stimato cade mentre il tiratore è ancora fermo; quante clip abbiano lo stesso errore non è ancora misurato.

## 2026-12-18 — Duplicati rimossi sul server (17 clip)
- **Decisione:** 17 clip duplicate spostate in `data/removed_duplicates/` e tolte da `data/annotations.csv` (nella stessa cartella: copia precedente delle annotazioni, `annotations_backup_20261218.csv`, ed elenco delle coppie, `removed_duplicates.csv`). Tolte: 181, 192, 232–241, 243 (le stesse del 2/12) e 194, 203, 377, 441. Il dataset passa da 669 a 652 clip.
- **Alternative:** cancellare i video (scartata: non si possono rigenerare); recuperare la versione pulita il 2/12 (non disponibile: la pulizia era stata fatta su un altro computer e non è mai arrivata né sul server né nel backup).
- **Motivazione:** lo stesso rigore in train e test gonfia i risultati. Ricerca con hash di tutti i frame più allineamento temporale e confronto dei pixel; tutte le 17 coppie controllate a vista. La direzione annotata coincide in tutte; per 192/242 (piede diverso) si tiene la 242, verificata a vista il 2/12.
- **Conseguenza:** i risultati del 16 e 17/12 (probe su embedding e posa) sono stati calcolati con i duplicati inclusi e vanno ricalcolati prima di usarli come confronto.

## 2026-12-18 — penalty_427 divisa in due sul server
- **Decisione:** `penalty_427` conteneva due rigori. Ora contiene solo il primo (frame 0–109), con l'etichetta che aveva già (`left`, verificata a vista); il secondo (frame 110–214) è la nuova `penalty_181`, nello slot liberato dal duplicato, annotata `center`. Originale e annotazioni precedenti in `data/replaced_originals/`. Il dataset ha 653 clip.
- **Alternative:** aggiungere il secondo rigore in coda come `penalty_670` (scartata: si riempiono prima gli slot liberi, come nella pulizia del 2/12); scartare la clip.
- **Attenzione:** la `penalty_181.mp4` in `data/removed_duplicates/` è un altro rigore (il doppione della 180). I file calcolati dalla vecchia 181 sono in `data/removed_duplicates/derived/`. Embedding e keypoint della nuova 181 non sono ancora stati generati; quelli della 427 vengono dal video intero.

## 2026-12-18 — I video si possono correggere: tagliati 18 stacchi di scena
- **Decisione:** i video in `data/penalty_clips/` e le annotazioni si possono modificare e sostituire, se serve a pulire il dataset. Le regole precedenti ("Dati da preservare" e "gestire gli stacchi nella pipeline") sono superate.
- **Prima applicazione:** in 18 clip uno stacco di scena cadeva nei 32 frame prima del calcio stimato. La parte prima dello stacco è stata tolta: 116, 137, 147, 197, 199, 242, 274, 302, 325, 334, 339, 347, 348, 356, 586, 589, 591, 594. Le versioni precedenti sono in `data/replaced_originals/`.
- **Alternative:** far partire i ritagli dopo lo stacco senza toccare i video (scartata: ogni script dovrebbe gestire gli stacchi).
- **Verifica:** stacchi trovati con un controllo automatico (istogramma colore e differenza tra frame consecutivi) e guardati a vista uno per uno; numero di frame e velocità controllati dopo il taglio. Le dissolvenze lente e gli stacchi lontani dal calcio o successivi non sono stati toccati.
- **Conseguenza:** keypoint ed embedding di queste clip, della 427 e della 181 sono stati calcolati sui video vecchi (o mancano) e vanno rigenerati prima di riusarli.

## 2026-12-18 — Il bucket è la copia di riferimento dei dati
- **Decisione:** `scripts/data/sync_data.sh` ha solo due comandi, senza opzioni: `push` rende il bucket identico al computer, `pull` rende il computer identico al bucket. Entrambi copiano, sostituiscono ed eliminano, dopo aver mostrato l'elenco e chiesto conferma.
- **Alternative:** lasciare la copia che non elimina mai (scartata: duplicati e file superati restano nel bucket e tornano sugli altri computer); aggiungere un'opzione `--mirror` accanto a `--force` (scartata: troppe opzioni).
- **Motivazione:** la pulizia del dataset deve arrivare uguale ovunque. Il 2/12 era rimasta su un solo computer.
- **Protezioni:** una cartella di origine vuota o mancante viene saltata; con `pull` i file locali sostituiti o eliminati finiscono in `sync_backup/`.

## 2026-12-18 — Momento del calcio: quando il pallone parte, non quando è più vicino al tiratore
- **Decisione:** `KickDetector` stima il calcio con `BallDepartureAnalyzer`: segue il punto in cui il pallone è fermo compensando il movimento della telecamera, e prende il primo frame in cui il pallone non c'è più. Se il pallone si vede in volo, la traiettoria si prolunga all'indietro fino al punto di partenza. Il vecchio metodo (distanza minima pallone–tiratore) resta solo come ripiego. `kick_method` dice quale metodo è stato usato.
- **Significato di `kick_frame`:** primo frame dopo il contatto; l'ultimo frame dei ritagli è quello del contatto.
- **Misurato sul vecchio metodo:** nelle 423 clip in cui il pallone si vede partire, la vecchia stima era in anticipo di oltre 2 frame in 219 (52%), giusta entro 2 frame in 186 (44%) e in ritardo in 18.
- **Verifica del nuovo:** con il pallone visto in volo (423 clip su 642) circa 9 su 10 entro 1–2 frame, su 48 clip casuali guardate a vista; senza volo (160 clip) circa la metà; in 59 clip nessun risultato. Restano circa 230 clip su 653 da controllare, comprese le 11 senza ritaglio.
- **Alternative:** annotare a mano tutte le clip (tenuto per quelle incerte); correggere la vecchia stima con un anticipo fisso (scartata: l'errore varia da 0 a oltre 30 frame).
- **Conseguenza:** embedding, keypoint e probe del 16 e 17/12 usavano finestre spesso chiuse prima del tiro. La conclusione "nessun segnale" non è definitiva e va riverificata con le finestre corrette.

## 2026-12-18 — Momento del calcio controllato a vista in `data/kick_frames.csv`
- **Decisione:** il momento del calcio di ogni clip è in `data/kick_frames.csv` (`kick_frame`: primo frame in cui il pallone ha lasciato il dischetto; `status`: `checked`, `uncertain`, `no_kicker`). Ha la precedenza sulla stima automatica.
- **Come:** le 230 clip incerte guardate su strisce di frame numerati; anche le 423 con stima automatica affidabile ricontrollate a vista, correggendo quelle sbagliate. Precisione attesa: circa 1 frame.
- **Alternative:** fidarsi della sola stima automatica (scartata: alcune clip sbagliate di molti frame, con il rischio di mostrare al modello il pallone in volo).
- **Da sapere:** il controllo è stato fatto su strisce di fotogrammi ridotti, non sul video intero, e senza una seconda verifica. 15 clip `uncertain` hanno il pallone nascosto o immagini troppo sfocate (errore possibile di 2–4 frame). 15 clip `no_kicker`: in 10 il tiratore non viene rilevato, in 5 (060, 064, 477, 565, 583) viene seguita un'altra persona.

## 2026-12-18 — Ritagli rifatti fino al contatto; tiratore seguito anche dove il rilevatore lo perde
- **Decisione:** `data/kicker_crops/` contiene 638 clip su 653, con i 32 frame che finiscono nel momento del contatto (`data/kick_frames.csv`). Dove il rilevatore del tiratore ha dei buchi, `KickerGapFiller` lo segue con un rilevatore di persone generico (`checkpoints/yolo11x-pose.pt`, già scartato per la posa ma utile qui) compensando il movimento della telecamera.
- **Alternative:** lasciare i buchi e interpolare la posizione (scartata: in circa 50 clip il tiratore spariva negli ultimi frame e usciva dal ritaglio).
- **Verifica:** primo, medio e ultimo fotogramma di tutte le clip guardati a vista.
- **Limiti noti:** in 284, 323, 357, 552, 596 e 646 alcuni frame iniziali o centrali mostrano un'altra persona; nella 568 il tiratore esce dal bordo alla fine; 551, 554 e 556 iniziano con una dissolvenza dal nero. 20 clip hanno meno di 16 frame veri.

## 2026-12-18 — Probe di MViTv2 sui ritagli corretti: ancora nessun segnale
- **Decisione:** si procede con il fine-tuning; gli embedding di MViTv2 congelato non bastano nemmeno con i ritagli che arrivano al contatto.
- **Misurato:** 638 clip, 10-fold ripetuta 5 volte. 3 classi: embedding 37,8%, classe più frequente 42,5%, solo piede 46,9%. Sinistra/destra: 47,4%, contro 51,1% e 56,4%. Sulle stesse 637 clip i ritagli vecchi danno 38,0% e 48,6%. Con più regolarizzazione (C da 0,1 a 0,0001) si arriva al massimo a 40,8% e 49,9%.
- **Controllo del metodo:** dagli stessi embedding si riconoscono l'inquadratura (accuratezza bilanciata 85%) e, meno bene, il piede con cui il tiratore calcia (67%). Il test quindi funziona, ma gli embedding descrivono poco i dettagli del corpo.
- **Non dimostrato:** che il segnale non esista. Il test dice solo che un modello non addestrato sul compito non lo mostra.
- **Come rifarlo:** `run_embedding.py --crops_dir data/kicker_crops`, poi `probe_embeddings.py`. Gli embedding nuovi non sono stati salvati in `data/`.

## 2026-12-18 — Fine-tuning di MViTv2-S: primo segnale debole su sinistra/destra, da confermare
- **Cosa:** `run_train_kfold.py` riscritto per addestrare gli ultimi 2 blocchi e la testa di MViTv2-S sui ritagli (5 fold, 15 epoche fisse, seed 42). La versione precedente non partiva.
- **Misurato, 3 classi (638 clip):** modello 42,8%, classe più frequente 42,5%, solo piede 46,9%. Nessun segnale; la classe `center` viene quasi sempre sbagliata (6 su 108).
- **Misurato, sinistra/destra (530 clip):** modello 54,9%, classe più frequente 51,1%, solo piede 56,4%. AUC 0,579 (0,5 = caso; permutazione p=0,001). Non dipende dal piede: tra i soli destri AUC 0,579 (p=0,003). Modello e piede insieme 58,1–58,5%, contro 55,9% attesi se il modello non aggiungesse niente (p=0,006).
- **Dove sta il segnale (analisi esplorativa):** nelle inquadrature diagonali (243 clip, AUC 0,656), non in quelle laterali (257 clip, AUC 0,508).
- **Controllo del metodo:** lo stesso addestramento sul piede arriva all'87,5% su un fold, contro 78,1% della classe più frequente.
- **Non ancora escluso:** che il segnale venga da clip in cui il calcio è segnato un frame in ritardo e il pallone si vede già partire; che dipenda da questa divisione delle clip. Serve ripetere con altre divisioni e senza gli ultimi frame.

## 2026-12-18 — Elenchi della pulizia del 2/12 recuperati: confermano quella di oggi
- **Recuperati dall'altro computer:** `data/removed_duplicates/removed_duplicates.txt` e `data/scene_cuts.txt`.
- **Duplicati:** le 13 coppie del 2/12 sono tutte tra le 17 tolte oggi, con la stessa clip tenuta.
- **Stacchi:** le altre clip dell'elenco hanno lo stacco fuori dai 32 frame usati per i ritagli (o sono escluse), quindi non serve tagliarle. La pulizia di oggi ha trovato in più 12 stacchi vicini all'inizio della clip, che il 2/12 non erano stati controllati a vista.

## 2026-12-18 — Verifica del segnale: regge senza gli ultimi frame, ma può dipendere dal filmato di origine
- **Misurato (sinistra/destra, 530 clip, media di 3 divisioni):** tutti i frame AUC 0,590 (IC 95% 0,541–0,637); senza gli ultimi 3 frame 0,569 (0,522–0,616). Accuratezza media 55,5% e 53,8%, contro 56,4% del solo piede. Diagonale 0,68 / 0,65, laterale 0,52 / 0,51. Il pallone in partenza e la divisione delle clip non spiegano il risultato.
- **Dubbio emerso:** confrontando solo clip vicine nella numerazione (entro 10, quasi sempre dallo stesso filmato) l'AUC scende a 0,534 (0,470–0,606) con tutti i frame e a 0,498 senza gli ultimi 3. Il modello potrebbe riconoscere il filmato o il tiratore, e non il gesto.
- **Conclusione provvisoria:** il segnale non è ancora dimostrato. Serve una cross-validation in cui le clip dello stesso filmato stanno tutte nello stesso fold. Anche i risultati precedenti (probe, posa) usavano fold che mescolavano i filmati.

## 2026-12-18 — Cross-validation con i filmati separati: circa metà del segnale sparisce
- **Cosa:** `run_train_kfold.py --group_size 20`: ogni blocco di 20 clip consecutive sta tutto nello stesso fold (530 clip, 34 blocchi, sinistra/destra, seed 42, 1 e 2; più una prova senza gli ultimi 3 frame con seed 42).
- **Misurato, tutti i frame (media di 3 divisioni):** AUC 0,549 (IC 95% 0,498–0,599), contro 0,592 con i filmati mescolati. Il calo è 0,04 (0,00–0,09). Accuratezza media 52,8%, contro 56,4% del solo piede. Aggiungere il modello al piede non migliora: 55,2% contro 56,4%.
- **Misurato, senza gli ultimi 3 frame (una divisione):** AUC 0,537 (0,488–0,584), accuratezza 53,0%.
- **Per inquadratura (analisi esplorativa):** diagonale 0,635 (0,560–0,708; 243 clip), senza gli ultimi 3 frame 0,601 (0,522–0,681). Laterale 0,479 (0,412–0,545; 257 clip).
- **Lettura:** parte del segnale precedente veniva dal filmato o dal tiratore. Su tutte le clip quello che resta non si distingue con sicurezza dal caso. Nelle diagonali resta un indizio, ma il sottogruppo è stato scelto guardando i risultati e va confermato su clip nuove.
- **Limiti:** i blocchi da 20 approssimano i filmati; lo stesso tiratore può comparire in blocchi lontani. La clip 181 viene dalla divisione della 427 e sta in un blocco diverso.

## 2026-12-18 — Strada B (fine-tuning di MViTv2-S sui ritagli): ci si ferma qui
- **Decisione:** non si prosegue con il fine-tuning di MViTv2-S sui dati attuali. Con i filmati separati non batte la baseline del solo piede (52,8% contro 56,4% su sinistra/destra) e non le aggiunge niente; su 3 classi, con i filmati mescolati, è alla pari con la classe più frequente (42,8% contro 42,5%).
- **Pista aperta:** le inquadrature diagonali (AUC 0,635 su 243 clip). Da riprendere solo con clip diagonali nuove, usate come verifica indipendente.
- **Alternative:** provare altri iperparametri o altri modelli sulle stesse clip (scartata: con così pochi dati si rischia di scegliere una configurazione che va bene per caso); continuare subito sulle diagonali (rimandata: servono prima clip nuove).
- **Regola per le prossime prove:** valutare sempre con i filmati separati (`--group_size 20`) e confrontare con il solo piede.
- **Non dimostrato:** che dal gesto non si possa prevedere la direzione. Il risultato vale per questo modello e queste clip.

## 2026-12-18 — Posa rifatta con il momento del calcio corretto e i filmati separati: non batte il solo piede
- **Perché rifarla:** la posa era stata scartata il 17/12 con finestre spesso chiuse prima del tiro e con filmati mescolati tra i fold.
- **Cosa:** `extract_keypoints.py --crops_dir data/kicker_crops` stima la posa sui frame fino al contatto, con gli stessi riquadri dei ritagli; 638 clip in `data/keypoints_contact/` (soglia 0,5, poi 0,1 per le clip con meno di 27 frame utilizzabili). I vecchi `data/keypoints/` non sono stati toccati.
- **Come è stato misurato:** 475 clip con almeno 16 frame validi; 5 fold con blocchi di 20 clip consecutive, 10 divisioni; feature mediane su rincorsa, ultimi 16 e (solo in 3D) ultimi 6 frame; modello lineare e random forest.
- **Misurato, sinistra/destra (391 clip):** solo piede 57,5%. La versione migliore, 3D world lineare, 55,6% (AUC 0,590, IC 95% 0,524–0,647); insieme al piede 56,4%. Le altre versioni della posa, senza piede, 51,9–54,4%.
- **Misurato, 3 classi (475 clip):** solo piede 47,4%, migliore posa 44,4%, posa e piede 45,2%.
- **Effetto della finestra corretta (stesse 378 clip):** 3D world lineare da 48,8% a 54,9%, ma la posa 2D non migliora (2D schermo lineare da 53,8% a 53,1%). Il miglioramento non è quindi uniforme.
- **Tra i soli destri (306 clip):** la posa 3D dà AUC 0,573 (0,502–0,640). Resta un indizio debole che non viene solo dal piede, ma è la migliore di più versioni provate, quindi probabilmente ottimista.
- **Conclusione:** il risultato del 17/12 è confermato con una prova più corretta: la posa di MediaPipe, riassunta così, non serve come ingresso del modello.
- **Limiti:** 163 clip escluse per posa insufficiente; i blocchi approssimano i filmati; le feature mediane perdono la dinamica del gesto.
