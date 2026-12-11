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
