# Reproducibility

1. Record source commit, environment package freeze, OS, CUDA driver, dataset source/license/release, and consent or access restrictions.
2. Set the split, augmentation, training and bootstrap seeds in config. The examples use 41. The pretrained presets pin Hub revisions. Keep an explicit revision for replacement Hub weights, or use a local .nemo file and its recorded SHA-256.
3. Preserve prepared manifests, quality.json, augmentation.json, run configs, training.json, version logs, export.json, predictions, batch timings, summary.json and actual plotting inputs. Keep those artifacts private when they contain licensed or personal data.
4. Use train/validation to make design decisions. Freeze checkpoints, decoding, audio conditions and scoring before opening test outputs. Compare runs with the same manifest hash and matching settings. Run timing experiments on the same idle device, control precision and threads, and note filesystem cache state and process isolation.
5. Use Lightning seed_everything with worker seeding and deterministic mode where supported. CUDA kernels, native decoding, external codecs and dependency changes can affect determinism. Record multiple seeds for conclusions about training.
6. To recover a training run, add resume with the path to that run's lightning/last.ckpt in a copy of the original config. Run vi-asr train with that config. Keep the output, original configuration and inputs fixed. To start a new unfreezing stage from best.nemo, choose a fresh output path and set freeze_encoder_layers to zero. This restarts optimization.
