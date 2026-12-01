# Experimental protocol

Prepare and validate a single licensed speaker-disjoint corpus before starting. Keep validation and test manifests frozen. Only use validation for hyperparameter tuning, early stopping and decisions about release, model or decoding. Register final selected checkpoints before using the held-out test. Use the same preparation, NFC scoring normalization, test order and references for all comparisons. Record dataset release, speaker coverage, manifest and asset hashes, code version, checkpoint revision, package stack, device and seeds. Training, split, perturbation and bootstrap seed defaults are 41. Store timestamps and raw artifacts for reruns. Use the Whisper environment for Whisper/PhoWhisper and the NeMo environment for Parakeet or exported checkpoints.

## E01 · Whisper baseline

- **Hypothesis.** A multilingual model can establish a useful Vietnamese baseline.
- **Independent variables.** Checkpoint family and revision, with E01 as the reference arm.
- **Controlled variables.** Use the same clean corpus, normalization and batch policy as E02–E03.
- **Dataset.** None for fit. Use validation for pilot checks and locked test for reporting.
- **Model.** Whisper base, Vietnamese transcription, greedy generation, batch 1.
- **Metrics.** WER/CER, S/D/I, confidence intervals, linguistic strata and adapter timing.
- **Outputs.** results/E01/summary.json, predictions and batch timings.
- **Reproducibility.** Archive checkpoint revision, generation parameters, normalization and manifest checksum.
- **Validity threats.** Multilingual pretraining may overlap the test corpus. Short clips can favor fixed-window inference.
- **Status.** Implemented preset. Experiment not executed.

```bash
vi-asr experiment configs/experiments/E01.json
```

## E02 · PhoWhisper baseline

- **Hypothesis.** Vietnamese specialization can lower error rates on the selected domain.
- **Independent variables.** Whisper versus PhoWhisper checkpoint family under matched decoding.
- **Controlled variables.** Match E01's processor sampling rate, greedy generation, test order and text normalization.
- **Dataset.** Same locked test as E01.
- **Model.** PhoWhisper base, Vietnamese transcription, greedy generation, batch 1.
- **Metrics.** WER/CER, S/D/I, confidence intervals and tone/entity/numeric diagnostics.
- **Outputs.** results/E02/summary.json, predictions and batch timings.
- **Reproducibility.** Archive the VinAI revision and use the same dataset checksum as E01.
- **Validity threats.** Training exposure may differ across corpora. Differences cannot be attributed to specialization alone.
- **Status.** Implemented preset. Experiment not executed.

```bash
vi-asr experiment configs/experiments/E02.json
```

## E03 · Compatible NeMo pretrained baseline

- **Hypothesis.** A Vietnamese FastConformer-CTC model can offer a different accuracy and latency profile.
- **Independent variables.** Pretrained architecture and checkpoint family.
- **Controlled variables.** Use the same comparison dataset and reporting protocol as E01/E02.
- **Dataset.** Same locked test as E01 and E02.
- **Model.** NVIDIA Vietnamese Parakeet, native CTC greedy decoding without external LM.
- **Metrics.** WER/CER, S/D/I, RTF, latency, throughput and peak memory.
- **Outputs.** results/E03/summary.json, predictions and batch timings.
- **Reproducibility.** Record the native NeMo version, checkpoint SHA or revision, and CTC strategy.
- **Validity threats.** Parameter scale, language modeling, and pretraining data differ across families.
- **Status.** Implemented preset. Experiment not executed.

```bash
vi-asr experiment configs/experiments/E03.json
```

## E04 · NeMo fine-tuning

- **Hypothesis.** Adapting Parakeet on the target training corpus can improve matched-domain accuracy.
- **Independent variables.** Pretrained versus fine-tuned weights.
- **Controlled variables.** Hold the starting checkpoint, tokenizer, split and evaluation decoding constant.
- **Dataset.** Fit train, select on validation, then score locked test.
- **Model.** Parakeet CTC, all encoder layers trainable, AdamW with cosine schedule, no configured augmentation.
- **Metrics.** Native validation WER/loss, held-out WER/CER and quality deltas versus E03.
- **Outputs.** checkpoints/E04 training logs, best.nemo, and results/E04 artifacts.
- **Reproducibility.** Archive training.json, validation curves, the checkpoint selected by minimum validation WER, and all split hashes.
- **Validity threats.** Out-of-domain quality may decline, and optimizer/seed variation may affect downstream comparisons.
- **Status.** Implemented preset. Experiment not executed.

```bash
vi-asr experiment configs/experiments/E04.json
vi-asr experiment configs/experiments/E04.json --score
```

## E05 · Augmented fine-tuning

- **Hypothesis.** Training perturbations can reduce error under held-out acoustic distortions.
- **Independent variables.** Combined waveform perturbations and SpecAugment compared with E04.
- **Controlled variables.** Hold checkpoint, tokenizer, training split, validation criterion, and evaluation noise seed constant.
- **Dataset.** Augment train only, select on clean validation, score locked clean and perturbed test.
- **Model.** Parakeet CTC with the E04 optimizer and encoder policy, waveform augmentation preset and NeMo feature masks.
- **Metrics.** Clean and condition-specific WER/CER, S/D/I, and validation curves. Compare matched E04 robustness outputs from E07.
- **Outputs.** data/augmented/augmentation.json, checkpoints/E05 logs and results/E05 artifacts.
- **Reproducibility.** Archive training augmentation settings, seeds and asset hashes as well as SpecAugment settings.
- **Validity threats.** Exposure and scheduler steps can differ at a fixed epoch budget. The bundled arm cannot identify a single useful augmentation. Confirm with matched optimizer-step budgets and factorial validation runs.
- **Status.** Implemented preset. Experiment not executed.

```bash
vi-asr experiment configs/experiments/E05.json
vi-asr experiment configs/experiments/E05.json --score
```

## E06 · Encoder freezing ablation

- **Hypothesis.** Freezing the encoder can lower training cost with a measurable change in recognition quality.
- **Independent variables.** All encoder layers frozen versus E04's fully trainable encoder. Optional prefix arms use new output directories.
- **Controlled variables.** Match E04's initial weights, optimizer, batch and selection criterion.
- **Dataset.** Identical train, validation, and held-out test manifests as E04.
- **Model.** Parakeet CTC, same optimizer preset and no augmentation. Encoder held in eval mode when fully frozen.
- **Metrics.** Native validation WER/loss, held-out WER/CER, trainable parameter count and fit duration from training logs.
- **Outputs.** checkpoints/E06 logs and selected export, results/E06 artifacts.
- **Reproducibility.** Record frozen trainable parameter counts, validation-selected export and actual optimizer step counts.
- **Validity threats.** Fixed LR and early stopping may favor one arm. Augment the protocol with repeated seeds and matched-step validation if drawing causal conclusions.
- **Status.** Implemented preset. Experiment not executed.

```bash
vi-asr experiment configs/experiments/E06.json
vi-asr experiment configs/experiments/E06.json --score
```

## E07 · Noise robustness benchmark

- **Hypothesis.** Model error rises as SNR decreases, and training augmentation may change that degradation curve.
- **Independent variables.** Model family, adaptation arm, SNR and speed.
- **Controlled variables.** Use matched per-utterance noise, sample order, normalization and batch settings across arms.
- **Dataset.** Identical held-out test items in every condition.
- **Model.** E01–E05 model presets, with E04/E05 exported checkpoints. Clean, 20/10/5/0 dB, 0.9× and 1.1×.
- **Metrics.** WER/CER with confidence intervals, change from clean, error strata, WER versus SNR.
- **Outputs.** results/E07-* summaries and predictions, robustness figure.
- **Reproducibility.** Record condition parameters, shared SNR realizations, model revisions and actual asset hashes.
- **Validity threats.** White noise is limited as a proxy for realistic acoustic scenes. Pitch changes with speed perturbation. Treat test conditions as repeated measures of the same utterances.
- **Status.** Implemented preset. Experiment not executed.

```bash
vi-asr experiment configs/experiments/E07.json --only-model whisper
vi-asr experiment configs/experiments/E07.json --only-model phowhisper
vi-asr experiment configs/experiments/E07.json --only-model parakeet
vi-asr experiment configs/experiments/E07.json --only-model E04
vi-asr experiment configs/experiments/E07.json --only-model E05
```

## E08 · Inference efficiency benchmark

- **Hypothesis.** Increasing batch size can improve throughput while increasing batch service time and memory.
- **Independent variables.** Model family and batch size 1 or 4.
- **Controlled variables.** Use the same physical device, audio, order, warm-up count and timing scopes.
- **Dataset.** Same held-out clean test manifest in fixed order.
- **Model.** E01–E03 checkpoints and greedy configurations. Use the same explicit device; save stack and precision metadata.
- **Metrics.** Mean/median/P95 latency, RTF, throughput, peak CUDA allocation, parameters and paired WER/CER.
- **Outputs.** results/E08-* summaries and batch timing records, quality–latency figure.
- **Reproducibility.** Record input ordering, warm-up, batch sizes, implementation scope, GPU model and stack. Keep per-batch timings.
- **Validity threats.** OS cache, clock variability, different frontend padding and decoder work can affect timings. Run repeated fresh processes and document warm-up.
- **Status.** Implemented preset. Experiment not executed.

```bash
vi-asr experiment configs/experiments/E08.json --only-model whisper
vi-asr experiment configs/experiments/E08.json --only-model phowhisper
vi-asr experiment configs/experiments/E08.json --only-model parakeet
```
## Results template

| ID | WER | CER | Median batch latency | RTF | Peak CUDA allocation |
|---|---|---|---|---|---|
| E01 | Not evaluated | Not evaluated | Not evaluated | Not evaluated | Not evaluated |
| E02 | Not evaluated | Not evaluated | Not evaluated | Not evaluated | Not evaluated |
| E03 | Not evaluated | Not evaluated | Not evaluated | Not evaluated | Not evaluated |
| E04 | Not evaluated | Not evaluated | Not evaluated | Not evaluated | Not evaluated |
| E05 | Not evaluated | Not evaluated | Not evaluated | Not evaluated | Not evaluated |
| E06 | Not evaluated | Not evaluated | Not evaluated | Not evaluated | Not evaluated |
| E07 | Not evaluated | Not evaluated | Not evaluated | Not evaluated | Not evaluated |
| E08 | Not evaluated | Not evaluated | Not evaluated | Not evaluated | Not evaluated |

For E07 record a row per model and condition. For E08 record a row per model and batch size. Report confidence intervals and the S/D/I counts with corpus metrics. For comparisons of uncertainty in score differences, a future paired bootstrap should resample matched test clusters rather than compare independently estimated intervals.
