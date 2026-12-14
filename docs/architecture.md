# Architecture

The CLI loads JSON experiment presets and dispatches preparation, fit, scoring and reporting. Relative config references resolve from the current working directory. Manifest input paths resolve relative to the manifest, and generated manifests contain absolute paths. Prepare writes 16 kHz mono float WAVs so that inference and training can ingest the same prepared samples.

The ASR interface takes ordered lists of mono float arrays. Whisper and PhoWhisper share feature extraction and generation. NeMo delegates to native batched transcription and selects the appropriate model head. Framework imports and model loading are deferred to the commands that need them. Training restores the same native architecture through a separate entry point and uses NeMo data loading, optimization and spectrogram augmentation. Lightning owns fit, validation, early stopping and checkpoints.

Robustness changes waveforms at evaluation time. Training waveform augmentation materializes a separate training manifest and writes the transformation configuration and asset hashes. Both routes use deterministic seeds derived from stable utterance IDs. Optional reverberation convolves a supplied impulse response, normalizes its energy and truncates the tail to the original duration.
