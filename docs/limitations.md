# Limitations and verification scope

- The CPU tests use small generated arrays and short synthetic transcripts. Real checkpoints, NeMo restoration and fine-tuning, native RNN-T decoding, CUDA timing, compressed-audio decoding, and pretrained quality remain unverified on this machine. Native NeMo runtime validation should start with a tiny authorized validation subset and a separate short training pilot.
- The official Vietnamese Parakeet checkpoint has a CTC head. The RNN-T code requires a compatible CTC/RNN-T hybrid or RNN-T checkpoint with an appropriate tokenizer for Vietnamese. No Vietnamese RNN-T comparison is prescribed in E01–E08.
- Whisper inputs beyond 30 seconds fail explicitly. The preparation presets cap clips at 25 seconds, leaving room for the slower robustness condition. Long-form chunking, diarization, VAD and streaming are future work.
- Fine-tuning targets native NeMo BPE CTC/RNN-T with a single SentencePiece tokenizer and 16 kHz sample rate. Checkpoint tokenizer expansion, prompt-conditioned models, distributed training, and staged unfreezing inside an optimizer run are outside the prototype.
- Speaker partitions depend on the quality of IDs. Exact waveform deduplication cannot establish disjointness from pretrained data or find near-duplicates. Record these limits for each release.
- Training E05 combines waveform augmentation and SpecAugment, so attribution to individual techniques needs additional runs. The extra waveform copies also change training exposure and scheduler steps at a fixed epoch budget.
- Synthetic white noise cannot represent all real environments. Recorded background and reverberation require separately licensed assets and realistic source selection. Transcript diagnostics require manual verification.
- For GPU work use Linux or WSL2 and validate the pinned NeMo dependency stack against the chosen CUDA driver. Some native extensions and CUDA kernels may need a compatible NVIDIA base environment.
