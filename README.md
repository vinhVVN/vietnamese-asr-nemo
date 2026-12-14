# Robust Vietnamese Automatic Speech Recognition with NVIDIA NeMo

This repository implements a research pipeline for comparing multilingual Whisper, Vietnamese-specialized PhoWhisper, and NVIDIA's Vietnamese Parakeet checkpoint. It supports supervised NeMo adaptation and measures the effects of training augmentation, encoder freezing, acoustic corruption and batch size. Vietnamese tones carry lexical meaning, while regional pronunciation, code-switching and noisy recording conditions can affect the same system differently. The experiments measure those differences alongside the cost of inference.

## Architecture

```mermaid
flowchart LR
    A[Licensed audio and transcripts] --> B[Validate, normalize and resample]
    B --> C[Speaker-grouped manifests]
    C --> D[Train and validation]
    D --> E[NeMo fine-tuning]
    E --> F[Selected checkpoint]
    C --> G[Held-out test]
    G --> H[Clean and deterministic perturbations]
    H --> I[Whisper, PhoWhisper and NeMo adapters]
    F --> I
    I --> J[Quality, efficiency and linguistic diagnostics]
```

## Models and research design

| Model | Role | Configuration |
|---|---|---|
| Whisper | General-purpose multilingual encoder–decoder | `openai/whisper-base` |
| PhoWhisper | Vietnamese-specialized Whisper encoder–decoder | `vinai/PhoWhisper-base` |
| Parakeet | Vietnamese FastConformer encoder with a CTC head | `nvidia/parakeet-ctc-0.6b-Vietnamese` |

Conformer combines convolution for local acoustic patterns with self-attention for longer context. FastConformer increases subsampling efficiency, a useful property when audio sequences dominate compute. CTC learns monotonic alignments with a blank symbol and collapses repeated frame labels. RNN-T combines acoustic representations with a prediction network conditioned on previously emitted tokens, introducing additional decoding work. The adapter supports CTC and RNN-T selection on compatible hybrid checkpoints. The Vietnamese Parakeet preset exposes only CTC. [NVIDIA model card](https://huggingface.co/nvidia/parakeet-ctc-0.6b-Vietnamese) · [FastConformer paper](https://arxiv.org/abs/2305.05084) · [NeMo ASR models](https://docs.nvidia.com/nemo-framework/user-guide/25.09/nemotoolkit/asr/models.html)

E01–E03 compare pretrained models, E04–E06 measure supervised adaptation and training ablations, E07 evaluates acoustic robustness, and E08 measures how batching changes latency, RTF, throughput and peak memory. See [Experimental protocol](docs/experimental_protocol.md) for controls, commands and validity threats.

## Install and prepare a corpus

Run commands from the repository root. Use Python 3.11 for both environments. Install model packages only when ready to run an experiment.

```bash
python -m venv .venv
# POSIX activation: source .venv/bin/activate
# PowerShell activation: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
```

For Whisper and PhoWhisper, install `requirements-whisper.txt`. For NeMo, use a separate Linux or WSL2 environment, install matching CUDA-enabled Torch and Torchaudio wheels, then install `requirements-nemo.txt`. Verify GPU visibility with `python -c "import torch; print(torch.cuda.is_available())"`. The base/lightweight environment needs no GPU.

Place licensed audio under `data/raw/audio/` and put a UTF-8 `metadata.csv` in `data/raw/`. Include `audio_filepath,text,speaker` as column headers. Fill in source, release and license in `configs/dataset/local.json`. For Common Voice, use the Common Voice preset and fill in terms for the downloaded release. Licensed VietSpeech or other data can use the local schema after metadata conversion. The pipeline decodes audio, averages channels, resamples to 16 kHz, rejects silent, invalid and out-of-range clips, and deduplicates decoded waveform hashes. Transcript normalization uses NFC, lowercasing and configurable punctuation replacement while preserving tones, vowel marks and Đ/đ. Grouping by speaker prevents voice characteristics learned on the training split from inflating held-out scores. [Dataset preparation and provenance](docs/dataset.md)

```bash
vi-asr prepare configs/dataset/local.json
vi-asr validate data/prepared/test.jsonl
```

## First experiment and fine-tuning

Install the Whisper requirements, prepare the dataset as above, then run E01. This first model run can populate the Hugging Face checkpoint cache.

```bash
python -m pip install -r requirements-whisper.txt
vi-asr experiment configs/experiments/E01.json
vi-asr report --output results/figures results/E01/summary.json
```

Use validation data for pilot decisions, with a fresh output directory.

```bash
vi-asr evaluate --model configs/models/whisper.json --settings configs/evaluation/clean.json --manifest data/prepared/validation.jsonl --output results/whisper-validation
```

In the NeMo environment, train on the training manifest and select by NeMo validation WER. The presets reuse the checkpoint tokenizer and check unknown tokens on training and validation. They configure AdamW, cosine scheduling, gradient accumulation and clipping, mixed precision, Lightning checkpoints, early stopping, and CSV/TensorBoard logging. Encoder freezing is configurable by layer prefix or for the entire encoder. A new stage can initialize from a prior `.nemo` with zero frozen layers. `.ckpt` resume is for continuing the same run and restores trainer state. E05 adds training-only waveform variants and NeMo feature masking.

```bash
python -m pip install -r requirements-nemo.txt
vi-asr experiment configs/experiments/E04.json
vi-asr experiment configs/experiments/E04.json --score
```

Run `--score` after model selection is locked. Start GPU pilots with a small batch, confirm BF16 support or use a supported precision, and keep enough disk space for model caches, optimizer checkpoints and PCM audio. The Vietnamese NeMo archive is listed at approximately 2.44 GB. Accelerator, batch shape, precision, decoding settings, caching and warm-up influence efficiency comparisons. [Checkpoint files](https://huggingface.co/nvidia/parakeet-ctc-0.6b-Vietnamese/tree/main)

## Evaluation and Vietnamese-specific errors

WER uses whitespace-delimited orthographic tokens, often Vietnamese syllables, and CER uses NFC code points after removing whitespace. WER alone can hide whether an error changed a tone, damaged a name or number, or introduced repeated text. The evaluator reports substitutions, deletions and insertions, corpus-level rates, per-utterance alignments summarized as edit counts, annotated entity misses, digit-sequence edits, and duration/accent strata. Accent comparisons require verified labels. Repetition and high insertion rates are screening signals for human review.

Measure mean, median and P95 batch latency, RTF, throughput, parameter count/bytes and peak allocated CUDA memory. The runner records end-to-end and adapter timing, plus a separate generation measurement where the adapter exposes it. Faster batching can increase throughput while increasing the time an individual request waits. [Metric definitions](docs/evaluation.md)

## Repository layout

| Path | Contents |
|---|---|
| `src/vietnamese_asr/` | Dataset, audio, model adapters, training, evaluation, CLI |
| `configs/` | Dataset, model, augmentation, training, evaluation and E01–E08 presets |
| `scripts/` | Python command wrappers |
| `notebooks/` | Analysis of real run artifacts and locally prepared audio |
| `tests/` and `.github/workflows/` | Offline tests and CPU CI |
| `docs/` | Experimental protocol, architecture, data and reproducibility notes |


## References and acknowledgments

The repository uses PyTorch, Lightning, Hugging Face Transformers, NVIDIA NeMo, NumPy and SciPy. Checkpoint providers and dataset maintainers retain their respective licenses. See [NOTICE](NOTICE.md) for attribution. [Whisper paper](https://arxiv.org/abs/2212.04356) · [PhoWhisper model card](https://huggingface.co/vinai/PhoWhisper-base) · [NeMo repository](https://github.com/NVIDIA-NeMo/NeMo)
