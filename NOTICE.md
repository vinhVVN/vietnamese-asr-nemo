# Attribution

The Python modules, configurations, documentation, and tests in this repository are original project code. The project license applies to this material. Dependencies and pretrained files retain their own licenses and notices. Checkpoints, datasets and language-model assets are acquired separately.

- NVIDIA NeMo provides ASR architecture, tokenizer, training and inference primitives. NeMo source uses Apache-2.0. The selected Vietnamese Parakeet model card lists the NVIDIA Open Model License. [NeMo source](https://github.com/NVIDIA-NeMo/NeMo) · [Vietnamese Parakeet card](https://huggingface.co/nvidia/parakeet-ctc-0.6b-Vietnamese)
- OpenAI Whisper provides the multilingual baseline. The distributed Transformers checkpoint card lists Apache-2.0, and OpenAI's Whisper source repository lists MIT. [Checkpoint](https://huggingface.co/openai/whisper-base) · [Whisper source](https://github.com/openai/whisper)
- VinAI PhoWhisper provides Vietnamese-specialized pretrained weights. The selected model card lists BSD-3-Clause. [PhoWhisper card](https://huggingface.co/vinai/PhoWhisper-base)
- Hugging Face Transformers, PyTorch, Lightning, NumPy, SciPy, SoundFile and Matplotlib are external dependencies. Review their notices when redistributing an environment. [Transformers](https://github.com/huggingface/transformers) · [PyTorch](https://github.com/pytorch/pytorch) · [Lightning](https://github.com/Lightning-AI/pytorch-lightning)
- Common Voice and other corpora remain subject to the selected release's terms. Record provenance with every prepared manifest. [Dataset guidance](docs/dataset.md)
