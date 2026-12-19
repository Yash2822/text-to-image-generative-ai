# Contributing

Thank you for helping improve this project. Contributions should preserve the repository's focus on the six documented text-to-image work packages, reproducible experiments and honest evaluation.

## Before opening an issue

Search existing issues and documentation first. Use the Bug report form for reproducible defects and the Feature request form for focused improvements. Do not create issues solely to make the repository appear active.

Never upload COCO images or annotations, pretrained model files, LoRA adapters, training checkpoints, generated run directories, credentials or private local paths to an issue or pull request.

## Development setup

Use Python 3.10 or a compatible newer Python version. Install a PyTorch build appropriate for the machine's CPU/CUDA environment before installing the project requirements.

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-sd-lora.txt
python -m pip install -e .
```

The LoRA requirements file contains additional dependencies for Task 5. Keep the locally selected PyTorch/CUDA build compatible with the installed Diffusers and Transformers versions.

## Tests

Run the complete automated suite from the repository root:

```powershell
python -m pytest -q
```

The GitHub Actions workflow runs this suite on Python 3.10 using CPU PyTorch on Ubuntu and Windows. Unit tests should remain independent of local COCO data, private model caches, CUDA hardware and large model downloads. Use fixtures and mocks for tests that do not require real training or inference.

Manual dataset audits, training runs, GPU smoke tests and image-quality evaluations are separate validation activities. Do not represent a passing unit-test suite as proof of model quality or a complete COCO audit.

## Pull request workflow

1. Create a focused branch from `main`, for example `fix/...`, `docs/...` or `chore/...`.
2. Make the smallest change that solves the stated problem.
3. Add or update tests when behaviour changes.
4. Run the relevant tests and, where practical, the complete test suite.
5. Update documentation, configuration examples and third-party notices when affected.
6. Open a pull request against `main` and complete the pull request template.
7. Resolve review comments and wait for both required CI checks, Ubuntu tests and Windows tests, to pass before merging.

Do not force-push to `main` or bypass branch protection.

## Research integrity

Preserve negative results and known limitations. Do not claim that the attention GAN or COCO LoRA improves the baseline unless a properly controlled evaluation supports that conclusion. Record prompts, seeds, model revisions, settings and evaluation limitations when adding experimental results.

## Scope and assets

The COCO dataset, base model weights, trained adapters, checkpoints and generated outputs are not stored in this repository. Keep large or restricted assets outside Git and follow the upstream terms for any dataset, model or package used.
