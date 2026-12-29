# Repository and Submission Readiness Audit

**Audit date:** 29 December 2026  
**Repository:** https://github.com/Yash2822/text-to-image-generative-ai  
**Default branch:** `main`  
**Latest published release:** `v1.2.0`  
**Audit scope:** Public repository, release tags, documentation, CI workflow and application behaviour.

## Executive result

The repository-publication blocker recorded on 18 December has been resolved. The public default branch contains the completed six-task implementation, Showcase Runner, Stable Diffusion 1.5 reference inference path, upgraded Gradio Studio, test suite and project documentation. PRs #19, #26, #27 and #28 are merged after the earlier publication/stabilization PRs. The latest published release remains v1.2.0; the current main branch has moved beyond that immutable release tag. Five new Dependabot update PRs (#20-#24) are open and are treated as optional maintenance, not blockers for internship submission.

The v1.2.0 tag is an immutable release snapshot at commit `37dc5f88e65cfc21987b9fecef6ddda18be43596`. Later code, dependency, testing and documentation maintenance commits advance `main`; they do not move or replace the published release tag.

## Current repository and release state

| Item | Verified state |
|---|---|
| Public repository | [Yash2822/text-to-image-generative-ai](https://github.com/Yash2822/text-to-image-generative-ai) |
| Application baseline reviewed | `f0060fe24bd31489b891634a1e33ab3336eaa92d` (26 December 2026; this PR contains documentation only) |
| Branch protection | Enabled on `main` |
| PR #9 | Merged; adds opt-in temporary Gradio sharing |
| PR #10 | Merged; corrects publication and submission status documentation |
| PR #11 | Merged; final dependency, CI, Showcase Runner, regression-test and LoRA-metrics stabilization |
| PR #12 | Merged; synchronizes final publication status and engineering-report addendum |
| PR #13 | Merged; corrects CI references in publication documentation |
| PR #14 | Merged; updates the publication addendum PDF to the then-current main CI result |
| PR #19 | Merged; adds the ElevanceSkills SD 1.5 / PNDM reference inference preset |
| PR #26 | Merged; fixes prompt-token test expectation and aligns the SD 1.5 reference defaults |
| PR #27 | Merged; adds regression tests for reference configuration and prompt handling |
| PR #28 | Merged; upgrades Gradio Studio with session library, downloads, regeneration, aspect-ratio and negative-prompt controls |
| Superseded Dependabot PRs | #4-#8 closed after the consolidated dependency policy was merged |
| Open Dependabot PRs | #20 Gradio, #21 PyYAML, #22 PEFT, #23 Matplotlib, #24 Pillow; optional maintenance only. No Actions runs were found for their head commits during the 29 December review. |
| Latest release | [v1.2.0](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.2.0) |

### Published release targets

| Release | Purpose | Immutable target commit |
|---|---|---|
| [v1.0.0](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.0.0) | Six-task implementation | `8f6ffe2416316fdb5fb196ee743617b47571ed25` |
| [v1.1.0](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.1.0) | Six-Task Showcase Runner | `55461c313a2c26863afd8b7c3b986ca696d7ae82` |
| [v1.2.0](https://github.com/Yash2822/text-to-image-generative-ai/releases/tag/v1.2.0) | Optional Gradio sharing and application/documentation updates | `37dc5f88e65cfc21987b9fecef6ddda18be43596` |

The v1.0.0 and v1.1.0 tags retain their historical targets. Do not retag published releases to make them point to the current default branch.


## Final main-branch verification (29 December 2026)

| Item | Verified state |
|---|---|
| Current main commit | `f0060fe24bd31489b891634a1e33ab3336eaa92d` |
| Latest successful main CI | [Run 51975700338](https://github.com/Yash2822/text-to-image-generative-ai/actions/runs/51975700338) |
| Windows test suite | 383 passed in 29.81 seconds; one upstream FastAPI/OpenTelemetry deprecation warning |
| Ubuntu test suite | 383 passed in 22.17 seconds; one upstream FastAPI/OpenTelemetry deprecation warning |
| PR #19 | Merged 26 December; PNDM SD 1.5 reference path |
| PR #26 | Merged 26 December; corrected prompt-token test and reference defaults |
| PR #27 | Merged 26 December; reference workflow regression tests |
| PR #28 | Merged 26 December; Gradio Studio session-library upgrade |
| Latest published release | v1.2.0 remains the latest immutable release; later changes are on main and not yet tagged as a new release |

### Final inference validation

The project author ran the merged reference path on the RTX 3050 Laptop GPU using Stable Diffusion 1.5, PNDM, FP16, sequential CPU offloading, 512 × 512 resolution, 25 steps, guidance 7.5 and seed 42. The recorded generation time was 30.70 seconds and peak allocated VRAM was approximately 1.17 GB (out of 4 GB).

The author subsequently completed the Gradio manual acceptance checklist and confirmed that selected-image regeneration works. The UI created a session ZIP archive, but the browser transfer/download of an individual PNG and ZIP was not manually completed. The application tests validate file creation and callback wiring; they do not independently verify a browser download.

### Optional dependency maintenance

Dependabot PRs #20-#24 are currently open:
- #20 Gradio `>=6.34.0,<7`
- #21 PyYAML `>=6.0.5,<7`
- #22 PEFT `>=0.21.3,<0.22`
- #23 Matplotlib `>=3.10.9,<4`
- #24 Pillow `>=12.3.0,<13`

These PRs were mergeable when inspected, but no workflow runs were found for their head commits during this audit. Keep them separate from the completed internship submission. Review and run full Windows/Ubuntu CI before merging any dependency update.

## Six-task implementation

| Work package | Recorded state | Qualification |
|---|---|---|
| 1. COCO dataset audit and data pipeline | Implemented and audited | Full train/validation audit is distinct from representative-sample Showcase validation. Two non-positive-height training bounding boxes were documented. |
| 2. CLIP text processing | Implemented and smoke-tested | Token embeddings use shape `(B, 77, 512)` with finite values. |
| 3. COCO text-conditioned GAN | Implemented and evaluated | V2 EMA baseline loads and generates; semantic image quality remains limited. |
| 4. Attention-enhanced GAN | Implemented and evaluated | V2 attention EMA model loads and generates; it did not outperform the matched baseline in the recorded evaluation. |
| 5. Stable Diffusion 1.5 COCO LoRA | Trained, exported, evaluated and integrated | The recorded paired evaluation did not show aggregate improvement over Base SD 1.5. |
| 6. Gradio application | Integrated and manually exercised | Base SD 1.5 and experimental COCO LoRA both generated images through the UI. |

## Showcase Runner evidence

The recorded full CUDA Showcase run is:

- **Run ID:** `20261217_234017_eba77922`
- **Run date:** 17 December 2026
- **Device:** NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM
- **Overall result:** All six stages marked PASS
- **Output location:** `outputs/project_showcase/20261217_234017_eba77922/`

The saved console transcript and engineering report record the stage outcomes and durations. Task 1 validated train/validation annotation structure and decoded representative samples; it did not repeat the full COCO image audit.

The Showcase Runner's `PASS` means its declared stage checks completed. It is not a claim that the GAN or LoRA improves image quality. A selected stage marked `SKIPPED` or `PARTIAL` now results in a non-zero process exit code. Intentionally unselected stages are still shown as skipped but do not fail the selected subset.

**Original artifact availability:** The original run directory's generated `summary.md`, `summary.json`, `environment.json` and `gallery/index.html` were not available during the earlier submission-package assembly. The compiled execution record must not be presented as the original runner output. If the portal expects the native files, they must be copied from the project machine.

## Automated testing and CI

The recorded Windows hardware-environment regression run on 17 December 2026 completed with **349 passed in 28.07 seconds**.

The GitHub Actions run on protected `main` after PR #14 merged on 20 December 2026 completed with **355 passed on Ubuntu and 355 passed on Windows** ([run 50608965396](https://github.com/Yash2822/text-to-image-generative-ai/actions/runs/50608965396)). Each platform reported one upstream FastAPI/OpenTelemetry deprecation warning. There were no failed tests or dependency-check failures.

The GitHub Actions workflow runs the complete test suite on both platforms using Python 3.10 and CPU PyTorch. It installs the optional Task 5 LoRA dependencies, validates the dependency graph with `pip check`, imports the LoRA stack and checks both application CLI entry points before running the tests.

Current CI status is visible at the [GitHub Actions workflow](https://github.com/Yash2822/text-to-image-generative-ai/actions/workflows/ci.yml). CI validates automated behaviour and import compatibility; it does not replace CUDA inference, a full COCO audit or image-quality evaluation.

## Stabilization changes included in PR #11

- Dependency constraints now use bounded compatibility ranges aligned with the tested application stack; PyTorch remains a separate machine-specific CPU/CUDA installation.
- Both CI operating systems install the optional LoRA training dependencies and run dependency-consistency/import/CLI checks.
- Showcase Runner exit codes now fail when a task selected for execution is skipped, partial or failed. Tasks intentionally excluded through `--only` remain visibly skipped but do not fail the selected subset.
- Regression tests cover Base and LoRA pipeline initialization when a mocked Diffusers pipeline has no VAE attribute, the previously encountered `FakePipe.vae` failure case.
- Showcase environment metadata captures the key data, inference and LoRA training packages.
- LoRA training CSV logs now record the learning rate used by the optimizer update rather than the scheduler's next-step learning rate. A warm-up integration test covers this behaviour.
- Documentation now distinguishes the immutable v1.2.0 tag from later main-branch maintenance commits and explains temporary Gradio sharing and the Windows FRPC security caveat.

## Application demonstration

The Gradio application supports:

1. **Stable Diffusion 1.5 (Recommended)**.
2. **Stable Diffusion 1.5 + COCO LoRA (Experimental)**.

The author manually exercised both backends on 20 December 2026. The matched demonstration used 512 x 512 resolution, 20 steps, guidance 6.0, Euler Ancestral scheduler and seed 69. The Base run recorded 34.25 seconds; the COCO LoRA run recorded 49.74 seconds at LoRA strength 1.0. These are individual demonstration runs, not a formal latency benchmark.

The temporary public Gradio link was confirmed working on 20 December 2026. It is a temporary tunnel to the author's running machine, not permanent hosting. Recheck or regenerate the URL immediately before evaluation.

## Experimental findings retained

- COCO V2 GAN semantic generation quality did not reach a competitive level.
- V2 baseline mean CLIP cosine was 0.22475; attention was 0.2016375, with the baseline winning all eight prompts.
- Base SD 1.5 mean CLIP cosine was 0.3142789351; COCO LoRA was 0.3100747857 over eight prompts and four seeds.
- CLIP cosine is an alignment proxy, not a comprehensive perceptual metric.
- Base SD 1.5 remains the recommended inference backend; COCO LoRA remains experimental.

## Dependencies and reproducibility

The project uses bounded dependency ranges rather than a single lock file. The CI workflow validates the current resolved dependency set on both operating systems and imports the optional LoRA dependencies. PyTorch remains installed separately because CPU and CUDA builds depend on the target machine.

For strict reproduction, record `pip freeze`, Python, PyTorch, CUDA, GPU model and the resolved Hugging Face model revision. A null model revision resolves to the current upstream revision and is not bit-for-bit reproducible indefinitely.

## Remaining external submission actions

The repository publication blocker is closed. Remaining work outside the source repository:

1. Compare the six-task `View Track Details` rubric in the internship portal against the deliverables.
2. Complete portal-specific pre-submission confirmations and any required AI-assistance disclosure.
3. Submit repository, release links, final report and requested evidence through the official portal.
4. Verify the temporary Gradio URL immediately before evaluation.

## References

- Repository: https://github.com/Yash2822/text-to-image-generative-ai
- Releases: https://github.com/Yash2822/text-to-image-generative-ai/releases
- CI workflow: https://github.com/Yash2822/text-to-image-generative-ai/actions/workflows/ci.yml
- ElevanceSkills internship policy: https://www.elevanceskills.com/internship


## 29 December close-out actions

The 40-page final engineering report and editable DOCX were prepared on 28 December 2026. The report includes the six-task development history, negative experimental findings, quantitative evaluations, COCO audit anomalies, final GPU inference validation, Gradio Studio upgrade and remaining acceptance limitations.

The user reports that the PR #28 manual UI acceptance checklist is complete and exact regeneration works. The browser download of an individual PNG and the session ZIP has not been explicitly verified, although ZIP archive creation was observed. This is the only remaining application acceptance check.

The final portal upload and confirmation receipt require the project owner's access and cannot be completed through repository maintenance.

For a concise owner-side action list, see [Final Submission Handover Checklist](final_submission_handover.md).
