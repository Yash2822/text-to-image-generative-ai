# Third-Party Notices

This project is distributed under the MIT License for its original project files. That license does not automatically apply to third-party datasets, pretrained model weights, adapters, packages or other external assets referenced by the project.

This notice is an inventory aid, not legal advice or a grant of rights. Check the current upstream terms for the exact files and versions you use, particularly before redistributing model weights, generated assets or trained adapters.

## Datasets and annotations

### MS COCO 2017

- Project website and terms: https://cocodataset.org/
- Official terms: https://cocodataset.org/dataset/termsofuse.htm
- The COCO annotations and website are stated by the COCO Consortium to be licensed under Creative Commons Attribution 4.0 (CC BY 4.0).
- The COCO Consortium does not claim copyright ownership of the underlying images. Image use must comply with the applicable Flickr terms and the rights attached to each original image. Users are responsible for their use of those images.
- The COCO dataset is downloaded separately. COCO images and annotation archives are not included in this repository.

## Pretrained models

### Stable Diffusion 1.5

- Model repository used by the project: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
- The model repository identifies its license as CreativeML OpenRAIL-M.
- Review the full upstream license and model card before use or redistribution. The license includes use restrictions; do not treat the model as being covered by this repository's MIT license.
- Base model weights are downloaded separately and are not committed here.

### OpenAI CLIP ViT-B/32

- Model repository used by the project: https://huggingface.co/openai/clip-vit-base-patch32
- Upstream reference implementation: https://github.com/openai/CLIP
- The OpenAI CLIP source repository publishes an MIT license for that source code. Do not infer from the source-code license alone that every separately hosted model artifact or derivative is automatically licensed for unrestricted redistribution. Check the current model repository metadata, model card and files before redistributing artifacts.
- CLIP weights are downloaded separately and are not committed here.

## Software dependencies

The project installs third-party Python packages through `requirements.txt` and `requirements-sd-lora.txt`, rather than vendoring their source code. These include PyTorch, Transformers, Diffusers, Accelerate, PEFT, scikit-learn, NumPy, pandas, Pillow, Matplotlib, Hugging Face Datasets, Gradio and Weights & Biases.

Each package is subject to its own license, notices, dependencies and version-specific terms. Consult the package's official repository and the license metadata for the exact distribution installed in your environment. The requirements files currently specify version ranges rather than a fully locked environment.

## Project license boundary

The root `LICENSE` applies to original project source code and documentation authored for this repository, except where a file or asset carries a separate notice. It does not relicense COCO images, external annotations, pretrained weights, third-party libraries or separately trained adapters.

No COCO image archive, pretrained base-model checkpoint, LoRA adapter, training checkpoint or model cache is intentionally distributed in this Git repository. Before adding any such asset in the future, review its provenance, license and redistribution conditions and update this notice.
