# COCO Text-GAN V2: Design and validation contract

## Motivation from the V1 pilot

The 1,000-step V1 runs showed:

- Very similar matched and mismatched real-pair discriminator probabilities.
- Stronger discrimination between real and generated images than between correct and incorrect captions.
- Noise-like outputs with little prompt sensitivity.
- No demonstrated benefit from the self-attention variant.

V2 therefore changes the representation, discriminator objectives and generator objective together. It is not another small loss-weight experiment.

## Conditioning representation

The text path uses `CLIPTextModelWithProjection.text_embeds`, normalized to unit length. The image teacher uses `CLIPVisionModelWithProjection.image_embeds`, also normalized. Both come from the same pretrained CLIP checkpoint and therefore inhabit the same learned cross-modal space.

The generator receives the projected global text vector and uses it to modulate residual upsampling blocks. The architecture remains a global-text-conditioned GAN; it does not add cross-attention between CLIP tokens and spatial feature maps. This preserves the project's chosen self-attention direction for Task 4.

## Generator

The generator starts from a learned projection of `[noise, condition]` into a 4x4 feature tensor. Residual upsampling blocks use nearest-neighbour upsampling, 3x3 convolutions, GroupNorm and feature-wise affine text modulation. The output is a 256x256 RGB image in `[0,1]`.

The attention variant adds one residual spatial self-attention block at 32x32 resolution. The baseline has no such block. Shared layers are created before the optional attention module so matched seeds preserve common initial weights.

## Discriminator

The discriminator uses residual downsampling blocks with spectral normalization and GroupNorm. It returns:

- A global image feature for image-level realism.
- A 32x32 patch-logit map for local realism.
- A projected visual embedding for image-text matching.
- A projected text embedding for image-text matching.

The attention variant adds residual self-attention at 16x16 resolution. The baseline does not.

## Losses

The discriminator uses hinge losses for global and patch realism:

\[
L_{D,global}=E[\max(0,1-D_g(x))]+E[\max(0,1+D_g(G(z,t)))],
\]

\[
L_{D,patch}=E[\max(0,1-D_p(x))]+E[\max(0,1+D_p(G(z,t)))].
\]

It also uses symmetric, batch-wise multi-positive image-text contrastive learning on real pairs. Pairs with the same COCO image ID are positives; pairs with different image IDs are negatives. This handles multiple captions per image correctly.

The generator combines global and patch adversarial objectives, a learned discriminator-space image-text alignment loss, and a frozen CLIP vision-teacher objective:

\[
L_{G}=L_{G,adv}+\lambda_{Dmatch}L_{G,Dmatch}
+\lambda_{CLIP}L_{CLIP,pair}
+\lambda_{NCE}L_{CLIP,NCE}.
\]

The CLIP vision tower has frozen weights, but the forward pass retains gradients with respect to generated pixels. This lets semantic alignment gradients reach the generator without fine-tuning CLIP.

## Normalization, stability and EMA

GroupNorm has no batch-dependent running statistics. The discriminator additionally uses spectral normalization. Generator samples are evaluated from an EMA copy of generator weights, reducing sensitivity to the last optimizer update.

## Validation metrics

`metrics.csv` includes:

- Generator and discriminator total losses.
- Generator adversarial, discriminator-alignment, CLIP pair and CLIP contrastive losses.
- Discriminator global and patch hinge losses.
- Discriminator image-text retrieval accuracy.
- Frozen CLIP image-text retrieval accuracy and paired cosine similarity.
- Real/fake discriminator scores and positive/hard-negative similarities.

Loss curves are diagnostics, not a quality score. The decisive checks remain held-out prompt response, recognizable image structure, diversity across latent seeds and comparison between baseline and attention under matched settings.

## Scope of automated tests

Unit tests cover shape/range contracts, the projected CLIP feature contract, frozen-vision input gradients, multiple-positive loss behavior, baseline/attention forward passes and a complete CPU optimizer update. They cannot establish CUDA performance or image quality. The full training command must be run in the user's configured Windows environment.
