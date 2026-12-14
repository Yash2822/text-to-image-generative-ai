# COCO + CLIP integration smoke test

Run from the project root:

```powershell
python scripts/smoke_test_coco_text_encoder.py --split both --device auto
```

The script loads one real batch from each selected COCO split, passes its
`TokenizedText` directly into the existing frozen `CLIPTextEncoder`, and checks
embedding shape, finite values, attention-mask shape/content, evaluation mode,
and frozen/no-gradient behavior. It does not train the encoder or iterate the
full dataset.

Use `--device cpu` if GPU memory is needed by another process. Use `--device
cuda` only when the installed PyTorch build reports CUDA availability.

Expected for `openai/clip-vit-base-patch32` with the current 77-token config:

- Token IDs: `(batch_size, 77)`
- Attention mask: `(batch_size, 77)`
- CLIP token embeddings: `(batch_size, 77, 512)`
- Embeddings are finite and have `requires_grad=False`

This validates the actual COCO -> tokenizer -> CLIP path. It does not yet
establish training throughput, select the final image resolution, or create a
persistent embedding cache.
