from __future__ import annotations

import torch

from scripts.train_coco_text_gan_v2 import build_models, update_ema


def test_baseline_and_attention_share_initial_common_weights():
    baseline_g, baseline_d = build_models(
        "baseline",
        latent_dim=32,
        text_embedding_dim=512,
        image_size=64,
        base_channels=8,
        seed=123,
    )
    attention_g, attention_d = build_models(
        "attention",
        latent_dim=32,
        text_embedding_dim=512,
        image_size=64,
        base_channels=8,
        seed=123,
    )

    for name, parameter in baseline_g.state_dict().items():
        if name in attention_g.state_dict():
            assert torch.equal(parameter, attention_g.state_dict()[name]), name
    for name, parameter in baseline_d.state_dict().items():
        if name in attention_d.state_dict():
            assert torch.equal(parameter, attention_d.state_dict()[name]), name


def test_ema_moves_toward_training_parameters():
    source = torch.nn.Linear(4, 3)
    ema = torch.nn.Linear(4, 3)
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.fill_(2.0)
        for parameter in ema.parameters():
            parameter.zero_()
    update_ema(ema, source, decay=0.5)
    for parameter in ema.parameters():
        assert torch.allclose(parameter, torch.full_like(parameter, 1.0))
