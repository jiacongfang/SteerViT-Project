"""Offline CPU coverage for Stage 1 steering and its training loop."""

from types import SimpleNamespace
from unittest.mock import patch

from huggingface_hub.errors import LocalEntryNotFoundError
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from steer_rae_v2 import QwenSteerSigLIP2
from steer_rae_v2 import qwen_steer, train_stage1_qwen_steer as trainer


class TinyTokenizer:
    eos_token = "<eos>"
    eos_token_id = 1

    def __init__(self, padding_side="right", pad_token="<pad>"):
        self.padding_side = padding_side
        self.pad_token = pad_token

    @property
    def pad_token_id(self):
        if self.pad_token is None:
            return None
        return 1 if self.pad_token == self.eos_token else 0

    def __call__(self, texts, *, max_length, padding, truncation, return_attention_mask, return_tensors):
        assert max_length == 128 and padding and truncation and return_attention_mask
        assert return_tensors == "pt"
        rows = [[int(token) for token in text.split()][:max_length] for text in texts]
        length = max(map(len, rows))
        ids = torch.full((len(rows), length), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            start = 0 if self.padding_side == "right" else length - len(row)
            ids[i, start:start + len(row)] = torch.tensor(row, dtype=torch.long)
            mask[i, start:start + len(row)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class TinyQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 12)
        self.last_mask = None
        self.last_positions = None

    def forward(self, *, input_ids, attention_mask, position_ids, use_cache, output_hidden_states,
                return_dict):
        assert not self.training and not torch.is_grad_enabled()
        assert not use_cache and output_hidden_states and return_dict
        self.last_mask = attention_mask
        self.last_positions = position_ids
        x = self.embedding(input_ids)
        return SimpleNamespace(hidden_states=(x, x + 2))


class TinyVisionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(8, 8)

    def forward(self, x, attention_mask):
        assert attention_mask is None
        return (x + self.project(x).tanh(),)


class TinyVisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([TinyVisionLayer() for _ in range(4)])

    def forward(self, *, inputs_embeds, return_dict):
        assert return_dict
        states = [inputs_embeds]
        for block in self.layers:
            states.append(block(states[-1], attention_mask=None)[0])
        return SimpleNamespace(last_hidden_state=states[-1], hidden_states=tuple(states))


class _TokenSequence(nn.Module):
    def forward(self, x):
        return x.flatten(2).transpose(1, 2)


class TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = nn.Module()
        self.vision_model.embeddings = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=2, stride=2), _TokenSequence(),
        )
        self.vision_model.encoder = TinyVisionEncoder()
        self.vision_model.post_layernorm = nn.LayerNorm(8)
        nn.init.constant_(self.vision_model.post_layernorm.bias, 10)

    def forward(self, images):
        tower = self.vision_model
        state = tower.encoder(inputs_embeds=tower.embeddings(images), return_dict=True)
        return SimpleNamespace(
            last_hidden_state=tower.post_layernorm(state.last_hidden_state),
            hidden_states=state.hidden_states,
        )


class TinySteering(QwenSteerSigLIP2):
    image_size = (4, 4)
    patch_size = 2
    num_img_tokens = 4
    feature_dim = 8
    text_dim = 12
    steering_layers = (1, 3)

    def __init__(self, token_gate=True, *, tokenizer=None, frozen_dtype=torch.float32, **kwargs):
        super().__init__(
            token_gate, vision_model=TinyVision().to(frozen_dtype),
            text_backbone=TinyQwen().to(frozen_dtype), tokenizer=tokenizer or TinyTokenizer(), **kwargs,
        )


@pytest.fixture
def images():
    return torch.randn(2, 3, 4, 4, generator=torch.Generator().manual_seed(100))


@pytest.mark.parametrize("token_gate, count", [(True, 73_186_971), (False, 73_171_982)])
def test_default_adapter_layout_and_parameter_count(token_gate, count):
    with torch.device("meta"):
        model = QwenSteerSigLIP2(
            token_gate, vision_model=TinyVision(), text_backbone=TinyQwen(), tokenizer=TinyTokenizer(),
        )
    assert tuple(model.gated_cross_attn) == tuple(str(i) for i in range(1, 27, 2))
    assert model.connector.mlp[0].in_features == model.text_dim == 1536
    assert model.lin_seg_head.in_features == model.feature_dim == 1152
    assert sum(value.numel() for value in model.trainable_state_dict().values()) == count


@pytest.mark.parametrize("token_gate", [True, False])
def test_initialization_freezing_and_identity(images, token_gate):
    model = TinySteering(token_gate=token_gate).train()
    assert model.training and model.connector.training
    assert not model.vision_model.training and not model.text_backbone.training
    assert all(not p.requires_grad for p in model.vision_model.parameters())
    assert all(not p.requires_grad for p in model.text_backbone.parameters())
    assert model.lin_seg_head.weight.count_nonzero() == model.lin_seg_head.bias.count_nonzero() == 0
    for block in model.gated_cross_attn.values():
        assert block.attn_gate.item() == 0
        if token_gate:
            assert block.token_gate.weight.count_nonzero() == block.token_gate.bias.count_nonzero() == 0
        else:
            assert block.token_gate is None

    native = model.vision_model(images)
    expected = F.layer_norm(native.hidden_states[-1], (8,), eps=1e-6)
    assert not torch.equal(native.last_hidden_state, expected)
    with patch.object(model, "encode_text", side_effect=AssertionError("Qwen should be bypassed")):
        torch.testing.assert_close(model(images), expected, atol=0, rtol=0)
        for block in model.gated_cross_attn.values():
            block.attn_gate.data.fill_(0.5)
        disabled = model(images, ["2", "3"], gate_factor=0.0, return_dict=True)
    assert disabled["z0"] is None and disabled["delta_z"] is None
    torch.testing.assert_close(disabled["z1"], expected, atol=0, rtol=0)
    torch.testing.assert_close(
        model.forward_from_text_embeds(images, None, None, gate_factor=0.0), expected, atol=0, rtol=0,
    )


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_encode_text_padding_layer_and_truncation(padding_side):
    tokenizer = TinyTokenizer(padding_side, pad_token=None)
    model = TinySteering(tokenizer=tokenizer, text_layer=0)
    hidden, mask = model.encode_text(["2 3", "4 5 6"], "cpu")
    assert tokenizer.pad_token_id == tokenizer.eos_token_id
    assert mask.dtype == torch.bool and not hidden.requires_grad
    assert hidden.shape == (2, 3, 12)
    expected_mask = [False, True, True] if padding_side == "left" else [True, True, False]
    assert mask[0].tolist() == expected_mask
    assert torch.equal(model.text_backbone.last_mask, mask.long())
    assert model.text_backbone.last_positions[0][mask[0]].tolist() == [0, 1]
    expected = F.normalize(model.text_backbone.embedding(torch.tensor([2, 3])), dim=-1)
    torch.testing.assert_close(hidden[0][mask[0]], expected)
    torch.testing.assert_close(hidden.norm(dim=-1), torch.ones_like(mask, dtype=hidden.dtype))
    assert model.encode_text(["2 " * 150], "cpu")[0].shape[1] == 128
    empty_hidden, empty_mask = model.encode_text([""], "cpu")
    assert empty_hidden.shape == (1, 1, 12) and not empty_mask.any()


def test_steered_outputs_accept_raw_qwen_states_and_ignore_padding(images):
    model = TinySteering()
    prompts = ["2", "3 4"]
    initial = model(images, prompts, return_dict=True)
    torch.testing.assert_close(initial["z0"], initial["z1"], atol=0, rtol=0)
    for block in model.gated_cross_attn.values():
        block.attn_gate.data.fill_(0.7)
    model.lin_seg_head.weight.data.normal_()

    result = model(images, prompts, return_dict=True)
    assert set(result) == {"z0", "z1", "delta_z", "seg_logits"}
    assert result["z0"].shape == (2, 4, 8) and not result["z0"].requires_grad
    assert result["seg_logits"].shape == (2, 4)
    torch.testing.assert_close(result["delta_z"], result["z1"] - result["z0"])
    assert result["delta_z"].abs().max() > 0

    hidden, mask = model.encode_text(prompts, images.device)
    hidden = hidden * 5  # Stage 2 can supply unnormalized states.
    hidden[~mask] = torch.nan
    with patch.object(model, "_native_features", wraps=model._native_features) as native:
        logits, features = model.forward_from_text_embeds(
            images, hidden, mask, return_segmentation_logits=True, return_features=True,
        )
        native.assert_not_called()
    torch.testing.assert_close(logits, result["seg_logits"])
    torch.testing.assert_close(features, result["z1"])

    from_blank = model(images[:1], [""], return_dict=True)
    torch.testing.assert_close(from_blank["z1"], from_blank["z0"], atol=0, rtol=0)
    with pytest.raises(ValueError, match="one prompt per image"):
        model(images, "2")
    with pytest.raises(ValueError, match="Expected text states"):
        model.forward_from_text_embeds(images, hidden, mask[:, :-1])


@pytest.mark.parametrize("token_gate", [True, False])
def test_gradients_and_trainable_checkpoint(images, tmp_path, token_gate):
    model = TinySteering(token_gate=token_gate, text_layer=0, frozen_dtype=torch.bfloat16)
    model.lin_seg_head.weight.data.normal_()
    for block in model.gated_cross_attn.values():
        block.attn_gate.data.fill_(0.3)
    logits = model(images, ["2 3", "4"], return_segmentation_logits=True)
    logits.float().square().mean().backward()
    assert model.lin_seg_head.weight.grad.abs().sum() > 0
    assert model.connector.mlp[0].weight.grad.abs().sum() > 0
    for block in model.gated_cross_attn.values():
        assert block.attn_gate.grad.abs().sum() > 0
        assert block.cross_attn.to_q.weight.grad.abs().sum() > 0
        if token_gate:
            assert block.token_gate.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.vision_model.parameters())
    assert all(p.grad is None for p in model.text_backbone.parameters())

    state = model.trainable_state_dict()
    assert all(k.startswith(("gated_cross_attn.", "lin_seg_head.", "connector.")) for k in state)
    path = tmp_path / "checkpoint.pt"
    torch.save({"state_dict": state, "token_gate": token_gate, "text_layer": 0}, path)
    loaded = TinySteering.from_pretrained(path, device="cpu")
    assert not loaded.training and loaded.text_layer == 0 and loaded.token_gate is token_gate
    torch.testing.assert_close(loaded.trainable_state_dict(), state)
    with pytest.raises(ValueError, match="Missing.*lin_seg_head.bias"):
        loaded.load_trainable_state_dict({k: v for k, v in state.items() if k != "lin_seg_head.bias"})


def test_anchor_uses_only_pure_background_on_positive_images(monkeypatch):
    class FixedOutputs(nn.Module):
        def forward(self, images, prompts, return_dict):
            steered = torch.tensor([
                [[2., 2.], [10., 10.], [20., 20.], [4., 4.]],
                [[30., 30.], [30., 30.], [30., 30.], [30., 30.]],
                [[7., 7.], [7., 7.], [7., 7.], [7., 7.]],
            ], requires_grad=True)
            return {"seg_logits": torch.zeros(3, 4), "z1": steered, "z0": torch.zeros_like(steered)}

    monkeypatch.setattr(trainer, "QwenSteerSigLIP2", TinySteering)
    pixels = torch.zeros((3, 4, 4))
    pixels[0, 0, 2] = 1  # mixed upper-right patch
    pixels[0, 2:, :2] = 1  # pure foreground lower-left patch
    pixels[2] = 1
    batch = {
        "image": torch.zeros((3, 3, 4, 4)), "prompt": ["2", "3", "4"],
        "target_pixel_wise": pixels, "target_patch_wise": torch.tensor([
            [0, 0.2, 0.8, 0], [0, 0, 0, 0], [0.25, 0.25, 0.25, 0.25],
        ]), "dataset": ["coco", "coco", "visual genome"],
    }
    criterion = trainer.SoftCrossEntropyLoss()
    model = FixedOutputs()
    seg, _, _, anchor, bg_drift, fg_drift, bg_valid, fg_valid = trainer.batch_terms(
        model, batch, criterion, torch.device("cpu"), False,
    )
    torch.testing.assert_close(seg, torch.tensor([1.3862944, 0.0, 1.3862944]))
    assert bg_valid.tolist() == [True, False, False]
    assert fg_valid.tolist() == [True, False, True]
    assert anchor[bg_valid].item() == 10
    torch.testing.assert_close(bg_drift[bg_valid], torch.tensor([3 * 2**0.5]))
    torch.testing.assert_close(fg_drift[fg_valid], torch.tensor([20 * 2**0.5, 7 * 2**0.5]))
    metrics = trainer.validate(model, [batch], criterion, torch.device("cpu"), False, 1)
    assert metrics["pmass/val/AVG"] == pytest.approx(0.5)
    assert metrics["pmass/val/coco"] == pytest.approx(0.25)
    assert metrics["pmass/val/visual genome"] == pytest.approx(1.0)


def test_trainer_saves_and_resumes_best_checkpoint(images, monkeypatch, tmp_path):
    monkeypatch.setattr(trainer, "QwenSteerSigLIP2", TinySteering)
    pixels = torch.zeros(4, 4)
    pixels[:2, :2] = 1
    data = [{
        "image": image, "prompt": "2 3", "target_pixel_wise": pixels,
        "target_patch_wise": torch.tensor([1., 0., 0., 0.]),
    } for image in images]
    loader = DataLoader(data, batch_size=2, generator=torch.Generator())
    monkeypatch.setattr(trainer, "make_loaders", lambda *_: {
        "train": loader, "val": None, "train_sampler": None,
    })
    scores = iter([0.7, 0.6])
    monkeypatch.setattr(trainer, "validate", lambda *_: {"pmass/val/AVG": next(scores)})
    config = OmegaConf.create({
        "seed": 42, "token_gate": True, "data": {"allowed_datasets": ["coco", "visual genome"]},
        "train": {"train_iters": 1, "batch_size": 2, "num_workers": 0, "precision": "bf16",
                  "initial_lr": 4e-4, "final_lr": 4e-5, "cos_decay_steps": 10, "max_grad_norm": 1.0,
                  "bg_anchor_weight": 1.0, "log_every": 1},
        "eval": {"every_n_steps": 1, "output_dir": str(tmp_path)},
    })
    args = SimpleNamespace(shared_root=None, resume=None)
    device = torch.device("cpu")
    data_config = OmegaConf.create({})
    trainer.train(args, config, data_config, 0, 1, device)
    config.train.train_iters = 2
    args.resume = tmp_path / "last.pt"
    trainer.train(args, config, data_config, 0, 1, device)

    best = torch.load(tmp_path / "best.pt", weights_only=True)
    last = torch.load(tmp_path / "last.pt", weights_only=True)
    assert best["step"] == 1 and last["step"] == 2
    assert best["best_pmass"] == last["best_pmass"] == 0.7
    assert last["scheduler"]["last_epoch"] == 2
    for filename in ("train_metrics.jsonl", "val_metrics.jsonl"):
        assert len((tmp_path / filename).read_text().splitlines()) == 2
    assert not list(tmp_path.glob(".*.pt.*"))


def test_pinned_real_qwen_selective_offline_cpu_load(monkeypatch):
    try:
        snapshot = qwen_steer._snapshot(
            qwen_steer.QWEN_ID, None, revision=qwen_steer.QWEN_REVISION,
        )
    except LocalEntryNotFoundError:
        pytest.skip("Pinned local Scale-RAE snapshot is unavailable")
    opened = []
    requested = set()
    safe_open = qwen_steer.safe_open

    class RecordingShard:
        def __init__(self, path, **kwargs):
            opened.append(path.name)
            self.shard = safe_open(path, **kwargs)

        def __enter__(self):
            self.shard.__enter__()
            return self

        def __exit__(self, *exc):
            return self.shard.__exit__(*exc)

        def get_tensor(self, name):
            requested.add(name)
            return self.shard.get_tensor(name)

    monkeypatch.setattr(qwen_steer, "safe_open", RecordingShard)
    model = qwen_steer._load_qwen_backbone(snapshot, torch.bfloat16, "sdpa").eval()
    state = model.state_dict()
    assert len(model.layers) == 28 and model.config.hidden_size == 1536
    assert len(state) == len(requested) == 338
    assert requested == {"model." + name for name in state}
    assert opened == ["model-00001-of-00002.safetensors"]
    assert not any("diff_head" in name or "mm_projector" in name or "latent_queries" in name
                   for name in requested)
    assert all(p.device.type == "cpu" and p.dtype == torch.bfloat16 for p in model.parameters())
    with torch.no_grad():
        output = model(torch.tensor([[1, 2]]), use_cache=False, output_hidden_states=True)
    assert len(output.hidden_states) == 29
    assert output.last_hidden_state.shape == (1, 2, 1536)
    assert torch.isfinite(output.last_hidden_state).all()
