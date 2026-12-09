import io
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from steer_rae_v2.dataset_edit import EditLatents, heldout_hashes, image_hash, parquet_rows
from steer_rae_v2.eval_v2_benchmarks import Metrics, masked_ssim, merge, pie_mask
from steer_rae_v2.incontext_dit import InContextLightningDiT, MODES
from steer_rae_v2.lora import LoRALinear, extract_trainable_state_dict, inject_lora, load_trainable_state_dict
from steer_rae_v2.preencode_latents import encode_batch, write_chunk
from steer_rae_v2.train_stage2_edit import atomic_save
from steer_rae_v2.unified_editor import DEFAULT_ROOT, SteerRAEv2Model, cfg_dropout, rf_pair, setup_upstream, shift_time


@pytest.fixture(scope="module", autouse=True)
def upstream():
    setup_upstream(DEFAULT_ROOT)
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(123)


def tiny_dit():
    from scale_rae.model.diffusion_loss.models.lightningDiT import LightningDiT
    model = LightningDiT(input_size=16, patch_size=1, in_channels=4, hidden_size=16, z_channels=16,
                         num_heads=2, depth=2, mlp_ratio=2, class_dropout_prob=.1)
    for layer in [block.adaLN_modulation[1] for block in model.dit_blocks] + [model.final_layer.linear]:
        nn.init.normal_(layer.weight, std=.08)
    return model.requires_grad_(False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_lora(dtype):
    base = nn.Linear(7, 9).to(dtype)
    inputs = torch.randn(3, 7).to(dtype)
    layer = LoRALinear(base, 2, 4, .1)
    assert torch.equal(layer(inputs), base(inputs))
    assert layer.lora_B.dtype == dtype == layer.lora_A.dtype
    assert sum(param.numel() for param in layer.parameters() if param.requires_grad) == 2 * (7 + 9)
    layer(inputs).sum().backward()
    assert layer.lora_B.grad.abs().sum() > 0 and base.weight.grad is None
    model = nn.ModuleDict(dict(proj=base, keep=nn.Linear(7, 9)))
    assert inject_lora(model, ("proj",), 2, 4) == ["proj"]
    assert isinstance(model.proj, LoRALinear) and type(model.keep) is nn.Linear


@pytest.mark.parametrize("mode", MODES)
def test_native_512_and_rope(mode):
    backbone = tiny_dit()
    wrapped = InContextLightningDiT(backbone, mode)
    wrapped.train()
    x_t = torch.randn(2, 4, 16, 16, requires_grad=True)
    context = torch.randn_like(x_t)
    condition = torch.randn(2, 256, 16)
    delta = torch.randn(2, 256, 4)
    time = torch.tensor([.1, .9])
    query = torch.randn(2, 2, 256, 8)
    native_rotary = backbone.feat_rope(query)
    assert torch.equal(wrapped.rope(torch.cat((query, query), 2)), torch.cat((native_rotary, native_rotary), 2))
    seen = []
    hook = backbone.dit_blocks[0].register_forward_pre_hook(lambda mod, args: seen.append((args[0].shape, args[1].shape)))
    output = wrapped(x_t, time, context, condition, delta)
    output.mean().backward()
    hook.remove()
    assert seen == [((2, 512, 16), (2, 512, 16))] * 2
    assert output.shape == x_t.shape and output.isfinite().all()
    assert 0 < output.square().mean().sqrt() < 5
    assert wrapped.e_ctx.grad.abs().sum() > 0
    assert x_t.grad.abs().sum() > 0
    if mode == "unsteered":
        assert not hasattr(wrapped, "steer_x")
    else:
        width = 1 if mode == "mask_only" else 4
        assert wrapped.steer_x.in_features == wrapped.steer_c.in_features == width
        assert wrapped.steer_x.weight.grad.abs().sum() > 0
        assert wrapped.steer_c.weight.grad.abs().sum() > 0
    wrapped.eval()
    with torch.no_grad():
        zero = torch.zeros(2)
        identical = wrapped(x_t, zero, x_t, condition, delta)
        original = backbone.eval()(x_t, zero, condition)
        torch.testing.assert_close(identical, original, atol=2e-6, rtol=1e-5)
        if mode != "unsteered":
            wrapped.steer_x.weight.normal_()
            pos = wrapped(x_t, time, context, condition, delta)
            neg = wrapped(x_t, time, context, condition, -delta)
            assert torch.equal(pos, neg) == (mode == "mask_only")


class TinySteer(nn.Module):
    def __init__(self):
        super().__init__()
        self.shift = nn.Parameter(torch.ones(4))
        self.dictionary_calls = []

    def forward_from_text_embeds(self, images, text_hidden, text_attn_mask, *, return_dict, **kwargs):
        self.dictionary_calls.append(return_dict)
        source = images.flatten(2).transpose(1, 2)
        steered = source + self.shift
        if return_dict:
            return {"z0": source, "z1": steered, "delta_z": steered - source}
        return steered


class TinyEditor(SteerRAEv2Model):
    def text_hidden(self, instructions, device):
        return torch.zeros(len(instructions), 2, 8, device=device), torch.ones(len(instructions), 2, device=device)

    def query_condition(self, image_tokens, instructions):
        self.visual_input = image_tokens.detach().clone()
        return self.head_projector(image_tokens)


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, tokens):
        self.calls += 1
        assert tokens.dtype == torch.float32 and torch.count_nonzero(tokens[:, 0]) == 0
        return tokens[:, 1:, :3].transpose(1, 2).reshape(-1, 3, 16, 16).sigmoid()


def editor(mode):
    return TinyEditor(nn.Identity(), None, nn.Linear(4, 16), InContextLightningDiT(tiny_dit(), mode),
                      TinyDecoder(), steer=None if mode == "unsteered" else TinySteer(), time_ratio=2.)


@pytest.mark.parametrize("mode", MODES)
def test_ablation_condition_and_loss(mode):
    model = editor(mode)
    pixels = torch.randn(2, 4, 16, 16)
    source = pixels.flatten(2).transpose(1, 2)
    inputs = dict(src_images=None if mode == "unsteered" else pixels, z_src=source,
                  z_tgt=source + .1, instructions=["one", "two"],
                  bg_patch_mask=torch.ones(2, 256, dtype=torch.bool))
    expected = source + 1 if mode in ("anchored_steer", "vanilla_steer") else source
    torch.manual_seed(4)
    loss = model(**inputs, bg_reg_weight=1., p_txt_drop=0., p_both_drop=0.)
    assert loss.isfinite() and torch.equal(expected, model.visual_input)
    loss.backward()
    torch.manual_seed(4)
    plain = model(**inputs, bg_reg_weight=0., p_txt_drop=0., p_both_drop=0.)
    expected_anchor = 1. if mode in ("mask_only", "anchored_steer") else 0.
    assert (loss - plain).item() == pytest.approx(expected_anchor, abs=1e-5)
    if mode != "unsteered":
        assert model.steer.dictionary_calls == [False, False]
        raw, _, delta = model.conditions(pixels, None, inputs["instructions"])
        assert torch.equal(source, raw) and torch.allclose(delta, torch.ones_like(delta))
        assert model.steer.dictionary_calls[-1]


def test_rf_matches_pinned_transport():
    from scale_rae.model.diffusion_loss.diffusion.gaussian_diffusion import ModelMeanType, ScheduleType
    from scale_rae.model.diffusion_loss.diffusion.transport import RectifiedFlow
    flow = RectifiedFlow(size_ratio=.25, schedule=ScheduleType.LOGIT_NORMAL, pred_term=ModelMeanType.VELOCITY)
    clean = torch.randn(3, 4, 16, 16)
    noise = torch.randn_like(clean)
    times = torch.tensor([0., .37, 1.])
    noisy, target = rf_pair(clean, noise, times)
    native = flow.q_sample(clean, flow.get_alphas(times), flow.get_sigmas(times), noise)
    assert torch.equal(noisy, native)
    losses = flow.training_losses(lambda state, t: target, clean, t=times, model_kwargs={}, x_end=noise)
    assert torch.equal(losses["loss"], torch.zeros(3))
    torch.testing.assert_close(noise - target, clean)
    assert shift_time(torch.tensor(.5), 4.).item() == pytest.approx(.8)


def test_cfg_categories():
    condition = torch.randn(3, 256, 16)
    delta = torch.randn(3, 256, 4)
    context = torch.randn(3, 4, 16, 16)
    null = torch.randn(1, 1, 16)
    y_edit, steer, source = cfg_dropout(condition, delta, context, null, torch.tensor([.02, .08, .9]), .1, .05)
    torch.testing.assert_close(y_edit[:2], null.expand_as(y_edit[:2]))
    assert torch.equal(y_edit[2], condition[2]) and torch.equal(steer[2], delta[2])
    assert not torch.count_nonzero(steer[:2]) and not torch.count_nonzero(source[0])
    assert torch.equal(source[1:], context[1:])


def test_multimodal_query_order_and_padding():
    from transformers import AutoTokenizer
    from scale_rae.conversation import conv_templates
    from scale_rae.mm_utils import tokenizer_image_token
    from steer_rae_v2.unified_editor import MODEL_REV, snapshot

    tokenizer = AutoTokenizer.from_pretrained(snapshot(DEFAULT_ROOT, "nyu-visionx/Scale-RAE-Qwen1.5B_DiT2.4B",
                                                       MODEL_REV), use_fast=False, local_files_only=True)
    class Recorder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(len(tokenizer), 4)
            self.mm_projector = nn.Linear(4, 4)
            self.latent_queries = nn.Parameter(torch.randn(256, 4))

        def forward(self, inputs_embeds, attention_mask, **kwargs):
            self.embeddings = inputs_embeds
            self.mask = attention_mask
            return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))

    qwen = Recorder()
    projection = nn.Linear(4, 8)
    model = SteerRAEv2Model(qwen, tokenizer, projection, None, nn.Identity())
    tokens = torch.randn(2, 256, 4)
    instructions = ["Edit.", "Make the roof bright yellow."]
    result = model.query_condition(tokens, instructions)
    for index, instruction in enumerate(instructions):
        conv = conv_templates["qwen_2"].copy()
        conv.append_message(conv.roles[0], "<im_start><image><im_end>\n" + instruction)
        conv.append_message(conv.roles[1], None)
        ids = tokenizer_image_token(conv.get_prompt(), tokenizer)
        position = ids.index(-200)
        assert ids[position-1:position+2] == [151665, -200, 151666]
        expected = torch.cat((qwen.embed_tokens(torch.tensor(ids[:position])), qwen.mm_projector(tokens[index]),
                              qwen.embed_tokens(torch.tensor([*ids[position+1:], 151665])), qwen.latent_queries))
        torch.testing.assert_close(qwen.embeddings[index, qwen.mask[index]], expected)
        torch.testing.assert_close(result[index], projection(expected.cumsum(0)[-256:]))
    assert qwen.mask[0].sum() < qwen.mask[1].sum()


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_guided_sampling_integrates_backward_and_decodes_once(solver, monkeypatch):
    model = editor("anchored_steer").eval()
    source = torch.randn(1, 4, 16, 16)
    seen = []
    def velocity(noisy, time, context, condition, delta):
        cond = bool(torch.count_nonzero(delta))
        seen.append((time.item(), cond))
        assert torch.equal(context, source)
        return torch.zeros_like(noisy) + (2 if cond else 1) * torch.tensor([1., 2., 3., 4.])[None, :, None, None]
    monkeypatch.setattr(model, "velocity", velocity)
    seed = 719
    result = model.sample_edit(src_images=source, instructions=["edit"], steps=3, cfg=2., solver=solver,
                               generator=torch.Generator().manual_seed(seed))
    expected = torch.randn(source.shape, generator=torch.Generator().manual_seed(seed))
    expected -= 3 * torch.tensor([1., 2., 3., 4.])[None, :, None, None]
    expected = F.layer_norm(expected.flatten(2).transpose(1, 2), (4,), eps=1e-6)[:, :, :3]
    torch.testing.assert_close(result, expected.transpose(1, 2).reshape_as(result).sigmoid())
    assert model.decoder.calls == 1 and seen[0] == (1., True)
    assert len(seen) == 3 * (4 if solver == "heun" else 2)
    assert [cond for _, cond in seen] == [True, False] * (len(seen) // 2)


def test_trainable_checkpoint_roundtrip(tmp_path):
    model = editor("anchored_steer")
    state = extract_trainable_state_dict(model)
    assert state.keys() == {name for name, param in model.named_parameters() if param.requires_grad}
    checkpoint = tmp_path / "state.pt"
    atomic_save(checkpoint, state)
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.add_(10)
    with pytest.raises(ValueError):
        load_trainable_state_dict(model, {**state, "extra": torch.tensor(1)})
    load_trainable_state_dict(model, torch.load(checkpoint, weights_only=True))
    for name, actual in extract_trainable_state_dict(model).items():
        assert torch.equal(actual, state[name])


def test_preencoder_masks_and_saved_pixels(monkeypatch):
    def vision_stub(vision, batch):
        return batch.flatten(2)[:, :, :256].transpose(1, 2)
    monkeypatch.setattr("steer_rae_v2.preencode_latents.native_tokens", vision_stub)
    source = Image.new("RGB", (224, 224), (12, 40, 78))
    mask = Image.new("L", source.size)
    mask.putpixel((14, 14), 255)
    base = dict(source=source, target=source, instruction="edit", id="0", dataset="test")
    records = [dict(base, mask=mask), dict(base, mask=None)]
    first, second = encode_batch(None, records, "cpu", .1)
    assert first["z_src"].dtype == first["z_tgt"].dtype == torch.bfloat16
    assert first["bg_mask_16x16"].sum() == 255 and not first["bg_mask_16x16"][17]
    assert second["bg_mask_16x16"].all()
    assert Image.open(io.BytesIO(first["png"])).tobytes() == source.tobytes()


def test_parquet_exclusion_and_shard_roundtrip(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory = tmp_path / "data/magicbrush/data"
    directory.mkdir(parents=True)
    image = Image.new("RGB", (13, 17), (4, 80, 27))
    memory = io.BytesIO()
    image.save(memory, format="PNG")
    payload = {"bytes": memory.getvalue(), "path": "source.png"}
    path = directory / "test-00.parquet"
    pq.write_table(pa.Table.from_pylist([dict(source_image=payload, edited_img=payload, prompt="change")]), path)
    _, record = next(parquet_rows(path))
    assert record["instruction"] == "change" and record["mask"] is None
    pie = tmp_path / "data/pie_bench/annotation_images"
    pie.mkdir(parents=True)
    Image.new("RGB", (16, 16), "red").save(pie / "ref.png")
    exclusions = heldout_hashes(tmp_path)
    assert exclusions[image_hash(image)] == "magicbrush_test" and len(exclusions) == 2
    tokens = torch.randn(256, 4).bfloat16()
    row = dict(z_src=tokens, z_tgt=tokens, bg_mask_16x16=torch.ones(256, dtype=torch.bool),
               png=memory.getvalue(), instruction="change", source_dataset="magicbrush", row_id="one")
    entry = write_chunk(tmp_path, "chunk.pt", "train", [row, row])
    (tmp_path / "index.json").write_text(json.dumps({"shards": [entry]}))
    dataset = EditLatents(tmp_path)
    assert len(dataset) == 2 and dataset[1]["instructions"] == "change"
    assert torch.equal(dataset[0]["z_src"], tokens) and dataset[1]["src_images"].shape == (3, 224, 224)
    assert "src_images" not in EditLatents(tmp_path, include_pixels=False)[0]


def test_benchmark_metrics_and_merge(tmp_path):
    assert pie_mask([1, 2]).getbbox() == (1, 0, 3, 1)
    image = torch.rand(1, 3, 24, 24)
    region = torch.rand(1, 1, 24, 24) > .5
    assert masked_ssim(image, image, region.float()) == pytest.approx(1, abs=1e-6)
    Image.new("RGB", (4, 4), "red").save(tmp_path / "source.png")
    for index in range(2):
        record = dict(id=str(index), index=index, source="source.png", edited="source.png",
                      instruction="edit", metrics={"l1": index, "lpips": None})
        (tmp_path / f"shard-{index:03d}-of-002.json").write_text(json.dumps({"config": {}, "rows": [record]}))
    merge(tmp_path, 2, 2)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["mean"] == {"l1": .5, "lpips": None}
    assert (tmp_path / "summary.csv").is_file() and (tmp_path / "contact-000.jpg").is_file()
    with pytest.raises(ValueError, match="Missing"):
        merge(tmp_path, 3, 2)


def test_benchmark_scoring_branches():
    from transformers import ViTConfig, ViTModel
    from torchvision import transforms as transforms
    metric = Metrics.__new__(Metrics)
    metric.device = torch.device("cpu")
    metric.features = nn.Sequential(*[nn.Identity() for _ in range(12)])
    metric.weights = [torch.ones(1, 3, 1, 1) for _ in range(5)]
    metric.dino = ViTModel(ViTConfig(image_size=224, patch_size=32, num_hidden_layers=2, hidden_size=16,
                                     intermediate_size=32, num_attention_heads=2)).eval()
    metric.dino_input = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    metric.clip_img = lambda imgs: F.normalize(torch.stack([transforms.ToTensor()(img).mean((1, 2))
                                                            for img in imgs]), dim=-1)
    metric.clip_text = lambda texts: torch.eye(3)[:len(texts)]
    source = Image.new("RGB", (32, 32), "red")
    mask = Image.new("L", source.size)
    mask.paste(255, (7, 7, 16, 16))
    row = dict(source=source, target=source, mask=mask, distractor=mask, src_caption="red", tgt_caption="blue")
    edited = transforms.ToTensor()(source)[None]
    magic = metric.score("magicbrush_test", row, edited, None)
    assert magic["l1"] == magic["l2"] == magic["bg_target_lpips"] == 0 and magic["clip_i"] == 1
    assert magic["dino"] == pytest.approx(1., abs=1e-6)
    pie = metric.score("pie_228", row, edited, edited)
    assert pie["structure_distance"] == pytest.approx(0.) and pie["bg_recon_ssim"] == pytest.approx(1.)
    coco = metric.score("coco_32", row, edited, None)
    assert coco["distractor_source_lpips"] == 0 and coco["bg_source_lpips"] == 0


def test_trainer_accumulation_resume_and_validation(tmp_path, monkeypatch):
    from steer_rae_v2 import train_stage2_edit as trainer
    class Examples(torch.utils.data.Dataset):
        def __init__(self, *args, **kwargs):
            self.features = torch.linspace(-1, 1, 256 * 4).view(256, 4)
        def __len__(self):
            return 3
        def __getitem__(self, index):
            return dict(z_src=self.features + index * .1, z_tgt=self.features - index * .1,
                        bg_patch_mask=torch.ones(256, dtype=torch.bool), instructions="Edit",
                        src_images=torch.zeros(3, 16, 16))
    monkeypatch.setattr(trainer, "EditLatents", Examples)
    monkeypatch.setattr(trainer, "build_editor", lambda *args, **kwargs: editor("unsteered").eval())
    monkeypatch.setenv("WORLD_SIZE", "1")
    config = tmp_path / "settings.yaml"
    config.write_text(json.dumps(dict(steer_mode="unsteered", batch_size=1, grad_accum=2,
                                      gradient_checkpointing=True, lr=.001, steer_lr=.0002, max_steps=2,
                                      warmup_steps=1, val_interval=2, checkpoint_interval=1,
                                      val_examples=1, num_workers=0)))
    def run(directory, *extra):
        monkeypatch.setattr(sys, "argv", ["train", "--device", "cpu", "--config", str(config),
                                          "--output", str(directory), *extra])
        trainer.main()
        return torch.load(directory / "last.pt", weights_only=True)
    full = run(tmp_path / "full")
    directory = tmp_path / "resume"
    assert run(directory, "--max-steps", "1")["step"] == 1
    resumed = run(directory, "--resume", str(directory / "last.pt"))
    assert resumed["step"] == 2 and (directory / "val-0000002.png").is_file()
    for name, param in full["state_dict"].items():
        assert torch.equal(param, resumed["state_dict"][name])
