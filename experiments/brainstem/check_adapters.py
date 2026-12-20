"""Offline GitHub CI check with a random tiny Qwen, no pretrained assets."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from .language import attach, build_bank, train
from .world import ACTIONS, BEHAVIORS


def main():
    torch.manual_seed(42)
    tok = Tokenizer(WordLevel({"<pad>": 0, "<eos>": 1, "<unk>": 2}, unk_token="<unk>"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
        padding_side="left", chat_template="{{ messages[0]['content'] }}",
    )
    base = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=3, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, eos_token_id=1, pad_token_id=0,
    ))
    # Reproduce the T4 base dtype without requiring FP16 CPU kernels in CI.
    ids = torch.tensor([[2, 2, 2]])
    initial = base.half().float().eval()(ids).logits.detach()
    model = attach(base.half())
    for name, param in model.named_parameters():
        assert param.dtype == (torch.float32 if "lora_" in name else torch.float16), name
    model.float()
    losses = train(model, tokenizer, 1)
    assert len(losses) == 4
    assert all(torch.isfinite(torch.tensor(values)).all() for values in losses.values())
    with TemporaryDirectory() as folder:
        model.save_pretrained(folder)
        for name in BEHAVIORS:
            assert (Path(folder) / name / "adapter_model.safetensors").stat().st_size > 0
    bank = build_bank(model, tokenizer)
    assert len(bank["cases"][0]["A17"]["texts"]) == len(ACTIONS)
    assert not any(p.requires_grad for p in model.parameters())
    torch.testing.assert_close(initial, model(ids).logits)
    layer = model.get_base_model().model.layers[0].self_attn.q_proj
    x = torch.randn(1, 3, 32)
    bare = layer(x)
    model.base_model.set_adapter(["protect"])
    first = layer(x)
    model.base_model.set_adapter(["ack"])
    second = layer(x)
    model.base_model.set_adapter(["protect", "ack"])
    assert not torch.equal(first, bare) and not torch.equal(second, bare)
    torch.testing.assert_close(layer(x), first + second - bare)
    print("Tiny Qwen: SFT, frozen base, additive LoRA, generation and feature cache passed")


if __name__ == "__main__":
    main()
