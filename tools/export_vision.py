"""Export the frozen DINOv2-small image encoder to the arcsound vision format (arcsound_vision.safetensors).

  python tools/export_vision.py --out <dir> [--model facebook/dinov2-small] [--dtype f16|f32]

The audio-visual Arc Sound model reads one 384-d DINOv2-small embedding (the Hugging Face pooler_output: final
LayerNorm of the CLS token) per video frame at 5 fps. Frames are fixed at 280 x 154 pixels (20 x 11 patches of 14 px),
so the position embeddings are interpolated once here, with the model's own interpolate_pos_encoding, and stored for
that grid; the C runtime then needs no image resampling of its own.

Tensor names (all row-major; linear weights are (out, in) like torch):
  vis.patch.w (384, 588)   patch embedding, input order (channel, row, col) of a 14 x 14 patch; vis.patch.b (384,)
  vis.cls (384,)           CLS token;  vis.pos (221, 384) position embeddings for [CLS, 11 x 20 patches row-major]
  vis.{i}.n1.w/b, vis.{i}.qkv.w (1152, 384) / .b (1152,) [q; k; v], vis.{i}.o.w/b, vis.{i}.ls1 (384,),
  vis.{i}.n2.w/b, vis.{i}.up.w (1536, 384) / .b, vis.{i}.down.w (384, 1536) / .b, vis.{i}.ls2 (384,)   i = 0..11
  vis.norm.w/b             final LayerNorm (applied to the CLS token only)
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

W, H, P = 280, 154, 14
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="facebook/dinov2-small"); ap.add_argument("--dtype", default="f16", choices=["f16", "f32"])
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import transformers
    from transformers import AutoModel
    m = AutoModel.from_pretrained(a.model, torch_dtype=torch.float32).eval(); c = m.config
    assert c.hidden_act == "gelu" and not c.use_swiglu_ffn and c.patch_size == P and c.qkv_bias
    assert not getattr(c, "num_register_tokens", 0), "register tokens are not supported"
    sd = {k: v.float() for k, v in m.state_dict().items()}; D = c.hidden_size
    with torch.no_grad():   # the model's own interpolation for the fixed 154 x 280 grid
        emb = torch.zeros(1, 1 + (H // P) * (W // P), D)
        pos = m.embeddings.interpolate_pos_encoding(emb, H, W)[0].float()
    T = {"vis.patch.w": sd["embeddings.patch_embeddings.projection.weight"].reshape(D, -1),
         "vis.patch.b": sd["embeddings.patch_embeddings.projection.bias"],
         "vis.cls": sd["embeddings.cls_token"].reshape(D), "vis.pos": pos,
         "vis.norm.w": sd["layernorm.weight"], "vis.norm.b": sd["layernorm.bias"]}
    for i in range(c.num_hidden_layers):
        p, q = f"encoder.layer.{i}.", f"vis.{i}."
        at = p + "attention."
        if at + "q_proj.weight" in sd:
            names = [at + x for x in ("q_proj", "k_proj", "v_proj")]; o = at + "o_proj"
        else:   # older transformers naming
            names = [at + "attention." + x for x in ("query", "key", "value")]; o = at + "output.dense"
        T[q + "qkv.w"] = torch.cat([sd[n + ".weight"] for n in names]); T[q + "qkv.b"] = torch.cat([sd[n + ".bias"] for n in names])
        T[q + "o.w"], T[q + "o.b"] = sd[o + ".weight"], sd[o + ".bias"]
        T[q + "n1.w"], T[q + "n1.b"] = sd[p + "norm1.weight"], sd[p + "norm1.bias"]
        T[q + "n2.w"], T[q + "n2.b"] = sd[p + "norm2.weight"], sd[p + "norm2.bias"]
        T[q + "ls1"], T[q + "ls2"] = sd[p + "layer_scale1.lambda1"], sd[p + "layer_scale2.lambda1"]
        T[q + "up.w"], T[q + "up.b"] = sd[p + "mlp.fc1.weight"], sd[p + "mlp.fc1.bias"]
        T[q + "down.w"], T[q + "down.b"] = sd[p + "mlp.fc2.weight"], sd[p + "mlp.fc2.bias"]
    dt = torch.float16 if a.dtype == "f16" else torch.float32
    T = {k: v.contiguous().to(dt) for k, v in T.items()}
    meta = dict(format="arcsound-vision", version="1", source=a.model, width=W, height=H, patch=P, dim=D,
                layers=c.num_hidden_layers, heads=c.num_attention_heads, mlp=int(D * c.mlp_ratio),
                ln_eps=c.layer_norm_eps, mean=MEAN, std=STD)
    f = out / "arcsound_vision.safetensors"
    save_file(T, str(f), metadata={k: json.dumps(v) if not isinstance(v, str) else v for k, v in meta.items()})
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    print(f"{len(T)} tensors, {sum(v.numel() for v in T.values()) / 1e6:.2f} M values, {f.stat().st_size / 1e6:.1f} MB "
          f"-> {f}\nsha256 {h}\ntransformers {transformers.__version__}")


if __name__ == "__main__":
    main()
