#!/usr/bin/env python3
"""Generate fn/model/placement_q4_35b.{inc,cpp} for Qwen4-35B-A3B UD-Q4_K_XL + standalone Q8_0 MTP."""

import json
import os
import sys

FORMATS = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q2_0": (64, 18), "IQ4_NL": (32, 18),
    "IQ4_XS": (256, 136), "IQ3_S": (256, 110), "IQ3_XXS": (256, 98), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74),
    "IQ2_S": (256, 82), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210), "Q5_1": (32, 24),
}

D = 2048
OWN = 1024
STREAMS = 4
N_LAYER = 40
N_EXPERT = 256
N_FF_CARD = 256
N_SUB = D // 32        # 64
GU_THREADS = 8 * N_SUB # 512
N_GROUP = N_FF_CARD // 32  # 8
N_ITEM_K = N_FF_CARD // 64 # 4
QSA_LAYERS = [l for l in range(N_LAYER) if l % 4 == 3]

GU_BLOCK_BYTES = {
    "IQ2_XXS": 66, "IQ2_XS": 74, "IQ2_S": 82, "IQ3_XXS": 98, "IQ3_S": 110,
    "Q8_0": 272, "Q2_0": 72, "Q4_K": 148, "Q5_K": 180,
}
DN_ITEM_BYTES = {
    "Q2_0": 1 * 16 + 2,
    "IQ4_NL": 2 * 16 + 4,
    "Q8_0": 4 * 16 + 4,
    "Q5_1": 2 * 16 + 16,
    "Q5_K": 2 * 16 + 16,
    "Q6_K": 3 * 16 + 8,
}

def gate_up_bytes(fmt):
    return GU_THREADS * GU_BLOCK_BYTES[fmt] * N_GROUP

def down_bytes(fmt):
    return N_ITEM_K * D * DN_ITEM_BYTES[fmt]

def streams(r):
    return [(s * D + r * OWN, OWN) for s in range(STREAMS)]

def half(n, r):
    return [(r * (n // 2), n // 2)]

def gdn_qkv_rows(r):
    # Q: 16 heads * 128 = 2048 -> 8*128 = 1024/card
    # K: 16 heads * 128 = 2048 -> 8*128 = 1024/card
    # V: 32 heads * 128 = 4096 -> m=0,1: heads 16m + 8r .. +7
    return [(r * 1024, 1024), (2048 + r * 1024, 1024)] + [(4096 + (16 * m + 8 * r) * 128, 1024) for m in range(2)]

def gdn_v_rows(r, width=128):
    return [((16 * m + 8 * r) * width, 8 * width) for m in range(2)]

def full(n):
    return [(0, n)]

def rule(name, ne, r):
    ne0, ne1 = ne[0], ne[1]
    if name.startswith("blk."):
        layer = int(name.split(".")[1])
        key = name.split(".", 2)[2]
    else:
        layer, key = None, name
    draft = layer == N_LAYER

    def whole_on(owner):
        return (full(ne1), full(ne0), "gguf") if r == owner else (None, None, "gguf")

    if key == "output.weight":
        return half(ne1, r), full(ne0), "gguf"
    if key == "token_embd.weight":
        return full(ne1), half(ne0, r), "gguf"
    if key == "output_hc_down.weight":
        return full(ne1), streams(r), "hc_down"
    if key == "output_hc_norm.weight":
        return full(ne1), streams(r), "gguf"
    if key == "output_hc_up.weight":
        return streams(r), full(ne0), "hc_up"
    if key == "per_layer_token_embd.weight":
        return None, None, "host"

    if key in ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"):
        return full(ne1), full(ne0), "gguf"
    if key.startswith("indexer."):
        return whole_on(0 if draft else QSA_LAYERS.index(layer) % 2)
    if key in ("ssm_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight"):
        return full(ne1), full(ne0), "gguf"

    if key == "ffn_gate_exps.weight":
        return half(ne1, r), full(ne0), "ex1_gate"
    if key == "ffn_up_exps.weight":
        return half(ne1, r), full(ne0), "ex1_up"
    if key == "ffn_down_exps.weight":
        return full(ne1), half(ne0, r), "ex1_down"
    if key in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight"):
        return half(ne1, r), full(ne0), "gguf"
    if key == "ffn_down_shexp.weight":
        return full(ne1), half(ne0, r), "gguf"

    if key in ("hc_attn_down.weight", "hc_ffn_down.weight", "nextn.hc_head_down.weight"):
        return full(ne1), streams(r), "hc_down"
    if key in ("hc_attn_inject.weight", "hc_ffn_inject.weight"):
        return full(ne1), streams(r), "hc_inject"
    if key in ("hc_attn_up.weight", "hc_ffn_up.weight", "nextn.hc_head_up.weight"):
        return streams(r), full(ne0), "hc_up"
    if key in ("hc_attn_norm.weight", "hc_ffn_norm.weight", "nextn.hc_head_norm.weight", "nextn.hnorm.weight"):
        return full(ne1), streams(r), "gguf"

    if key == "attn_qkv.weight":
        return gdn_qkv_rows(r), full(ne0), "gguf"
    if key == "attn_gate.weight":
        return gdn_v_rows(r), full(ne0), "gguf"
    if key in ("ssm_alpha.weight", "ssm_beta.weight"):
        return gdn_v_rows(r, 1), full(ne0), "gguf"
    if key in ("ssm_a", "ssm_dt.bias"):
        return full(ne1), gdn_v_rows(r, 1), "gguf"
    if key == "ssm_conv1d.weight":
        return gdn_qkv_rows(r), full(ne0), "gguf"
    if key == "ssm_out.weight":
        return full(ne1), gdn_v_rows(r), "gguf"

    if key in ("attn_q.weight", "attn_k.weight", "attn_v.weight"):
        return half(ne1, r), full(ne0), "gguf"
    if key == "attn_output.weight":
        return full(ne1), half(ne0, r), "gguf"

    if key in ("ple_key.weight", "ple_conv1d.weight"):
        return streams(r), full(ne0), "gguf"
    if key == "ple_value.weight":
        return half(ne1, r), full(ne0), "gguf"
    if key in ("ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"):
        return full(ne1), streams(r), "gguf"

    if key == "nextn.eh_proj.weight":
        return half(ne1, r), full(ne0), "gguf"
    if key == "nextn.enorm.weight":
        return full(ne1), half(ne0, r), "gguf"

    raise SystemExit(f"no rule for {name}")

def role_of(name):
    if not name.startswith("blk."):
        if name == "output.weight": return ("global:VLog", "VLog", -1)
        if name in ("output_hc_down.weight", "output_hc_norm.weight"): return ("global:HeadHCDown", "HeadHCDown", -1)
        if name == "output_hc_up.weight": return ("global:HeadHCUp", "HeadHCUp", -1)
        if name == "token_embd.weight": return ("global:Embedding", "Embedding", -1)
        if name == "per_layer_token_embd.weight": return ("global:HostPLE", "HostPLE", -1)
        raise SystemExit(f"unknown global {name}")
    l = int(name.split(".")[1])
    k = name.split(".", 2)[2]
    pre = f"L{l:02d}:"
    if k in ("attn_qkv.weight", "attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_conv1d.weight", "ssm_a", "ssm_dt.bias"):
        return (pre + "GProj", "GProj", l)
    if k == "ssm_norm.weight": return (pre + "GRec", "GRec", l)
    if k == "ssm_out.weight": return (pre + "GOut", "GOut", l)
    if k in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q_norm.weight", "attn_k_norm.weight"):
        return (pre + "QBuild", "QBuild", l)
    if k == "attn_output.weight": return (pre + "QOut", "QOut", l)
    if k.startswith("indexer."): return (pre + "QIndexBuild", "QIndexBuild", l)
    if k in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"): return (pre + "FRunRouted", "FRunRouted", l)
    if k in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"): return (pre + "FRunShared", "FRunShared", l)
    if k in ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"): return (pre + "FRoute", "FRoute", l)
    if k in ("hc_attn_down.weight", "hc_attn_inject.weight", "hc_attn_norm.weight"): return (pre + "AttentionHCDown", "AttentionHCDown", l)
    if k == "hc_attn_up.weight": return (pre + "AttentionHCUp", "AttentionHCUp", l)
    if k in ("hc_ffn_down.weight", "hc_ffn_inject.weight", "hc_ffn_norm.weight"): return (pre + "ExpertHCDown", "ExpertHCDown", l)
    if k == "hc_ffn_up.weight": return (pre + "ExpertHCUp", "ExpertHCUp", l)
    if k in ("ple_conv1d.weight", "ple_norm_conv.weight"): return (pre + "EReady", "EReady", l)
    if k in ("ple_key.weight", "ple_value.weight", "ple_norm_key.weight", "ple_norm_query.weight"): return (pre + "EPle", "EPle", l)
    if k in ("nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight"): return (pre + "DIn", "DIn", l)
    if k in ("nextn.hc_head_down.weight", "nextn.hc_head_norm.weight"): return (pre + "HeadHCDown", "HeadHCDown", l)
    if k == "nextn.hc_head_up.weight": return (pre + "HeadHCUp", "HeadHCUp", l)
    raise SystemExit(f"unknown blk tensor {name}")

def expand_fused(raw_tensors):
    """Expand fused Qwen4-35B GGUF tensors into FNFL logical tensors (loader aliases them at open)."""
    out = []
    for t in raw_tensors:
        n, ty, sh = t["name"], t["type"], t["shape"]
        # Target routers stored F32 (BF16-exact) are narrowed to BF16 by loader::resolve_format; keep target placed BF16
        # (Draft blk.40 routers stay F32, as DR1 expects)
        if n.startswith("blk."):
            l = int(n.split(".")[1])
            k = n.split(".", 2)[2]
            if k in ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight") and l < N_LAYER and ty == "F32":
                out.append({"name": n, "format": "BF16", "shape": sh})
                continue
            if k == "hc_attn_down_inject.weight":
                out.append({"name": f"blk.{l}.hc_attn_down.weight", "format": ty, "shape": [sh[0], 256]})
                out.append({"name": f"blk.{l}.hc_attn_inject.weight", "format": ty, "shape": [sh[0], 4]})
                continue
            if k == "hc_ffn_down_inject.weight":
                out.append({"name": f"blk.{l}.hc_ffn_down.weight", "format": ty, "shape": [sh[0], 256]})
                out.append({"name": f"blk.{l}.hc_ffn_inject.weight", "format": ty, "shape": [sh[0], 4]})
                continue
            if k == "attn_qkv_gate.weight":
                out.append({"name": f"blk.{l}.attn_qkv.weight", "format": ty, "shape": [sh[0], 8192]})
                out.append({"name": f"blk.{l}.attn_gate.weight", "format": ty, "shape": [sh[0], 4096]})
                continue
            if k == "ssm_beta_alpha.weight":
                out.append({"name": f"blk.{l}.ssm_beta.weight", "format": ty, "shape": [sh[0], 32]})
                out.append({"name": f"blk.{l}.ssm_alpha.weight", "format": ty, "shape": [sh[0], 32]})
                continue
        out.append({"name": n, "format": ty, "shape": sh})
    return out

def main():
    inv_path = sys.argv[1]
    out_dir = sys.argv[2]
    inv = json.load(open(inv_path))
    # Target from Shard1+Shard2 (exclude blk.40), Draft blk.40 from standalone Q8_0 MTP
    raw = [t for t in inv["shard1_2"] if not t["name"].startswith(f"blk.{N_LAYER}.")]
    raw += [t for t in inv["mtp_standalone"] if t["name"].startswith(f"blk.{N_LAYER}.")]
    logical = expand_fused(raw)

    # Group into components in stable order
    comps = {}
    comp_order = []
    for t in logical:
        ck, role, layer = role_of(t["name"])
        if ck not in comps:
            comps[ck] = {"key": ck, "role": role, "layer": layer, "tensors": []}
            comp_order.append(ck)
        comps[ck]["tensors"].append(t)

    comp_list = []
    placed = []
    for ck in comp_order:
        c = comps[ck]
        ci = len(comp_list)
        csum = [0, 0]
        for t in c["tensors"]:
            ne = list(t["shape"]) + [1] * (3 - len(t["shape"]))
            blk, tsz = FORMATS[t["format"]]
            assert ne[0] % blk == 0, f"{t}"
            stored = (ne[0] // blk) * tsz * ne[1] * ne[2]
            per_card = []
            lay = None
            for r in (0, 1):
                rows, cols, lay_r = rule(t["name"], ne, r)
                lay = lay_r if lay is None else lay
                assert lay == lay_r
                if rows is None:
                    b = 0
                elif lay in ("ex1_gate", "ex1_up"):
                    b = N_EXPERT * (gate_up_bytes(t["format"]) // 2)
                elif lay == "ex1_down":
                    b = N_EXPERT * down_bytes(t["format"])
                else:
                    n_rows = sum(cnt for _, cnt in rows) * ne[2]
                    n_cols = sum(cnt for _, cnt in cols)
                    assert n_cols % blk == 0, f"{t}"
                    b = n_rows * (n_cols // blk) * tsz
                csum[r] += b
                per_card.append((rows, cols, b))
            placed.append({"name": t["name"], "comp": ci, "format": t["format"], "ne": ne, "stored": stored, "lay": lay, "cards": per_card})
        comp_list.append((c["key"], c["role"], c["layer"], csum))

    totals = [sum(p["cards"][r][2] for p in placed) for r in (0, 1)]

    region_of = {}
    regions = []
    for i, p in enumerate(placed):
        if p["lay"] in ("hc_inject", "ex1_up", "host"):
            continue
        region_of[i] = len(regions)
        regions.append(p["lay"])
    for i, p in enumerate(placed):
        if p["lay"] == "hc_inject":
            mate = p["name"].replace("_inject", "_down")
        elif p["lay"] == "ex1_up":
            mate = p["name"].replace("ffn_up_exps", "ffn_gate_exps")
        else:
            continue
        j = next(k for k, q in enumerate(placed) if q["name"] == mate)
        region_of[i] = region_of[j]

    ranges = []
    def add_ranges(rs):
        if rs is None:
            return -1, 0
        f = len(ranges)
        ranges.extend(rs)
        return f, len(rs)

    rows_out = []
    for i, p in enumerate(placed):
        cards = []
        for r in (0, 1):
            rows, cols, b = p["cards"][r]
            rf, rc = add_ranges(rows)
            cf, cc = add_ranges(cols)
            cards.append((rf, rc, cf, cc, b))
        rows_out.append((p, region_of.get(i, -1), cards))

    inc = [
        "// GENERATED by fn/tools/gen_placement_q4_35b.py; do not edit.",
        f"constexpr int32_t n_tensors = {len(rows_out)};",
        f"constexpr int32_t n_components = {len(comp_list)};",
        f"constexpr int32_t n_regions = {len(regions)};",
        f"constexpr int32_t n_ranges = {len(ranges)};",
        f"constexpr int64_t weight_card_bytes[2] = {{{totals[0]}, {totals[1]}}};",
        "",
    ]

    cpp = [
        "// GENERATED by fn/tools/gen_placement_q4_35b.py; do not edit.",
        "",
        "#include \"fn/model/placement.h\"",
        "",
        "namespace fn::model {",
        "",
        "const tensor_place tensors[n_tensors] = {",
    ]
    for p, reg, cards in rows_out:
        blk, tsz = FORMATS[p["format"]]
        cs = ", ".join(f"{{{a}, {b}, {cf}, {cc}, {by}}}" for a, b, cf, cc, by in cards)
        cpp.append(f"    {{\"{p["name"]}\", {p["comp"]}, \"{p["format"]}\", {blk}, {tsz}, {{{p["ne"][0]}, {p["ne"][1]}, {p["ne"][2]}}}, {p["stored"]},")
        cpp.append(f"     layout::{p["lay"]}, {reg}, {{{cs}}}}},")
    cpp.append("};")
    cpp.append("")
    cpp.append("const component components[n_components] = {")
    for key, role, layer, cb in comp_list:
        cpp.append(f"    {{\"{key}\", \"{role}\", {layer}, {{{cb[0]}, {cb[1]}}}}},")
    cpp.append("};")
    cpp.append("")
    cpp.append("const range ranges[n_ranges] = {")
    line = "   "
    for a, b in ranges:
        item = f" {{{a}, {b}}},"
        if len(line) + len(item) > 116:
            cpp.append(line)
            line = "   "
        line += item
    if line.strip():
        cpp.append(line)
    cpp.append("};")
    cpp.append("")
    cpp.append("} // namespace fn::model")
    cpp.append("")

    with open(os.path.join(out_dir, "placement_q4_35b.inc"), "w") as f:
        f.write("\n".join(inc))
    with open(os.path.join(out_dir, "placement_q4_35b.cpp"), "w") as f:
        f.write("\n".join(cpp))

    print(f"gen_placement_q4_35b: PASS: {len(rows_out)} tensors, {len(comp_list)} components, {len(regions)} regions, {len(ranges)} ranges; "
          f"card bytes {totals[0]/2**30:.3f} / {totals[1]/2**30:.3f} GiB")

if __name__ == "__main__":
    main()
