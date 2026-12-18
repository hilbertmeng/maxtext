"""XL V5, CP35635, fixed-boundary slot and head interventions at the first clipped update.
The branch is diagnostic only. Use float32 adjoints, explicit BF16 forward barriers.
No training state writes. All identifiers and positions are zero based.
"""

import argparse, json, os
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j
from jax import lax
from functools import partial

T = 1212
IDS = (1291, 1751, 301, 51)
KEYS = "QKVO"
BASE = "gs://newproject-1-llm_base_models_us-central1/log/diagnostics/xlprop-v5-a35650-20261109/"
CACHE = BASE + "tensor-onset/t1v-n-efa3d921-w-1/"
CP = BASE + "ASpikeReplayTail35599/checkpoints/35635/items/"


def bf(x):
    return x + lax.stop_gradient(x.astype(j.bfloat16).astype(j.float32) - x)


def norm(x, axis=-1, eps=1e-6):
    return x * lax.rsqrt(j.mean(x * x, axis, keepdims=True) + eps)


def lin(p, x, k, raw=False):
    w = p[k + ".kernel"].reshape(x.shape[-1], -1)
    y = x @ w
    return y if raw else bf(y)


def rms(p, x, k):
    return bf(bf(norm(x)) * bf(1 + p[k + "_self_attention_layer_norm.scale"]))


def gelu(x):
    return bf(jax.nn.gelu(x))


def writer(p, x, data, addr, gate, bias):
    a = lin(p, gelu(lin(p, x, addr + "_down")), addr + "_up")
    a = bf(norm(bf(a.reshape(-1, 20, 40) + p[addr + "_up.bias"])))
    g = bf(lin(p, x, gate) + p[bias].reshape(20))
    u = bf(jax.nn.sigmoid(g)[..., None] * data)
    return a, u


def outer(a, u):
    return j.einsum("thi,thd->tid", a, u)


def seed(p, x):
    val = bf(lin(p, x, "W_emb_u").reshape(-1, 20, 96) / 0.00203054060713255)
    a, u = writer(p, x, val, "W_emb_v", "W_emb_g", "emb_gw_b0")
    return bf(outer(a, u)), a, u


def rope(x):
    a, b = j.split(x.reshape(-1, 20, 24), 2, -1)
    ang = j.arange(len(x), dtype=j.float32)[:, None, None] / (10000 ** (j.arange(12, dtype=j.float32) / 12))
    c, s = bf(j.cos(ang)), bf(j.sin(ang))
    return bf(j.concatenate([bf(a * c) - bf(b * s), bf(b * c) + bf(a * s)], -1))


def ports(p, x, m):
    z = rms(p, x, "pre")
    sh = bf(jax.nn.sigmoid(lin(p, z, "M_shift_gate") + p["M_shift_gate_b0"])).at[0].set(0)
    mixed = m + sh[..., None] * (j.roll(m, 1, 0) - m)
    mn = bf(norm(mixed, (-2, -1)))
    hidden = gelu(lin(p, z, "full_m_read_down"))
    keys = []
    for a in "qkvo":
        name = "W_R" if a == "o" else "W_l" + a
        addr = bf(
            lin(p, hidden, name + ("_up" if a == "o" else "_c8_up"), True).reshape(-1, 20, 40)
            + p["general_" + ("vo" if a == "o" else a) + "_pre_bias"].reshape(20, 40)
        )
        gate = jax.nn.sigmoid(bf(lin(p, z, name + "_gate") + p[name + "_gate_b0"].reshape(20)))
        sg = "general_" + a + "_static_gate"
        g = bf(bf(1.1 * bf(jax.nn.sigmoid(bf(lin(p, z, sg) + p[sg + "_bias"])))) / 0.99)
        scale = p["common_" + ("qk" if a in "qk" else "vo") + "_read_scale"]
        static = bf(p["static_" + a + "_key"].T * bf(scale))
        keys.append(bf(norm(addr, -1, 1e-4) * (0.1 * gate * scale)[..., None] + g[..., None] * static))
    return z, mixed, mn, sh, j.stack(keys, 1)


def heads(p, z, mn, key, mask, delta):
    # mask[arm, head, slot] zeros only the specified access. delta is a
    # fixed edge subtraction, leaving all non-selected sources intact.
    if isinstance(delta, tuple):
        amount, selector = delta
        delta = amount[:, None, None, :] * selector[None, :, :, None]
    values = j.einsum("trhs,tsd->trhd", key * (1 - mask), mn) - delta
    q, k, v, o = [values[:, i] for i in range(4)]
    q = bf(j.concatenate([q, rope(lin(p, z, "query"))], -1) / 96**0.5)
    k = bf(j.concatenate([k, rope(lin(p, z, "key"))], -1))
    return q, k, bf(v), bf(o)


def attention(q, k, v):
    n = len(k)
    scores = j.einsum("qhd,khd->hqk", q, k)
    index = j.arange(n - len(q), n)
    valid = index[:, None] > j.arange(n)
    w = jax.nn.softmax(j.where(valid[None], scores, -1e9), -1) * (index > 0)[None, :, None]
    return bf(j.einsum("hqk,khd->qhd", w, v)), w


def finish(p, x, m, z, o, ctx, patch=0):
    head = bf(o + ctx)
    att = bf(head.reshape(-1, 1920) @ p["out.kernel"].reshape(1920, 1920))
    r = bf(x + att + patch)
    h = rms(p, r, "post")

    def ffn(name):
        gate = lin(p, h, name + ".wi_0")
        u = lin(p, h, name + ".wi_1")
        return lin(p, bf(bf(jax.nn.silu(gate)) * u), name + ".wo"), gate

    f, g = ffn("mlp")
    a, u = writer(p, z, norm(head), "P_loc", "W_gw", "gw_b0")
    b, v = writer(
        p, h, ffn("memory_mlp")[0].reshape(-1, 20, 96), "mlp_address", "mlp_write_gate", "mlp_write_gate_bias"
    )
    return (
        bf(r + f),
        bf(m + outer(a, u) + outer(b, v)),
        g[:, j.array(IDS)],
        j.concatenate([a, b], 1),
        j.concatenate([u, v], 1),
    )


def step(p, x, m, mask=0, delta=0, last=False, patch=0):
    z, mix, mn, sh, key = ports(p, x, m)
    q, k, v, o = heads(p, z, mn, key, mask, delta)
    sl = slice(-1, None) if last else slice(None)
    ctx, w = attention(q[sl], k, v)
    y, mo, g, a, u = finish(p, x[sl], m[sl], z[sl], o[sl], ctx, patch)
    return y, mo, g, a, u, (mix, mn, sh, key, w[:, -1], o[-1], ctx[-1])


def read_bound(root):
    def read(l, k):
        return np.load(root / f"{l}-{k}.npy", mmap_mode="r")[:, 0, :T].copy()

    x, m, gx, gm = [
        np.stack([read(l, d + "-state-" + k) for l in (5, 6, 7)])
        for d in ("forward", "backward")
        for k in ("residual", "M")
    ]
    for a in (x, m, gx, gm):
        assert np.array_equal(a[1:, 0], a[:-1, 1])
    return x, m, gx, gm


def err(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def local_params(root):
    return {
        f.stem.removeprefix("self_attention."): np.moveaxis(np.load(f), 1, 0)
        for f in root.glob("*.npy")
        if "-state-" not in f.name
    }


def rounded(p):
    return {
        k: (
            j.asarray(v, dtype=j.float32)
            if "common_" in k or "M_shift_gate_b0" in k
            else j.asarray(v, dtype=j.bfloat16).astype(j.float32)
        )
        for k, v in p.items()
    }


def measure(p, x, m, gx, gm, offset, mask, delta):
    # Propagate a changed target state; hold each later prefix and the
    # terminal residual and M cotangents at the native operating point.
    def chain(xx, mm):
        def body(carry, items):
            xi, mi = carry
            pi, xf, mf, anchor, ma, de = items
            y, mo, g, *_ = step(
                pi, xf.at[-1].set(xi), mf.at[-1].set(mi), ma, de, True, anchor[2] if len(anchor) > 2 else 0
            )
            state = (y[0] + anchor[0], mo[0] + anchor[1])
            return state, (g[0], y[0], mo[0])

        (y, mo), aux = lax.scan(body, (xx, mm), (p, x[:, 0], m[:, 0], offset, mask, delta))
        return (y * gx).sum() + (mo * gm).sum(), aux

    (_, aux), (dx, dm) = jax.value_and_grad(chain, (0, 1), has_aux=True)(x[0, 0, -1], m[0, 0, -1])
    return aux, dx, dm


def control(p, states):
    x, m, gx, gm = states
    zeros = j.zeros((3, 4, 20, 40))
    delta = j.zeros((3, 1, 4, 20, 96))
    offset = (j.zeros((3, 1920)), j.zeros((3, 40, 96)))
    args = (p, j.asarray(x), j.asarray(m), j.asarray(gx[-1, 1, -1]), j.asarray(gm[-1, 1, -1]))

    def one(pi, xx, mm, go, ho):
        def fn(a, b):
            y, mo, g, *_ = step(pi, xx.at[-1].set(a), mm.at[-1].set(b), last=True)
            return j.sum(y[0] * go) + j.sum(mo[0] * ho), (y[0], mo[0], g[0])

        (_, aux), (dx, dm) = jax.value_and_grad(fn, (0, 1), has_aux=True)(xx[-1], mm[-1])
        return *aux, dx, dm

    y, mo, g, dx, dm = map(
        np.asarray, jax.jit(jax.vmap(one))(p, x[:, 0], m[:, 0], gx[:, 1, -1], gm[:, 1, -1])
    )
    errors = [
        [
            err(a[i], b[i])
            for a, b in [(y, x[:, 1, -1]), (mo, m[:, 1, -1]), (dx, gx[:, 0, -1]), (dm, gm[:, 0, -1])]
        ]
        for i in range(3)
    ]
    print("LOCAL", errors, "GATES", g[1], flush=True)
    offset = (j.asarray(x[:, 1, -1] - y), j.asarray(m[:, 1, -1] - mo))
    f = jax.jit(measure)
    (gg, yy, mm), dd, hh = jax.device_get(f(*args, offset, zeros, delta))
    check = dict(
        errors=errors,
        gates=gg[1].tolist(),
        gain=float(np.linalg.norm(dd) / np.linalg.norm(gx[-1, 1, -1])),
        residual_error=err(dd, gx[0, 0, -1]),
        memory_error=err(hh, gm[0, 0, -1]),
        anchor_error=err(yy, y),
    )
    print("FIRST_STEP", check, flush=True)
    assert max(np.ravel(errors)) < 0.05 and check["residual_error"] < 0.04 and check["memory_error"] < 0.06
    return check, (*args, offset)


def masks():
    zero = np.zeros((3, 4, 20, 40), np.float32)
    yield "ctrl", zero
    for l in range(3):
        for s in range(40):
            a = zero.copy()
            a[l, :, :, s] = 1
            yield f"L{l+5}/all/s{s}", a
        for r in range(4):
            a = zero.copy()
            a[l, r] = 1
            yield f"L{l+5}/{KEYS[r]}/all", a


def metrics(p, x, m, gx, gm, offset, mask, delta):
    (g, y, mo), dx, dm = measure(p, x, m, gx, gm, offset, mask, delta)
    return j.stack(
        [g[1].mean(), j.linalg.norm(dx) / j.linalg.norm(gx), j.linalg.norm(dm) / j.linalg.norm(gx)]
    )


def screen(args, folder, limit=10000):
    f = jax.jit(metrics)
    zero = j.zeros((3, 1, 4, 20, 96))
    results = {}
    for i, (name, mask) in enumerate(masks()):
        if i >= limit:
            break
        results[name] = np.asarray(f(*args, mask, zero)).tolist()
        if i % 10 == 0:
            print(i, name, results[name], flush=True)
        if i % 20 == 0:
            (folder / "screen.json").write_text(json.dumps(results, indent=1))
    (folder / "screen.json").write_text(json.dumps(results, indent=1))
    return results


def restore(root):
    import tensorstore as ts
    from concurrent.futures import ThreadPoolExecutor

    bucket, path = CP[5:].split("/", 1)
    base = {"driver": "gcs", "bucket": bucket, "path": path}
    store = ts.KvStore.open(base).result()
    meta = json.loads(store.read("_METADATA").result().value)

    def get(k):
        return ts.open(
            {"driver": "zarr3", "kvstore": {"driver": "ocdbt", "base": base, "path": k}}, open=True
        ).result()

    assert int(get("step").read().result()) == 35636
    keys = [".".join(z["key"] for z in e["key_metadata"]) for e in meta["tree_metadata"].values()]
    block = "params.params.decoder.layers.block."
    emb = "params.params.decoder.embedding_bam_write."
    toks = "params.params.token_embedder.embedding"
    names = [k for k in keys if k.startswith((block, emb)) or k == toks]

    def array(k):
        f = root / (k + ".npy")
        if not f.exists():
            a = get(k)
            if k.startswith(block):
                a = a[:, 0:8]
            v = a.read().result()
            np.save(root / (k + ".tmp.npy"), v)
            os.replace(root / (k + ".tmp.npy"), f)
        return np.load(f, mmap_mode="r")

    with ThreadPoolExecutor(6) as pool:
        vals = dict(zip(names, pool.map(array, names)))
    b = {
        k[len(block) :].removeprefix("self_attention."): np.moveaxis(v, 1, 0)
        for k, v in vals.items()
        if k.startswith(block)
    }
    e = {k[len(emb) :]: v for k, v in vals.items() if k.startswith(emb)}
    assert len(b) == 54 and len(e) >= 6
    return b, e, vals[toks]


def spectral(m):
    a = np.asarray(m, dtype=np.float64)
    singular = np.linalg.eigvalsh(a @ a.swapaxes(-1, -2)).clip(0)
    s = singular[:, -1] ** 0.5
    frac = singular[:, -1] / singular.sum(1)

    def summarize(z):
        return dict(
            target=float(z[-1]),
            rank=1 + int(sum(z[:-1] > z[-1])),
            median=float(np.median(z[:-1])),
            p99=float(np.percentile(z[:-1], 99)),
            max_prior=float(z[:-1].max()),
        )

    return dict(sigma=summarize(s), top_share=summarize(frac), rms=summarize((singular.sum(1) / 3840) ** 0.5))


def pick(p, i):
    return jax.tree_util.tree_map(lambda x: x[i], p)


def dump(out, name, val):
    (out / (name + ".json")).write_text(json.dumps(val, indent=1, allow_nan=False))


def provenance(p, emb, embed, states, out):
    x = bf(j.asarray(embed))
    m, a, u = jax.jit(seed)(emb, x)
    writers = [(a, u)]
    f = jax.jit(step)
    spec = {}
    bounds = []
    for l in range(8):
        if l >= 5:
            ref = [v[l - 5, 0] for v in states[:2]]
            bounds.append(
                dict(
                    layer=l,
                    sequence=[err(np.asarray(a), b) for a, b in zip((x, m), ref)],
                    target=[err(np.asarray(a[-1]), b[-1]) for a, b in zip((x, m), ref)],
                )
            )
            x, m = map(j.asarray, ref)
        y, mo, g, wa, wu, (mix, mn, sh, keys, w, o, ctx) = f(pick(p, l), x, m)
        spec[l] = {k: spectral(val) for k, val in zip(("raw", "mixed", "read"), (m, mix, mn))}
        print(
            "layer",
            l,
            "raw,normalized",
            *[round(spec[l][k]["sigma"]["target"], 4) for k in ("raw", "read")],
            "rank",
            spec[l]["read"]["sigma"]["rank"],
            flush=True,
        )
        if l >= 5:
            joint_a = j.concatenate([v[0] for v in writers], 1)
            joint_u = j.concatenate([v[1] for v in writers], 1)
            mrec = outer(joint_a, joint_u)
            bounds[-1]["writer_error"] = [
                err(np.asarray(mrec), np.asarray(m)),
                err(np.asarray(mrec[-1]), np.asarray(m[-1])),
            ]
            print("provenance", bounds[-1], flush=True)
        writers.append((wa, wu))
        x, m = y, mo
    dump(out, "spectra", spec)
    dump(out, "boundaries", bounds)
    return writers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    root, out = a.root, a.out
    assert jax.default_backend() == "tpu"
    print("DEVICE", jax.devices(), jax.__version__, flush=True)
    jax.config.update("jax_default_matmul_precision", "highest")
    cohort = np.load(root / "cohort.npz")
    ids = cohort["inputs"][0, :T]
    assert ids[-1] == 11021 and cohort["targets"][0, T - 1] == 4505
    assert (
        np.array_equal(cohort["inputs_position"][0, :T], np.arange(T))
        and (cohort["inputs_segmentation"][0, :T] == 1).all()
    )
    for l in (5, 6, 7):
        z = json.loads((root / f"{l}-tensor-fidelity.json").read_text())
        assert (
            z["passed"] and z["global_sequence"] == 9 and z["target_token"] == 1211 and z["target_layer"] == l
        )
    states = read_bound(root)
    print("restoring", CP, flush=True)
    b, e, table = restore(root)
    p = rounded(b)
    print("restored", flush=True)
    checks, args = control(pick(p, slice(5, 8)), states)
    dump(out, "control", checks)
    writers = provenance(p, rounded(e), table[ids], states, out)
    if a.stage == "base":
        return
    results = screen(args, out)
    if a.stage == "screen":
        return
    diagnose(p, writers, states, args, results, out)


def writer_name(i):
    if i < 20:
        return f"emb.h{i}"
    l, k = divmod(i - 20, 40)
    return f"L{l}." + ("attn" if k < 20 else "memory_ffn") + f".h{k%20}"


def diagnose(p, writers, states, args, results, out):
    zero = np.zeros((3, 4, 20, 40), np.float32)
    d = j.zeros((3, 1, 4, 20, 96))
    f = jax.jit(metrics)

    def test(m):
        return np.asarray(f(*args, m, d)).tolist()

    # L5 was selected by the earlier CPU screen before TPU replay.
    # Re-run all 160 single-coordinate/port cuts at that physical layer.
    ref = test(zero)
    arms = {}
    for s in range(40):
        for r in range(4):
            ma = zero.copy()
            ma[0, r, :, s] = 1
            arms[f"{KEYS[r]}{s}"] = test(ma)
    dump(out, "arms", arms)
    print("port minima", sorted(arms.items(), key=lambda x: x[1][1])[:8], flush=True)
    # Four pre-selected coordinates and the strongest V and O drop.
    cases = [(2, 37), (2, 1), (3, 10), (0, 10), (2, 29), (3, 4)]
    for r in (2, 3):
        z = min(range(40), key=lambda s: arms[f"{KEYS[r]}{s}"][1])
        if (r, z) not in cases:
            cases.append((r, z))
    wtests = {}
    for r, s in cases:
        cut = []
        for h in range(20):
            ma = zero.copy()
            ma[0, r, h, s] = 1
            cut.append(test(ma))
        wtests[f"{KEYS[r]}{s}"] = cut
        print("reader", r, s, "best", min(enumerate(cut), key=lambda x: x[1][1]), flush=True)
    dump(out, "readers", wtests)
    pathcheck(p, args, cases, wtests, out)
    if (out / "boundaries.json").exists() and max(
        json.loads((out / "boundaries.json").read_text())[0]["writer_error"]
    ) > 0.075:
        raise ValueError("Reconstruct writer provenance before attribution")

    # Reconstruct each writer's contribution to one selected read edge,
    # accounting for shift from the previous token, with the original denominator.
    X, M = states[:2]
    x, m = X[0, 0], M[0, 0]
    pi = pick(p, 5)
    mix, mn, sh, key, w, o, ctx = jax.device_get(
        jax.jit(lambda p, x, m: step(p, x, m, last=True)[5])(pi, x, m)
    )
    a = np.asarray(j.concatenate([v[0] for v in writers[:6]], 1))
    u = np.asarray(j.concatenate([v[1] for v in writers[:6]], 1))
    assert a.shape == (T, 220, 40)
    scale = (np.mean(mix**2, axis=(1, 2)) + 1e-6) ** -0.5
    rows = {}
    for r, s in cases:
        k = f"{KEYS[r]}{s}"
        h = min(range(20), key=lambda h: wtests[k][h][1])
        selector = np.zeros((3, 4, 20), np.float32)
        selector[0, r, h] = 1
        alpha = key[:, r, h, s] * scale
        slot = a[:, :, s]
        cur = (alpha * (1 - sh[:, s]))[:, None] * slot
        prev = (alpha * sh[:, s])[:, None] * np.roll(slot, 1, axis=0)
        # Template subtraction occurs before the read output BF16 cast.
        full = key[:, r, h, s, None] * mn[:, s]
        approx = np.einsum("ti,tid->td", cur, u) + np.einsum("ti,tid->td", prev, np.roll(u, 1, 0))

        def edge(z):
            amount = j.zeros((3, T, 96), j.float32).at[0].set(z)
            return np.asarray(f(*args, zero, (amount, selector))).tolist()

        def unit(i):
            return cur[:, i, None] * u[:, i] + prev[:, i, None] * np.roll(u[:, i], 1, axis=0)

        def through(z):
            if r == 2:
                return w[h] @ z
            return z[-1]

        response = through(full)
        out_kernel = np.asarray(pi["out.kernel"])[h]

        def project(v):
            return float(np.dot(v, response) / np.dot(response, response))

        item = dict(
            reader=h,
            layer=5,
            slot=s,
            port=KEYS[r],
            ctrl=ref,
            cut=wtests[k][h],
            fixed_edge_cut=edge(full),
            reconstructed_cut=edge(approx),
            reconstruction_error=err(through(approx), response),
            full_residual_norm=float(np.linalg.norm(response @ out_kernel)),
            projection=project(through(approx)),
            steps={},
            writers=[],
            source_tokens=[],
        )
        for prop in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0, -0.25):
            item["steps"][str(prop)] = edge(full * prop)
        for i in range(220):
            z = unit(i)
            v = through(z)
            item["writers"].append(
                dict(name=writer_name(i), projection=project(v), norm=float(np.linalg.norm(v)), cut=edge(z))
            )
        item["writers"].sort(key=lambda a: a["cut"][1])
        print("edge", k, h, "err", item["reconstruction_error"], "writer", item["writers"][0], flush=True)
        for row in item["writers"][:4]:
            i = next(i for i in range(220) if writer_name(i) == row["name"])
            v1 = cur[:, i, None] * u[:, i]
            v2 = prev[:, i, None] * np.roll(u[:, i], 1, axis=0)
            row["same_cut"] = edge(v1)
            row["prev_cut"] = edge(v2)
            row["same_share"] = project(through(v1))
            row["prev_share"] = project(through(v2))
            if r == 2:
                scores = (
                    (v1 * w[h, :, None] + np.roll(v2 * w[h, :, None], -1, 0))
                    @ response
                    / (response @ response)
                )
                for j0 in np.argsort(abs(scores))[-3:][::-1]:
                    z = np.zeros_like(full)
                    z[j0] = v1[j0]
                    if j0 + 1 < T:
                        z[j0 + 1] = v2[j0 + 1]
                    item["source_tokens"].append(
                        dict(
                            writer=row["name"],
                            token=int(j0),
                            score=float(scores[j0]),
                            attn=float(w[h, j0]),
                            cut=edge(z),
                        )
                    )
        rows[k] = item
        dump(out, "edges", rows)


def pathcheck(p, args, cases, wtests, out):
    # Force the counterfactual W_O result into an otherwise clean L5.
    # Conversely restore the clean vector while retaining the edited M writes.
    params, x, m, gx, gm, offset = args
    zero = j.zeros((3, 4, 20, 40))
    delta = j.zeros((3, 1, 4, 20, 96))

    @jax.jit
    def branch(p, x, m, gx, gm, offset, mask, delta):
        def direct(mask):
            pp = pick(p, 0)
            y, mo, g, a, u, info = step(pp, x[0, 0], m[0, 0], mask[0], last=True)
            head = bf(info[-1] + info[-2])
            z = bf(head.reshape(-1) @ pp["out.kernel"].reshape(1920, -1))
            return z, y[0], mo[0]

        z0, y0, m0 = direct(zero)
        z1, y1, m1 = direct(mask)
        return z1 - z0, y1 - y0, m1 - m0

    results = {}
    for r, s in cases + [(4, 10), (4, 37)]:
        k = (KEYS + "*")[r] + str(s)
        for h in [-1] + ([] if r == 4 else [int(np.argmin(np.array(wtests[k])[:, 1]))]):
            mask = np.zeros((3, 4, 20, 40), np.float32)
            mask[0, r if r < 4 else slice(None), h if h >= 0 else slice(None), s] = 1
            dz, dy, dm = branch(*args, mask, delta)

            def run(mask, att=0, vec=0, mem=0):
                off = (offset[0].at[0].add(vec), offset[1].at[0].add(mem), j.zeros((3, 1920)).at[0].set(att))
                return np.asarray(compiled(params, x, m, gx, gm, off, mask, delta)).tolist()

            results[k + "." + str(h)] = dict(
                wo_delta=float(j.linalg.norm(dz)),
                residual_delta=float(j.linalg.norm(dy)),
                memory_delta=float(j.linalg.norm(dm)),
                base=run(zero),
                cut=run(mask),
                wo_only=run(zero, att=dz),
                restore_wo=run(mask, att=-dz),
                carry_vector_only=run(zero, vec=dy),
                direct_skip_only=run(zero, vec=dz),
                ffn_delta_only=run(zero, vec=dy - dz),
                carry_M_only=run(zero, mem=dm),
            )
            if r == 4 and h == -1:
                rng = np.random.default_rng(3223)
                null = rng.standard_normal((128, 1920), dtype=np.float32)
                null = null / np.linalg.norm(null, axis=1, keepdims=True) * float(j.linalg.norm(dz))
                stats = np.array([run(zero, att=v) for v in null])
                results[k + "." + str(h)]["random_wo_gain"] = {
                    "count": len(stats),
                    "quantiles": np.quantile(stats[:, 1], [0, 0.05, 0.5, 0.95, 1]).tolist(),
                    "n_below": int(sum(stats[:, 1] <= results[k + "." + str(h)]["wo_only"][1])),
                }
    dump(out, "paths", results)


compiled = jax.jit(metrics)

if __name__ == "__main__":
    main()
