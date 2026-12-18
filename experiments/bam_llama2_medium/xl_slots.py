"""XL V5, CP35635 and CP35675. Fixed-boundary interventions at onset and peak.
The branch is diagnostic only. Use float32 adjoints, explicit BF16 forward barriers.
No training state writes. All identifiers and positions are zero based.
"""

import argparse, json, os
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j
from jax import lax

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
    replace = isinstance(patch, tuple)
    r = bf(x + att + (patch[0] if replace else patch))
    h = rms(p, r, "post")

    def ffn(name):
        gate = lin(p, h, name + ".wi_0")
        u = lin(p, h, name + ".wi_1")
        prod = bf(bf(jax.nn.silu(gate)) * u)
        if replace and name == "mlp":
            _, coeff, flags = patch
            stop = lax.stop_gradient
            tangent = coeff[0] * (gate - stop(gate)) + coeff[1] * (u - stop(u))
            prod = prod + flags * (tangent - (prod - stop(prod)))
        return lin(p, prod, name + ".wo"), gate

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
    # Subtract a single source row before MShift. Residual M bypasses this intervention.
    if isinstance(delta, tuple) and len(delta) == 3 and delta[-1].ndim == 2:
        amount, row, selector = delta
        z, mix, mn, sh, key = ports(p, x, m)
        changed = ports(p, x, m - row[None, :, None] * amount[:, None, :])[2]
        # Keep original address coefficients. Only selected readers see the normalized alternative.
        delta = j.einsum("trhs,tsd->trhd", key, mn - changed) * selector[None, :, :, None]
    elif isinstance(delta, tuple) and len(delta) == 3:
        amount, row, _ = delta
        z, mix, mn, sh, key = ports(p, x, m - row[None, :, None] * amount[:, None, :])
        delta = 0
    else:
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
                pi,
                xf.at[-1].set(xi),
                mf.at[-1].set(mi),
                ma,
                de,
                True,
                anchor[2:] if len(anchor) > 3 else (anchor[2] if len(anchor) > 2 else 0),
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
    f = compiled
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

    assert int(get("step").read().result()) == (35676 if "35675" in CP else 35636)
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
                a = a[:, :15] if "35675" in CP else a[:, :8]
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
    ap.add_argument(
        "--stage",
        default="all",
        choices=(
            "all",
            "base",
            "screen",
            "detail",
            "units",
            "joint",
            "routes",
            "peak",
            "chain",
            "peak_writers",
        ),
    )
    a = ap.parse_args()
    root, out = a.root, a.out
    assert jax.default_backend() == "tpu"
    print("DEVICE", jax.devices(), jax.__version__, flush=True)
    jax.config.update("jax_default_matmul_precision", "highest")
    if a.stage in ("peak", "chain", "peak_writers"):
        return peak(root, out, a.stage)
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
    if a.stage in ("joint", "routes"):
        return joint(p, rounded(e), table[ids], states, out, a.stage)
    if a.stage == "units":
        return units(pick(p, slice(5, 8)), states, out)
    if a.stage == "detail":
        return detail(pick(p, slice(5, 8)), states, out)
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


def diagnose(p, writers, states, args, results, out, extra=False):
    zero = np.zeros((3, 4, 20, 40), np.float32)
    d = j.zeros((3, 1, 4, 20, 96))
    f = compiled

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
    # Onset selections, plus secondary port/head pairs from the full screen.
    cases = [(2, 37), (2, 1), (3, 10), (0, 10), (2, 29), (3, 4)]
    if extra:
        cases = [(2, 23), (3, 23), (2, 3), (2, 19), (3, 38), (3, 3)]
    for r in () if extra else (2, 3):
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
    if not extra:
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
            full_residual_norm=float(np.linalg.norm(response @ out_kernel)) if r in (2, 3) else None,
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


def peak(root, out, stage):
    global CP
    CP = (
        BASE.split("xlprop-v5-a35650")[0]
        + "xlprop-v5-lossloc-20261112/ASpikeReplayLossLoc/checkpoints/35675/items/"
    )
    root = root.parent / "peak"
    layers = [6, 10, 13, 14]
    n = 1221
    seq = np.load(root / "cohort.npz")
    assert (
        np.array_equal(seq["inputs_position"][0, :n], np.arange(n))
        and (seq["inputs_segmentation"][0, :n] == 1).all()
    )
    for l in layers:
        record = json.loads((root / f"{l}-tensor-fidelity.json").read_text())
        assert (
            record["passed"]
            and record["global_sequence"] == 104
            and record["target_token"] == 1220
            and record["target_layer"] == l
        )
    print("Peak, restoring", CP)
    b, e, table = restore(root)
    p = rounded(b)
    print("Peak, restored")
    if stage in ("chain", "peak_writers"):
        return peak_chain(root, p, rounded(e), table[seq["inputs"][0, :n]], out, stage == "peak_writers")

    @jax.jit
    def probe(pi, x, m, go, ho, mask, fix):
        def fn(a, b):
            y, mo, g, wa, wu, info = step(pi, x.at[-1].set(a), m.at[-1].set(b), mask, last=True, patch=fix)
            att = bf(bf(info[-2] + info[-1]).reshape(-1) @ pi["out.kernel"].reshape(1920, 1920))
            return j.sum(y[0] * go) + j.sum(mo[0] * ho), (y[0], mo[0], att)

        (_, aux), (dx, dm) = jax.value_and_grad(fn, (0, 1), has_aux=True)(x[-1], m[-1])
        return *aux, dx, dm, j.linalg.norm(dx) / j.linalg.norm(go)

    get_ports = jax.jit(lambda a, x, m: ports(a, x, m)[1:3])
    results = {}
    for l in layers:

        def read(k):
            return np.load(root / f"{l}-{k}.npy", mmap_mode="r")[:, 0, :n].copy()

        x, m, gx, gm = [read(d + "-state-" + k) for d in ["forward", "backward"] for k in ["residual", "M"]]
        pi = pick(p, l)
        normgo = np.linalg.norm(gx[1, -1])
        inputs = (
            pi,
            j.asarray(x[0]),
            j.asarray(m[0]),
            j.asarray(gx[1, -1] / normgo),
            j.asarray(gm[1, -1] / normgo),
        )
        z = np.zeros((4, 20, 40), np.float32)
        no = j.zeros(1920)
        y, mo, att, dx, dm, gain = jax.device_get(probe(*inputs, z, no))
        errors = [
            err(a, b)
            for a, b in zip([y, mo, dx, dm], [x[1, -1], m[1, -1], gx[0, -1] / normgo, gm[0, -1] / normgo])
        ]
        spec = {k: spectral(v) for k, v in zip(["raw", "mixed", "read"], [m[0], *get_ports(*inputs[:3])])}
        row = dict(
            spectra=spec,
            errors=errors,
            gain=float(gain),
            native=float(np.linalg.norm(gx[0, -1]) / normgo),
            cuts={},
            arms={},
            best={},
        )
        results[l] = row
        print("peak", l, errors, gain, row["native"], spec["read"]["sigma"])
        if max(errors) < 0.05:
            for s in range(40):
                ma = z.copy()
                ma[:, :, s] = 1
                row["cuts"][s] = float(probe(*inputs, ma, no)[-1])
                for r in range(4):
                    ma = z.copy()
                    ma[r, :, s] = 1
                    row["arms"][KEYS[r] + str(s)] = float(probe(*inputs, ma, no)[-1])
            for k in sorted(row["arms"], key=row["arms"].get)[:4]:
                ma = z.copy()
                r, s = KEYS.index(k[0]), int(k[1:])
                ma[r, :, s] = 1
                dz = probe(*inputs, ma, no)[2] - att
                readers = []
                for h in range(20):
                    one = z.copy()
                    one[r, h, s] = 1
                    readers.append(float(probe(*inputs, one, no)[-1]))
                row["best"][k] = dict(
                    readers=readers,
                    wo_only=float(probe(*inputs, z, dz)[-1]),
                    restore=float(probe(*inputs, ma, -dz)[-1]),
                )
            print("slots", l, sorted(row["cuts"].items(), key=lambda z: z[1])[:5], list(row["best"]))
        dump(out, "peak", results)


def detail(p, states, out):
    checks, args = control(p, states)
    dump(out, "control", checks)
    _, x, m, gx, gm, offset = args
    z = np.zeros((3, 4, 20, 40), np.float32)
    zero = j.zeros((3, 1, 4, 20, 96))
    test = compiled

    @jax.jit
    def prefix(pi, xi, mi, mask):
        return step(pi, xi, mi, mask)[:2]

    clean = [prefix(pick(p, i), x[i, 0], m[i, 0], z[i]) for i in range(2)]

    def propagate(mask):
        xx, mm = x, m
        for i in range(2):
            y, mo = prefix(pick(p, i), xx[i, 0], mm[i, 0], mask[i])
            xx = xx.at[i + 1, 0].add(y - clean[i][0])
            mm = mm.at[i + 1, 0].add(mo - clean[i][1])
        return (p, xx, mm, gx, gm, offset)

    def edit(r, s, h=-1):
        ma = z.copy()
        ma[0, KEYS.index(r) if r != "*" else slice(None), h if h >= 0 else slice(None), s] = 1
        return ma

    masks = {"ctrl": z}
    for s in range(40):
        masks["*" + str(s)] = edit("*", s)
    for k in ("V37", "V1", "O10", "V29", "O4", "O14", "Q10"):
        masks[k] = edit(k[0], int(k[1:]))
    for k, h in [("V37", 18), ("V1", 8), ("O10", 7), ("V29", 8), ("O4", 9), ("O14", 0)]:
        masks[k + "." + str(h)] = edit(k[0], int(k[1:]), h)
    vals = {}
    for k, mask in masks.items():
        modified = propagate(mask)
        vals[k] = {
            "all": np.asarray(test(*modified, mask, zero)).tolist(),
            "fixed": np.asarray(test(*args, mask, zero)).tolist(),
        }
    print("free prefix", sorted(vals.items(), key=lambda x: x[1]["all"][1])[:4])
    dump(out, "prefix", vals)

    @jax.jit
    def clean_coeff(pi, xi, mi):
        info = step(pi, xi, mi, last=True)[-1]
        att = bf(bf(info[-2] + info[-1]).reshape(-1) @ pi["out.kernel"].reshape(1920, 1920))
        h = rms(pi, bf(xi[-1] + att), "post")
        gate = lin(pi, h, "mlp.wi_0")
        up = lin(pi, h, "mlp.wi_1")
        a = jax.nn.sigmoid(gate)
        return j.stack([up * a * (1 + gate * (1 - a)), bf(jax.nn.silu(gate))])

    coeff = j.stack([clean_coeff(pick(p, i), x[i, 0], m[i, 0]) for i in range(3)])

    def swap(mask, flags, c):
        alt = (*offset, j.zeros((3, 1920)), c, flags)
        return np.asarray(test(p, x, m, gx, gm, alt, mask, zero)).tolist()

    ff = np.zeros((3, 4048), np.float32)
    sets = {"none": ff, "all": ff + 1}
    for i in range(3):
        f = ff.copy()
        f[i] = 1
        sets["L" + str(i + 5)] = f
    f = ff.copy()
    f[1, list(IDS)] = 1
    sets["four"] = f
    sw = {}
    for k, ma in masks.items():
        if k.startswith("*") and k not in ("*37", "*4", "*10", "*1", "*14", "*29"):
            continue
        sw[k] = {name: swap(ma, f, coeff) for name, f in sets.items()}
    sw["zero_jacobian"] = {name: swap(z, f, j.zeros_like(coeff)) for name, f in sets.items()}
    sw["zero_jacobian"]["four_content"] = swap(z, f, coeff.at[:, 1].set(0))
    print("Jacobian", sw["ctrl"], sw["zero_jacobian"], sw["V1"])
    dump(out, "jacobian", sw)
    scan = {}
    for s in range(40):
        for k in KEYS:
            scan[k + str(s)] = [np.asarray(test(*args, edit(k, s, h), zero)).tolist() for h in range(20)]
        if s % 5 == 4:
            print("scan", s)
            dump(out, "all_readers", scan)


def joint(p, emb, embed, states, out, stage):
    x = bf(j.asarray(embed))
    m, a, u = jax.jit(seed)(emb, x)
    aa = [a]
    uu = [u]
    forward = jax.jit(step)
    for i in range(5):
        x, m, g, a, u, _ = forward(pick(p, i), x, m)
        aa.append(a)
        uu.append(u)
    a, u = map(lambda v: np.asarray(j.concatenate(v, 1)), (aa, uu))
    diff = err(np.asarray(m), states[1][0, 0])
    print("reconstruct", diff)
    assert diff < 0.02
    check, args = control(pick(p, slice(5, 8)), states)
    dump(out, "control", check)
    if stage == "routes":
        return route(args, a, u, out)
    test = compiled
    zero = np.zeros((3, 4, 20, 40), np.float32)
    ref = states[1][0, 0]
    results = {}
    for s in (1, 4, 10, 14, 29, 37, 23, 38):
        row = np.zeros((3, 40), np.float32)
        row[0, s] = 1

        def intervene(v):
            z = j.zeros((3, T, 96), j.float32).at[0].set(v)
            return np.asarray(test(*args, zero, (z, row, j.ones(3)))).tolist()

        source = a[:, :, s, None] * u
        base = intervene(np.zeros_like(ref[:, s]))
        target = intervene(ref[:, s])
        verify = intervene(source.sum(1))
        writers = [dict(name=writer_name(i), cut=intervene(source[:, i])) for i in range(220)]
        writers.sort(key=lambda v: v["cut"][1])
        groups = {}
        for kind in ["attn", "emb", "memory_ffn"]:
            ids = [i for i in range(220) if kind in writer_name(i)]
            groups[kind] = intervene(source[:, ids].sum(1))
        for roww in writers[:4]:
            i = next(i for i in range(220) if writer_name(i) == roww["name"])
            roww["half"] = intervene(0.5 * source[:, i])
            roww["tenth"] = intervene(0.1 * source[:, i])
            roww["add_tenth"] = intervene(-0.1 * source[:, i])
            roww["current"] = intervene(source[:, i] * np.float32(np.arange(T) == T - 1)[:, None])
            roww["previous"] = intervene(source[:, i] * np.float32(np.arange(T) == T - 2)[:, None])
        results[s] = dict(base=base, slot=target, reconstructed=verify, groups=groups, writers=writers)
        print("joint", s, base[1], target[1], verify[1], writers[0]["name"], writers[0]["cut"][1])
        dump(out, "joint", results)
    units(pick(p, slice(5, 8)), states, out, (check, args))
    diagnose(p, list(zip(aa, uu)), states, args, None, out, extra=True)


def peak_chain(root, p, emb, embed, out, probe_writers=False):
    n = 1221
    known = [6, 10, 13, 14]
    front, back = {}, {}
    for l in known:
        for store, side in [(front, "forward"), (back, "backward")]:
            data = [
                np.load(root / f"{l}-{side}-state-{name}.npy", mmap_mode="r")[:, 0, :n]
                for name in ("residual", "M")
            ]
            for i in [0, 1]:
                if l + i in store:
                    for old, new in zip(store[l + i], data):
                        assert np.array_equal(old, new[i])
                store[l + i] = tuple(v[i] for v in data)
    f = jax.jit(lambda pi, x, m: step(pi, x, m)[:2])
    x = bf(j.asarray(embed))
    m = jax.jit(seed)(emb, x)[0]
    xs, ms, ox, om = [], [], [], []
    bounds = {}
    for l in range(15):
        xs.append(x)
        ms.append(m)
        y, mo = f(pick(p, l), x, m)
        if l + 1 in front:
            x, m = map(j.asarray, front[l + 1])
            bounds[l + 1] = [err(np.asarray(a[-1]), np.asarray(b[-1])) for a, b in [(y, x), (mo, m)]]
        else:
            x, m = y, mo
        ox.append(x[-1] - y[-1])
        om.append(m[-1] - mo[-1])
    scale = np.linalg.norm(back[15][0][-1])
    go, ho = [j.asarray(v[-1] / scale) for v in back[15]]
    print("drift", bounds)
    args = (p, j.stack(xs), j.stack(ms), j.stack(ox), j.stack(om), go, ho)

    @jax.jit
    def run(p, x, m, ox, om, go, ho, mask, fix, cut):
        def loss(dx, dm):
            def body(state, v):
                pi, xi, mi, u, w, dxi, dmi, ma, patch, skip = v
                a, b = state
                y, mo, _, _, _, info = step(
                    pi,
                    xi.at[-1].set(a + dxi),
                    mi.at[-1].set(b + dmi),
                    ma,
                    last=True,
                    patch=(patch, j.zeros((2, 4048)), skip),
                )
                att = bf(bf(info[-2] + info[-1]).reshape(-1) @ pi["out.kernel"].reshape(1920, 1920))
                return (y[0] + u, mo[0] + w), att

            (a, b), att = lax.scan(body, (x[0, -1], m[0, -1]), (p, x, m, ox, om, dx, dm, mask, fix, cut))
            return j.sum(a * go) + j.sum(b * ho), att

        (_, att), (dx, dm) = jax.value_and_grad(loss, (0, 1), has_aux=True)(
            j.zeros_like(ox), j.zeros_like(om)
        )
        return j.linalg.norm(dx, axis=1), dx, dm, att

    z = np.zeros((15, 4, 20, 40), np.float32)
    blank = np.zeros((15, 1920), np.float32)
    keep = np.zeros(15, np.float32)
    gain, dx, dm, att = jax.device_get(run(*args, z, blank, keep))
    checks = {}
    for l in sorted(set(back) - {15}):
        checks[l] = [err(a[l], b[-1] / scale) for a, b in zip((dx, dm), back[l])]
    print("peak chain", gain, checks)
    valid = [l for l in known if checks[l][0] < 0.04 and checks[l][1] < 0.06]
    assert valid
    start = min(valid)

    def score(ma, patch=blank, skip=keep):
        g = run(*args, ma, patch, skip)[0]
        return np.asarray(g)[known].tolist()

    result = dict(
        drift=bounds, checks=checks, base=score(z), start=start, known=known, stops={}, screen={}, details={}
    )
    for l in range(15):
        b = keep.copy()
        b[l] = 1
        result["stops"][l] = score(z, skip=b)
    result["stops"]["all"] = score(z, skip=keep + 1)
    dump(out, "chain", result)
    if probe_writers:
        print("FIRST_STEP", start, checks[start])
        # Isolate writer extraction from the VJP forward executable. Extra live outputs
        # can change fusion and numerical errors on the long peak trajectory.
        take_writer = jax.jit(lambda pi, x, m: step(pi, x, m)[3:5])
        writers = [jax.jit(seed)(emb, xs[0])[1:]]
        for i in range(5):
            writers.append(take_writer(pick(p, i), xs[i], ms[i]))
        pos = known.index(start)
        result["probe"] = {}
        rng = np.random.default_rng(3223)
        for l, s, h in [(4, 26, 16), (5, 36, 3)]:
            row = result["probe"][l] = {}
            mix, mn, sh, key, w, o, ctx = jax.device_get(
                jax.jit(lambda pi, x, m: step(pi, x, m, last=True)[-1])(pick(p, l), xs[l], ms[l])
            )
            a, u = [np.asarray(j.concatenate([r[i] for r in writers[: l + 1]], 1)) for i in (0, 1)]
            q = w[h] * key[:, 2, h, s] / np.sqrt(np.mean(mix**2, axis=(1, 2)) + 1e-6)
            q = q * (1 - sh[:, s]) + np.roll(q * sh[:, s], -1)
            wk = np.asarray(p["out.kernel"][l, h])
            terms = np.einsum("ti,tid->id", q[:, None] * a[:, :, s], u) @ wk
            read = (w[h] @ (key[:, 2, h, s, None] * mn[:, s])) @ wk
            row["err"] = err(terms.sum(0), read)
            row["base"] = float(gain[start])
            row["slot"] = s
            row["head"] = h

            def delta(vec):
                patch = blank.copy()
                patch[l] = vec
                return score(z, patch)[pos]

            row["test"] = []
            for scale in (0.01, 0.1, 1.0):
                random = rng.standard_normal((48, 1920), dtype=np.float32)
                random *= np.linalg.norm(read) * scale / np.linalg.norm(random, axis=1, keepdims=True)
                null = [delta(v) for v in random]
                row["test"].append(
                    dict(
                        scale=scale,
                        cut=delta(-read * scale),
                        add=delta(read * scale),
                        random=np.quantile(null, [0, 0.05, 0.5, 0.95, 1]).tolist(),
                    )
                )
            row["writers"] = []
            for i, v in enumerate(terms):
                row["writers"].append(
                    dict(
                        name=writer_name(i),
                        norm=float(np.linalg.norm(v)),
                        cut=delta(-v),
                        small=delta(-0.1 * v),
                    )
                )
            row["writers"].sort(key=lambda z: z["small"])
            for source in row["writers"][:3]:
                v = terms[next(i for i in range(len(terms)) if writer_name(i) == source["name"])]
                source["add_tenth"] = delta(0.1 * v)
                random = rng.standard_normal((48, 1920), dtype=np.float32)
                random *= np.linalg.norm(v) * 0.1 / np.linalg.norm(random, axis=1, keepdims=True)
                source["null_tenth"] = np.quantile(
                    [delta(r) for r in random], [0, 0.05, 0.5, 0.95, 1]
                ).tolist()
            print("probe", l, row["err"], row["test"], row["writers"][:2])
            dump(out, "peak_paths", result)
        return
    pos = known.index(start)
    for l in range(15):
        cuts = []
        for s in range(40):
            ma = z.copy()
            ma[l, :, :, s] = 1
            cuts.append(score(ma))
        result["screen"][l] = cuts
        print("peak slot", l, np.argmin(np.array(cuts)[:, pos]), np.min(np.array(cuts)[:, pos]))
        dump(out, "chain", result)
    for l in sorted(range(15), key=lambda l: min(v[pos] for v in result["screen"][l]))[:5]:
        arms = {}
        for s in range(40):
            for r in range(4):
                ma = z.copy()
                ma[l, r, :, s] = 1
                arms[KEYS[r] + str(s)] = score(ma)
        detail = dict(arms=arms, readers={})
        for key in sorted(arms, key=lambda k: arms[k][pos])[:3]:
            r, s = KEYS.index(key[0]), int(key[1:])
            ma = z.copy()
            ma[l, r, :, s] = 1
            vec = blank.copy()
            vec[l] = np.asarray(run(*args, ma, blank, keep)[-1][l]) - att[l]
            readers = []
            for h in range(20):
                one = z.copy()
                one[l, r, h, s] = 1
                readers.append(score(one))
            detail["readers"][key] = dict(wo=score(z, vec), restore=score(ma, -vec), readers=readers)
        result["details"][l] = detail
        print("peak arm", l, list(detail["readers"]))
        dump(out, "chain", result)


def units(p, states, out, existing=None):
    check, args = existing or control(p, states)
    dump(out, "control", check)
    _, x, m, gx, gm, offset = args
    z = np.zeros((3, 4, 20, 40), np.float32)
    zero = j.zeros((3, 1, 4, 20, 96))
    ff = np.zeros((3, 4048), np.float32)

    @jax.jit
    def local(p, x, m, offset, mask):
        def body(carry, items):
            a, b = carry
            pi, xi, mi, u, w, ma = items
            xi, mi = xi.at[-1].set(a), mi.at[-1].set(b)
            y, mo, _, _, _, info = step(pi, xi, mi, ma, last=True)
            att = bf(bf(info[-2] + info[-1]).reshape(-1) @ pi["out.kernel"].reshape(1920, 1920))
            h = rms(pi, bf(a + att), "post")
            gate = lin(pi, h, "mlp.wi_0")
            up = lin(pi, h, "mlp.wi_1")
            s = jax.nn.sigmoid(gate)
            return (y[0] + u, mo[0] + w), (
                j.stack([up * s * (1 + gate * (1 - s)), bf(jax.nn.silu(gate))]),
                gate,
                up,
                att,
            )

        return lax.scan(body, (x[0, 0, -1], m[0, 0, -1]), (p, x[:, 0], m[:, 0], *offset, mask))[1]

    clean, ga, up, att = local(p, x, m, offset, z)

    def tangent(p, x, m, gx, gm, offset, ma, flags, coef, patch):
        off = (*offset, patch, coef, flags)
        return measure(p, x, m, gx, gm, off, ma, zero)[1] / j.linalg.norm(gx)

    @jax.jit
    def gain(*args):
        return j.linalg.norm(tangent(*args))

    @jax.jit
    def rank(p, x, m, gx, gm, offset, ma, coef, direction):
        def proj(flags):
            return j.vdot(direction, tangent(p, x, m, gx, gm, offset, ma, flags, coef, j.zeros((3, 1920))))

        return jax.grad(proj)(j.zeros((3, 4048)))

    blank = j.zeros((3, 1920))
    direction = jax.jit(tangent)(*args, z, ff, clean, blank)
    direction = direction / j.linalg.norm(direction)
    res = {}
    for k in [
        "*37",
        "V23.5",
        "O23.17",
        "V1",
        "O14",
        "*10",
        "*4",
        "V29.8",
        "V37.18",
        "O10.7",
        "V1.8",
        "O14.0",
        "*23",
        "V23",
        "O23",
        "O38",
        "V3.6",
    ]:
        slot, _, head = k[1:].partition(".")
        ma = z.copy()
        ma[
            0, KEYS.index(k[0]) if k[0] != "*" else slice(None), int(head) if head else slice(None), int(slot)
        ] = 1
        alt, g, u, az = local(p, x, m, offset, ma)

        def test(flags=ff, c=clean, mask=ma, patch=blank):
            return float(gain(*args, mask, flags, c, patch))

        scores = np.asarray(rank(*args, ma, clean, direction))
        patch = blank.at[0].set(az[0] - att[0])
        row = dict(
            cut=test(),
            wo=test(mask=z, patch=patch),
            restore=test(patch=-patch),
            base=test(mask=z),
            gates6=np.asarray(g[1, j.array(IDS)]).tolist(),
            layers={},
        )
        for i in (0, 1, 2):
            ids = np.argsort(-abs(scores[i]))
            f = ff.copy()
            f[i] = 1
            r = dict(
                all=test(f),
                gate=test(f, alt.at[:, 0].set(clean[:, 0])),
                content=test(f, alt.at[:, 1].set(clean[:, 1])),
                units=[],
                top={},
                remove_clean={},
            )
            f = ff.copy()
            group = (
                [284, 3484, 1064, 1777, 79, 2741, 845, 3976, 3118]
                if i == 0
                else list(IDS) if i == 1 else [1481, 316, 636, 3011, 3940, 625, 939]
            )
            f[i, group] = 1
            zz = j.zeros_like(clean)
            r["group"] = dict(
                ids=group,
                restore=test(f),
                restore_gate=test(f, alt.at[:, 0].set(clean[:, 0])),
                restore_content=test(f, alt.at[:, 1].set(clean[:, 1])),
                insert=test(f, alt, z),
                cut=test(f, zz, z),
                cut_gate=test(f, clean.at[:, 0].set(0), z),
                cut_content=test(f, clean.at[:, 1].set(0), z),
            )
            if i < 2:
                at = j.array(group)
                products = bf(bf(jax.nn.silu(g[i, at])) * u[i, at])
                products0 = bf(bf(jax.nn.silu(ga[i, at])) * up[i, at])
                w = p["mlp.wo.kernel"][i].reshape(4048, 1920)[at]
                d = (products - products0) @ w

                def change(mask, v):
                    offsets = (offset[0].at[i].add(v), offset[1])
                    return float(gain(p, x, m, gx, gm, offsets, mask, ff, clean, blank))

                r["forward"] = dict(
                    restore=change(ma, -d),
                    only=change(z, d),
                    norm=float(j.linalg.norm(d)),
                    clean_gate=np.asarray(ga[i, at]).tolist(),
                    edited_gate=np.asarray(g[i, at]).tolist(),
                    clean_up=np.asarray(up[i, at]).tolist(),
                    edited_up=np.asarray(u[i, at]).tolist(),
                )
            both = f.copy()
            both[1, list(IDS)] = 1
            both[2, [1481, 316, 636, 3011, 3940, 625, 939]] = 1
            r["both"] = dict(restore=test(both), insert=test(both, alt, z), cut=test(both, zz, z))
            for cnt in [1, 2, 4, 7, 8, 16, 32, 64]:
                f = ff.copy()
                f[i, ids[:cnt]] = 1
                r["top"][cnt] = test(f)
                r["remove_clean"][cnt] = test(f, j.zeros_like(clean), z)
            for idx in ids[:12]:
                vals = [float(y[i, idx]) for y in (ga, g, up, u)]
                r["units"].append(dict(id=int(idx), projection=float(scores[i, idx]), values=vals))
            row["layers"][5 + i] = r
        print("unit", k, row["cut"], row["layers"][7]["units"][0], row["layers"][7]["top"])
        res[k] = row
        dump(out, "units", res)


def route(args, a, u, out):
    p, x, m, gx, gm, offset = args
    zero = np.zeros((3, 4, 20, 40), np.float32)
    empty = np.zeros((3, 4, 20), np.float32)
    full = empty.copy()
    full[0] = 1
    patch = j.zeros((3, 1920))

    @jax.jit
    def first(pi, x, m, delta, fix):
        y, mo, _, _, _, info = step(pi, x, m, delta=delta, last=True, patch=fix)
        att = bf(bf(info[-2] + info[-1]).reshape(-1) @ pi["out.kernel"].reshape(1920, 1920))
        h = rms(pi, bf(x[-1] + att + fix), "post")
        idx = j.array([284, 3484, 1064, 1777, 79, 2741, 845, 3976, 3118])
        g = lin(pi, h, "mlp.wi_0")[idx]
        val = lin(pi, h, "mlp.wi_1")[idx]
        prod = bf(bf(jax.nn.silu(g)) * val)
        return att, prod @ pi["mlp.wo.kernel"].reshape(4048, 1920)[idx]

    results = {}
    for s, name in [
        (10, "L1.attn.h12"),
        (23, "L1.attn.h12"),
        (1, "L1.attn.h12"),
        (14, "L1.attn.h12"),
        (37, "emb.h18"),
        (37, "L1.attn.h0"),
        (4, "emb.h9"),
        (29, "L1.attn.h1"),
        (38, "emb.h1"),
        (10, "emb.h2"),
        (10, "emb.h9"),
        (23, "emb.h18"),
        (23, "emb.h0"),
        (23, "emb.h1"),
        (10, "emb.h0"),
        (10, "emb.h6"),
        (1, "L0.memory_ffn.h11"),
    ]:
        idx = next(i for i in range(220) if writer_name(i) == name)
        source = a[:, idx, s, None] * u[:, idx]
        amt = j.zeros((3, T, 96)).at[0].set(source)
        row = np.zeros((3, 40), np.float32)
        row[0, s] = 1

        def test(selector, wo=0, add=0, amount=amt):
            off = (offset[0].at[0].add(add), offset[1], patch.at[0].set(wo))
            return np.asarray(compiled(p, x, m, gx, gm, off, zero, (amount, row, selector))).tolist()

        def direct(sel):
            return first(pick(p, 0), x[0, 0], m[0, 0], (amt[0], row[0], sel[0]), patch[0])

        a0, b0 = direct(empty)
        a1, b1 = direct(full)
        item = dict(
            base=test(empty),
            all=test(full),
            wo_restore=test(full, wo=a0 - a1),
            wo_only=test(empty, wo=a1 - a0),
            nine_restore=test(full, add=b0 - b1),
            nine_only=test(empty, add=b1 - b0),
            arms={},
            readers=[],
        )
        for r in range(4):
            sel = empty.copy()
            sel[0, r] = 1
            item["arms"][KEYS[r]] = dict(only=test(sel), restore=test(full - sel))
            for h in range(20):
                sel = empty.copy()
                sel[0, r, h] = 1
                item["readers"].append(dict(port=KEYS[r], head=h, only=test(sel), restore=test(full - sel)))
        item["readers"].sort(key=lambda w: w["only"][1])
        item["source"] = {}
        for t in range(T - 12, T):
            item["source"][t] = test(full, amount=j.zeros_like(amt).at[0, t].set(amt[0, t]))
        k = f"{s}/{name}"
        print("route", k, item["all"][1], item["wo_restore"][1], item["nine_restore"][1], item["readers"][0])
        results[k] = item
        dump(out, "routes", results)


if __name__ == "__main__":
    main()
