#!/usr/bin/env python3
"""Stage 2B Pure-Sparse League Merger PPO (rl04_league_sparse) for GenNet-4M (RTX 4090).

Aligned with docs/MACRO_CASTLE_RL_PLAN.md (v2, Codex-reviewed item #8):
  1. Initializes from Stage 2A Macro-Castle champion (rl04_macro/latest_ema.npz),
     KL-anchored gently to that same Stage 2A policy (kl: 0.005 -> 0.001) so the
     agent never forgets castle macro while gaining freedom to surpass Stage 2A.
  2. Smooth auxiliary annealing: w_aux linearly decays 1.0 -> 0.0 over the FIRST 50%
     of PPO iterations, then runs 100% PURE SPARSE (+1/-1/0 terminal reward only)
     for the remaining 50% of training—removing both the +0.24 shaping bias and the
     2-castle saturation cap.
  3. Exact 20-iter diverse league mix:
       - 40% ppo_sym   (8/20): symmetric self-play
       - 25% ppo_fast  (5/20): frozen fast-rush brother (rl01_stream/latest_ema.npz)
       - 20% ppo_macro (4/20): frozen macro-castle brother (rl04_macro/latest_ema.npz)
       - 15% ppo_opp   (3/20): sticky Stage 2B EMA pool (opp_hold_iters=4; falls back
                               to ppo_sym while pool is empty during first 100 PPO iters)
  4. Persistent streaming envs across rollouts (carry_sym, carry_fast, carry_macro, carry_opp);
     256x256, eff_batch=1024, keep_frac=0.50 UNIFORM random subsampling, GAE gamma=1/lambda=0.95.
  5. Full telemetry: cap_adv_raw_mean, cap_adv_pos_frac, cap_keep_frac, cap_hold100_rate,
     separate gae_ev / shaped_mc_ev / terminal_mc_ev, and dual read-only benchmarks
     (raw + EMA vs BOTH frozen fast-rush boss AND frozen Stage 2A macro brother).
"""
from gameio import *
from train import GenNet, value_loss, network, eqx, optax
from dataset import Corpus, init_one
import argparse, json, math, os, time

VALUE_KEYS = frozenset(('vh', 'vh.b', 'value', 'value.b'))
BIN_CENTERS = j.linspace(-1.5875, 1.5875, 128)
INV_LOG18 = 1.0 / math.log(1.8)
HOLD_HORIZON = 100

FAST_SLOTS = frozenset((3, 7, 11, 15, 19))   # 5/20 = 25%
MACRO_SLOTS = frozenset((4, 9, 14, 18))      # 4/20 = 20%
OPP_SLOTS = frozenset((5, 10, 0))            # 3/20 = 15%  (remaining 8/20 = 40% sym)


def save_ckpt(path, tree):
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f:
        eqx.tree_serialise_leaves(f, tree)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def export_npz(path, net):
    temp = path.with_suffix('.part')
    with temp.open('wb') as f:
        np.savez(f, **jax.device_get(net.weights))
    os.replace(temp, path)


def expected_value(v_logits):
    return jax.nn.softmax(v_logits, axis=-1) @ BIN_CENTERS


def gather_logp(lp, a):
    return j.take_along_axis(lp, a[:, None], axis=1)[:, 0]


def potential(states):
    """Strictly zero-sum macro potential phi(s) in [-0.30, +0.30] for (n, 2) seats."""
    own0 = states.ownership[:, 0]
    own1 = states.ownership[:, 1]
    arm = states.armies.astype(j.float32)
    c0 = j.sum(own0 & states.castles, axis=(1, 2)).astype(j.float32)
    c1 = j.sum(own1 & states.castles, axis=(1, 2)).astype(j.float32)
    e0 = j.sum(arm * own0, axis=(1, 2)) + 55.0 * c0
    e1 = j.sum(arm * own1, axis=(1, 2)) + 55.0 * c1
    l0 = j.sum(own0, axis=(1, 2)).astype(j.float32)
    l1 = j.sum(own1, axis=(1, 2)).astype(j.float32)

    phi_c = j.clip((c0 - c1) / 2.0, -1.0, 1.0)
    phi_e = j.clip(j.log((e0 + 1.0) / (e1 + 1.0)) * INV_LOG18, -1.0, 1.0)
    phi_l = j.clip(j.log((l0 + 1.0) / (l1 + 1.0)) * INV_LOG18, -1.0, 1.0)
    phi0 = 0.24 * phi_c + 0.04 * phi_e + 0.02 * phi_l
    return j.stack([phi0, -phi0], axis=1).reshape(-1)


def compute_gae(v, r, d, boot, gae_lam):
    def body(carry, x):
        adv, nv = carry
        val, rew, done = x
        adv = rew - val + (~done) * (nv + gae_lam * adv)
        return (adv, val), adv

    _, adv_raw = jax.lax.scan(body, (j.zeros_like(boot), boot), (v, r, d), reverse=True)
    ret = j.clip(adv_raw + v, -1.58, 1.58)
    return adv_raw, ret


def compute_mc_diagnostics(val, r_shaped, r_term, done):
    def body(carry, x):
        g_sh_next, z_next, seen = carry
        r_sh_t, r_tm_t, d_t = x
        g_sh_t = j.where(d_t, r_sh_t, r_sh_t + g_sh_next)
        z_t = j.where(d_t, r_tm_t, z_next)
        seen_t = d_t | seen
        return (g_sh_t, z_t, seen_t), (g_sh_t, z_t, seen_t)

    zeros = j.zeros_like(r_shaped[0])
    init_seen = j.zeros_like(done[0], dtype=j.bool_)
    _, (g_sh, z, valid) = jax.lax.scan(body, (zeros, zeros, init_seen), (r_shaped, r_term, done), reverse=True)

    m = valid.astype(j.float32)
    cnt = j.maximum(m.sum(), 1.0)
    valid_frac = m.mean()

    def masked_ev(target):
        t_mean = (target * m).sum() / cnt
        var_t = j.maximum((((target - t_mean) ** 2) * m).sum() / cnt, 1e-6)
        err = target - val
        e_mean = (err * m).sum() / cnt
        var_e = (((err - e_mean) ** 2) * m).sum() / cnt
        return 1.0 - var_e / var_t

    return masked_ev(g_sh), masked_ev(z), valid_frac, z


def compute_castle_diagnostics(adv_raw, cap_grid, own_post, done, z_term, horizon=HOLD_HORIZON):
    non_term_cap = cap_grid & (~done[:, :, None, None])
    is_cap = j.any(non_term_cap, axis=(2, 3))
    cap_f = is_cap.astype(j.float32)
    cap_frames = cap_f.sum()
    cap_adv_sum = (adv_raw * cap_f).sum()
    cap_adv_pos = ((adv_raw > 0.0).astype(j.float32) * cap_f).sum()

    T = adv_raw.shape[0]
    if T > horizon:
        valid_cap = non_term_cap[:T - horizon]
        done_cs = j.cumsum(done.astype(j.int32), axis=0)
        no_done_h = (done_cs[horizon:] - done_cs[:T - horizon]) == 0
        held_alive = own_post[horizon:]
        won_early = (z_term[:T - horizon] > 0.0)[:, :, None, None]
        held_h = j.where(no_done_h[:, :, None, None], held_alive, won_early)
        hold_n = valid_cap.astype(j.float32).sum()
        hold_ok = (valid_cap & held_h).astype(j.float32).sum()
        alive_mask = valid_cap & no_done_h[:, :, None, None]
        alive_n = alive_mask.astype(j.float32).sum()
        alive_ok = (alive_mask & held_alive).astype(j.float32).sum()
    else:
        hold_n = hold_ok = alive_n = alive_ok = j.float32(0.0)

    return is_cap, j.stack([cap_frames, cap_adv_sum, cap_adv_pos, hold_ok, hold_n, alive_ok, alive_n])


def schedule_phase_for_warmup(it):
    """Exact league-aligned warmup: 55% sym + 25% fast + 20% macro."""
    slot = it % 20
    if slot in FAST_SLOTS:
        return 'warmup_fast'
    if slot in MACRO_SLOTS:
        return 'warmup_macro'
    return 'warmup_sym'


def schedule_phase_for_ppo(ppo_it, pool_every, use_pool_slot=True):
    """Exact 20-iter league cycle: 40% sym, 25% fast, 20% macro, 15% opp pool."""
    slot = ppo_it % 20
    if slot in FAST_SLOTS:
        return 'ppo_fast'
    if slot in MACRO_SLOTS:
        return 'ppo_macro'
    pool_ready = use_pool_slot and (pool_every > 0) and (ppo_it > pool_every)
    if pool_ready and slot in OPP_SLOTS:
        return 'ppo_opp'
    return 'ppo_sym'


def compute_aux_weight(ppo_it, ppo_iters, aux_start, aux_end, anneal_frac):
    prog = min(1.0, (ppo_it - 1) / max(1, ppo_iters - 1))
    aux_prog = min(1.0, prog / max(anneal_frac, 1e-6)) if anneal_frac > 0 else 1.0
    return aux_start + (aux_end - aux_start) * aux_prog


def compute_total_ppo_steps(iters, critic_warmup, pool_every, K_sym, K_opp, eff_batch):
    ppo_iters = max(1, iters - critic_warmup)
    counts = {'ppo_sym': 0, 'ppo_fast': 0, 'ppo_macro': 0, 'ppo_opp': 0}
    for p in range(1, ppo_iters + 1):
        counts[schedule_phase_for_ppo(p, pool_every, use_pool_slot=True)] += 1
    n_sym = counts['ppo_sym']
    n_asym = counts['ppo_fast'] + counts['ppo_macro'] + counts['ppo_opp']
    total_steps = max(1, n_sym * (K_sym // eff_batch) + n_asym * (K_opp // eff_batch))
    return total_steps, counts


def safe_ratio(num, den):
    return round(float(num) / float(den), 4) if float(den) > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True, help='Stage 2A champion .npz (also used as gentle KL anchor)')
    ap.add_argument('--fast-boss', required=True, help='Frozen fast-rush brother .npz (e.g. rl01_stream/latest_ema.npz)')
    ap.add_argument('--macro-boss', required=True, help='Frozen Stage 2A macro brother .npz (e.g. rl04_macro/latest_ema.npz)')
    ap.add_argument('--run', default='rl04_league_sparse')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--envs', type=int, default=256)
    ap.add_argument('--steps', type=int, default=256)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--keep-frac', type=float, default=0.50)
    ap.add_argument('--gae-lambda', type=float, default=0.95)
    ap.add_argument('--critic-warmup', type=int, default=15)
    ap.add_argument('--iters', type=int, default=1500)
    ap.add_argument('--stop-at', type=int, default=0)
    ap.add_argument('--limit', type=int, default=1500)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--lr-end', type=float, default=3e-6)
    ap.add_argument('--critic-lr', type=float, default=8e-5)
    ap.add_argument('--kl-start', type=float, default=0.005)
    ap.add_argument('--kl-end', type=float, default=0.001)
    ap.add_argument('--ent-start', type=float, default=0.001)
    ap.add_argument('--ent-end', type=float, default=0.0003)
    ap.add_argument('--aux-start', type=float, default=1.0)
    ap.add_argument('--aux-end', type=float, default=0.0)
    ap.add_argument('--aux-anneal-frac', type=float, default=0.50)
    ap.add_argument('--pool-every', type=int, default=100)
    ap.add_argument('--pool-size', type=int, default=6)
    ap.add_argument('--opp-hold-iters', type=int, default=4)
    ap.add_argument('--eval-every', type=int, default=100)
    ap.add_argument('--eval-steps', type=int, default=768)
    ap.add_argument('--save-every', type=int, default=50)
    ap.add_argument('--export-every', type=int, default=50)
    ap.add_argument('--seed', type=int, default=97)
    args = ap.parse_args()

    device = jax.devices()[0]
    if jax.default_backend() != 'gpu' or 'NVIDIA' not in device.device_kind.upper():
        raise RuntimeError('NVIDIA CUDA GPU required')

    n = args.envs
    T = args.steps
    N_sym = 2 * n * T
    N_opp = n * T
    eff_batch = args.batch * args.accum
    gae_lam = float(args.gae_lambda)

    def align_k(total):
        k = max(eff_batch, int(round(total * args.keep_frac)))
        k = (k // eff_batch) * eff_batch
        return min(total, max(eff_batch, k))

    K_sym = align_k(N_sym)
    K_opp = align_k(N_opp)
    stop_iter = args.iters if args.stop_at <= 0 else min(args.stop_at, args.iters)

    run_dir = ROOT / 'runs' / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = run_dir / 'snapshots'
    snap_dir.mkdir(exist_ok=True)

    def resolve_path(p):
        pp = Path(p.strip())
        return pp if pp.is_absolute() else (ROOT / pp)

    init_path = resolve_path(args.init)
    fast_path = resolve_path(args.fast_boss)
    macro_path = resolve_path(args.macro_boss)

    init_weights = jax.tree.map(j.asarray, network.load(init_path))
    anchor = GenNet(init_weights)
    net = GenNet(jax.tree.map(j.copy, init_weights))
    ema = GenNet(jax.tree.map(j.copy, init_weights))
    fast_net = GenNet(jax.tree.map(j.asarray, network.load(fast_path)))
    macro_net = GenNet(jax.tree.map(j.asarray, network.load(macro_path)))

    corpus = Corpus(ROOT / 'corpus', check=False)
    data, meta = corpus.device()
    train_ids = j.asarray(corpus.splits['train'], dtype=j.int32)
    num_maps = int(train_ids.shape[0])

    ppo_iters = max(1, args.iters - args.critic_warmup)
    total_ppo_steps, sched_counts = compute_total_ppo_steps(
        args.iters, args.critic_warmup, args.pool_every, K_sym, K_opp, eff_batch
    )

    tx_critic = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(args.critic_lr, weight_decay=1e-2),
    )
    lr_sched = optax.cosine_decay_schedule(args.lr, total_ppo_steps, alpha=args.lr_end / max(args.lr, 1e-12))
    tx_ppo = optax.chain(
        optax.clip_by_global_norm(0.267),
        optax.adamw(lr_sched, weight_decay=1e-2),
    )
    opt_critic = tx_critic.init(net)
    opt_ppo = tx_ppo.init(net)

    val_mask = GenNet({k: (k in VALUE_KEYS) for k in net.weights})
    empty_mem = jax.tree.map(lambda a: j.broadcast_to(a, (2 * n, *a.shape)), blank())

    opp_seats = j.arange(n) % 2
    idx_net = 2 * j.arange(n) + opp_seats
    idx_opp = 2 * j.arange(n) + (1 - opp_seats)

    def reset_envs(key):
        k1, k2 = jax.random.split(key)
        pick = train_ids[jax.random.randint(k1, (n,), 0, num_maps)]
        d4 = jax.random.randint(k2, (n,), 0, 8)
        states, _, hs, ws = jax.vmap(init_one, (None, None, 0, 0))(data, meta, pick, d4)
        return states, hs, ws, empty_mem

    def see(states, hs, ws, mem):
        obs = jax.vmap(game.get_observations)(states)
        flat = jax.tree.map(lambda x: x.reshape(2 * n, *x.shape[2:]), obs)
        return jax.vmap(features)(flat, mem, j.repeat(hs, 2), j.repeat(ws, 2), j.arange(2 * n) % 2)

    @jax.jit
    def rollout_sym(net, carry, key, w_aux):
        def tick(c, k):
            states, hs, ws, mem, phi_prev = c
            inputs, mem_next = see(states, hs, ws, mem)
            logits, v_logits = net(*inputs, True)
            k1, k2 = jax.random.split(k)
            a = jax.random.categorical(k1, logits)
            lp = gather_logp(jax.nn.log_softmax(logits), a)
            val = expected_value(v_logits)

            act = jax.vmap(decode)(a).reshape(n, 2, 5)
            states_next, info = jax.vmap(lambda s, m: game.step(s, m, general_trade=True))(states, act)
            end = (info.winner >= 0) | (info.time >= args.limit)
            done = j.repeat(end, 2)
            win = j.repeat(info.winner, 2)
            r_term = j.where(done, j.where(win < 0, 0.0, j.where(win == j.arange(2 * n) % 2, 1.0, -1.0)), 0.0)

            phi_next = potential(states_next)
            r = j.where(done, r_term, w_aux * (phi_next - phi_prev))
            phi_carry = j.where(done, 0.0, phi_next)

            neu_c = (~states.ownership[:, 0]) & (~states.ownership[:, 1]) & states.castles
            cap0_g = neu_c & states_next.ownership[:, 0]
            cap1_g = neu_c & states_next.ownership[:, 1]
            cap_g = j.stack([cap0_g, cap1_g], axis=1).reshape(2 * n, 24, 24)
            own_post = states_next.ownership.reshape(2 * n, 24, 24)
            caps_step = (cap0_g.sum(axis=(1, 2)) + cap1_g.sum(axis=(1, 2))).astype(j.float32) * (~end)
            c0_pre = j.sum(states.ownership[:, 0] & states.castles, axis=(1, 2)).astype(j.float32) * end
            c1_pre = j.sum(states.ownership[:, 1] & states.castles, axis=(1, 2)).astype(j.float32) * end
            ep_ticks = end.astype(j.float32) * info.time.astype(j.float32)

            def do_reset(_):
                f_st, f_h, f_w, f_mem = reset_envs(k2)
                st_out = jax.tree.map(lambda a_, b_: j.where(end.reshape(-1, *([1] * (a_.ndim - 1))), a_, b_), f_st, states_next)
                h_out = j.where(end, f_h, hs)
                w_out = j.where(end, f_w, ws)
                m_out = jax.tree.map(lambda a_, b_: j.where(done.reshape(-1, *([1] * (a_.ndim - 1))), a_, b_), f_mem, mem_next)
                return st_out, h_out, w_out, m_out

            st_out, h_out, w_out, m_out = jax.lax.cond(
                end.any(), do_reset, lambda _: (states_next, hs, ws, mem_next), None
            )
            stored = tuple(y.astype(j.bfloat16) if y.dtype == j.float32 else y for y in inputs)
            return (st_out, h_out, w_out, m_out, phi_carry), (
                stored, a, lp, val, r, r_term, done, cap_g, own_post, caps_step, c0_pre + c1_pre, ep_ticks
            )

        c_out, (obs, a, lp, val, r, r_term, d, cap_g, own_post, caps, c_pre, ep_ticks) = jax.lax.scan(
            tick, carry, jax.random.split(key, T)
        )
        boot = expected_value(net(*see(c_out[0], c_out[1], c_out[2], c_out[3])[0], True)[1])
        adv_raw, ret = compute_gae(val, r, d, boot, gae_lam)

        var_ret = j.maximum(j.var(ret), 1e-6)
        gae_ev = 1.0 - j.var(ret - val) / var_ret
        vbias = j.mean(val - ret)
        shaped_mc_ev, term_mc_ev, mc_valid_frac, z_term = compute_mc_diagnostics(val, r, r_term, d)
        is_cap, cap_diag = compute_castle_diagnostics(adv_raw, cap_g, own_post, d, z_term)

        adv_norm = (adv_raw - adv_raw.mean()) / (adv_raw.std() + 1e-8)
        flat = jax.tree.map(lambda x: x.reshape(N_sym, *x.shape[2:]), (obs, a, lp, adv_norm, ret, is_cap))
        eps = d.sum() / 2.0
        stats = j.concatenate([
            j.stack([eps, gae_ev, shaped_mc_ev, term_mc_ev, mc_valid_frac, vbias, caps.sum(), c_pre.sum(), ep_ticks.sum()]),
            cap_diag,
        ])
        return c_out, flat, stats

    @jax.jit
    def rollout_vs_opp(net, opp, carry, key, w_aux):
        def tick(c, k):
            states, hs, ws, mem, phi_prev = c
            inputs, mem_next = see(states, hs, ws, mem)
            in_net = jax.tree.map(lambda x: x[idx_net], inputs)
            in_opp = jax.tree.map(lambda x: x[idx_opp], inputs)
            logits_net, v_net = net(*in_net, True)
            logits_opp, _ = opp(*in_opp, True)
            k0, k1, k2 = jax.random.split(k, 3)
            a_net = jax.random.categorical(k0, logits_net)
            a_opp = jax.random.categorical(k1, logits_opp)
            lp_net = gather_logp(jax.nn.log_softmax(logits_net), a_net)
            val_net = expected_value(v_net)

            a0 = j.where(opp_seats == 0, a_net, a_opp)
            a1 = j.where(opp_seats == 0, a_opp, a_net)
            a_both = j.stack([a0, a1], axis=1).reshape(2 * n)
            act = jax.vmap(decode)(a_both).reshape(n, 2, 5)
            states_next, info = jax.vmap(lambda s, m: game.step(s, m, general_trade=True))(states, act)
            end = (info.winner >= 0) | (info.time >= args.limit)
            done2 = j.repeat(end, 2)
            r_term = j.where(end, j.where(info.winner < 0, 0.0, j.where(info.winner == opp_seats, 1.0, -1.0)), 0.0)

            phi_all = potential(states_next)
            phi_next = phi_all[idx_net]
            r_net = j.where(end, r_term, w_aux * (phi_next - phi_prev))
            phi_carry = j.where(end, 0.0, phi_next)

            neu_c = (~states.ownership[:, 0]) & (~states.ownership[:, 1]) & states.castles
            cap0_g = neu_c & states_next.ownership[:, 0]
            cap1_g = neu_c & states_next.ownership[:, 1]
            sel = opp_seats[:, None, None] == 0
            cap_net_g = j.where(sel, cap0_g, cap1_g)
            cap_opp_g = j.where(sel, cap1_g, cap0_g)
            own_post_net = j.where(sel, states_next.ownership[:, 0], states_next.ownership[:, 1])
            cap_net_cnt = cap_net_g.sum(axis=(1, 2)).astype(j.float32) * (~end)
            cap_opp_cnt = cap_opp_g.sum(axis=(1, 2)).astype(j.float32) * (~end)

            c0_pre = j.sum(states.ownership[:, 0] & states.castles, axis=(1, 2)).astype(j.float32) * end
            c1_pre = j.sum(states.ownership[:, 1] & states.castles, axis=(1, 2)).astype(j.float32) * end
            c_net_pre = j.where(opp_seats == 0, c0_pre, c1_pre)
            c_opp_pre = j.where(opp_seats == 0, c1_pre, c0_pre)

            def do_reset(_):
                f_st, f_h, f_w, f_mem = reset_envs(k2)
                st_out = jax.tree.map(lambda a_, b_: j.where(end.reshape(-1, *([1] * (a_.ndim - 1))), a_, b_), f_st, states_next)
                h_out = j.where(end, f_h, hs)
                w_out = j.where(end, f_w, ws)
                m_out = jax.tree.map(lambda a_, b_: j.where(done2.reshape(-1, *([1] * (a_.ndim - 1))), a_, b_), f_mem, mem_next)
                return st_out, h_out, w_out, m_out

            st_out, h_out, w_out, m_out = jax.lax.cond(
                end.any(), do_reset, lambda _: (states_next, hs, ws, mem_next), None
            )
            stored_net = tuple(y.astype(j.bfloat16) if y.dtype == j.float32 else y for y in in_net)
            wins_net = (end & (info.winner == opp_seats)).astype(j.float32)
            losses_net = (end & (info.winner == (1 - opp_seats))).astype(j.float32)
            ep_ticks = end.astype(j.float32) * info.time.astype(j.float32)
            return (st_out, h_out, w_out, m_out, phi_carry), (
                stored_net, a_net, lp_net, val_net, r_net, r_term, end,
                wins_net, losses_net, cap_net_g, own_post_net, cap_net_cnt, cap_opp_cnt, c_net_pre, c_opp_pre, ep_ticks
            )

        c_out, (obs, a, lp, val, r, r_term, d, wn, ln, cap_g, own_post, cn, co, cnp, cop, ep_ticks) = jax.lax.scan(
            tick, carry, jax.random.split(key, T)
        )
        in_boot = jax.tree.map(lambda x: x[idx_net], see(c_out[0], c_out[1], c_out[2], c_out[3])[0])
        boot = expected_value(net(*in_boot, True)[1])
        adv_raw, ret = compute_gae(val, r, d, boot, gae_lam)

        var_ret = j.maximum(j.var(ret), 1e-6)
        gae_ev = 1.0 - j.var(ret - val) / var_ret
        vbias = j.mean(val - ret)
        shaped_mc_ev, term_mc_ev, mc_valid_frac, z_term = compute_mc_diagnostics(val, r, r_term, d)
        is_cap, cap_diag = compute_castle_diagnostics(adv_raw, cap_g, own_post, d, z_term)

        adv_norm = (adv_raw - adv_raw.mean()) / (adv_raw.std() + 1e-8)
        flat = jax.tree.map(lambda x: x.reshape(N_opp, *x.shape[2:]), (obs, a, lp, adv_norm, ret, is_cap))
        stats = j.concatenate([
            j.stack([
                d.sum(), gae_ev, shaped_mc_ev, term_mc_ev, mc_valid_frac, vbias,
                wn.sum(), ln.sum(), cn.sum(), co.sum(), cnp.sum(), cop.sum(), ep_ticks.sum()
            ]),
            cap_diag,
        ])
        return c_out, flat, stats

    @jax.jit
    def eval_vs_target(eval_net, target_net, key):
        k_init, k_scan = jax.random.split(key)
        init_carry = (*reset_envs(k_init), j.zeros((n,), j.float32), j.zeros((n,), j.float32))

        def tick(c, k):
            states, hs, ws, mem, cur_nc, cur_oc = c
            inputs, mem_next = see(states, hs, ws, mem)
            in_net = jax.tree.map(lambda x: x[idx_net], inputs)
            in_opp = jax.tree.map(lambda x: x[idx_opp], inputs)
            logits_net, _ = eval_net(*in_net, True)
            logits_opp, _ = target_net(*in_opp, True)
            k0, k1, k2 = jax.random.split(k, 3)
            a_net = jax.random.categorical(k0, logits_net)
            a_opp = jax.random.categorical(k1, logits_opp)

            a0 = j.where(opp_seats == 0, a_net, a_opp)
            a1 = j.where(opp_seats == 0, a_opp, a_net)
            a_both = j.stack([a0, a1], axis=1).reshape(2 * n)
            act = jax.vmap(decode)(a_both).reshape(n, 2, 5)
            states_next, info = jax.vmap(lambda s, m: game.step(s, m, general_trade=True))(states, act)
            end = (info.winner >= 0) | (info.time >= args.limit)
            done2 = j.repeat(end, 2)
            r_term = j.where(end, j.where(info.winner < 0, 0.0, j.where(info.winner == opp_seats, 1.0, -1.0)), 0.0)

            neu_c = (~states.ownership[:, 0]) & (~states.ownership[:, 1]) & states.castles
            cap0_g = neu_c & states_next.ownership[:, 0]
            cap1_g = neu_c & states_next.ownership[:, 1]
            sel = opp_seats[:, None, None] == 0
            cap_net_g = j.where(sel, cap0_g, cap1_g)
            cap_opp_g = j.where(sel, cap1_g, cap0_g)
            own_post_net = j.where(sel, states_next.ownership[:, 0], states_next.ownership[:, 1])
            cap_net_cnt = cap_net_g.sum(axis=(1, 2)).astype(j.float32) * (~end)
            cap_opp_cnt = cap_opp_g.sum(axis=(1, 2)).astype(j.float32) * (~end)

            nc_acc = cur_nc + cap_net_cnt
            oc_acc = cur_oc + cap_opp_cnt
            done_nc = nc_acc * end
            done_oc = oc_acc * end
            next_nc = j.where(end, 0.0, nc_acc)
            next_oc = j.where(end, 0.0, oc_acc)

            c0_pre = j.sum(states.ownership[:, 0] & states.castles, axis=(1, 2)).astype(j.float32) * end
            c1_pre = j.sum(states.ownership[:, 1] & states.castles, axis=(1, 2)).astype(j.float32) * end
            c_net_pre = j.where(opp_seats == 0, c0_pre, c1_pre)
            c_opp_pre = j.where(opp_seats == 0, c1_pre, c0_pre)

            def do_reset(_):
                f_st, f_h, f_w, f_mem = reset_envs(k2)
                st_out = jax.tree.map(lambda a_, b_: j.where(end.reshape(-1, *([1] * (a_.ndim - 1))), a_, b_), f_st, states_next)
                h_out = j.where(end, f_h, hs)
                w_out = j.where(end, f_w, ws)
                m_out = jax.tree.map(lambda a_, b_: j.where(done2.reshape(-1, *([1] * (a_.ndim - 1))), a_, b_), f_mem, mem_next)
                return st_out, h_out, w_out, m_out

            st_out, h_out, w_out, m_out = jax.lax.cond(
                end.any(), do_reset, lambda _: (states_next, hs, ws, mem_next), None
            )
            wins_net = end & (info.winner == opp_seats)
            losses_net = end & (info.winner == (1 - opp_seats))
            lt600 = end & (info.time < 600)
            ge600 = end & (info.time >= 600)
            ep_ticks = end.astype(j.float32) * info.time.astype(j.float32)
            row_stats = j.stack([
                end.astype(j.float32).sum(),
                wins_net.astype(j.float32).sum(),
                losses_net.astype(j.float32).sum(),
                (wins_net & lt600).astype(j.float32).sum(),
                lt600.astype(j.float32).sum(),
                (wins_net & ge600).astype(j.float32).sum(),
                ge600.astype(j.float32).sum(),
                done_nc.sum(),
                done_oc.sum(),
                c_net_pre.sum(),
                c_opp_pre.sum(),
                ep_ticks.sum(),
            ])
            return (st_out, h_out, w_out, m_out, next_nc, next_oc), (row_stats, end, r_term, cap_net_g, own_post_net)

        _, (per_t, end_seq, r_term_seq, cap_seq, own_seq) = jax.lax.scan(
            tick, init_carry, jax.random.split(k_scan, args.eval_steps)
        )
        zeros = j.zeros_like(r_term_seq[0])
        _, z_seq = jax.lax.scan(
            lambda z_next, x: (j.where(x[1], x[0], z_next), j.where(x[1], x[0], z_next)),
            zeros,
            (r_term_seq, end_seq),
            reverse=True,
        )
        _, cap_diag = compute_castle_diagnostics(j.zeros_like(r_term_seq), cap_seq, own_seq, end_seq, z_seq)
        return j.concatenate([per_t.sum(axis=0), cap_diag[3:7]])

    def make_critic_update(total_n, K):
        num_steps = K // eff_batch

        def v_loss(n_, mb):
            obs, _, _, _, ret, _ = mb
            _, v = n_(*obs, True)
            return value_loss(v, ret)

        @jax.jit(donate_argnums=(0, 1))
        def update_critic(net, state, flat, key):
            perm = jax.random.permutation(key, total_n)[:K].reshape(num_steps, args.accum, args.batch)

            def outer(c, step_idx):
                net, state = c

                def micro(g_acc, idx):
                    mb = jax.tree.map(lambda x: x[idx], flat)
                    l, g = jax.value_and_grad(v_loss)(net, mb)
                    return jax.tree.map(j.add, g_acc, g), l

                zero_g = jax.tree.map(j.zeros_like, net)
                g_sum, ls = jax.lax.scan(micro, zero_g, step_idx)
                grad = jax.tree.map(lambda g, keep: (g / args.accum) if keep else j.zeros_like(g), g_sum, val_mask)
                updates, state = tx_critic.update(grad, state, net)
                updates = jax.tree.map(lambda u, keep: u if keep else j.zeros_like(u), updates, val_mask)
                net = eqx.apply_updates(net, updates)
                return (net, state), ls.mean()

            return jax.lax.scan(outer, (net, state), perm)

        return update_critic

    def make_ppo_update(total_n, K):
        num_steps = K // eff_batch

        def ppo_loss(n_, anchor_, mb, kl_c, ent_c):
            obs, a, old_lp, adv, ret, _ = mb
            logits, v = n_(*obs, True)
            lp = jax.nn.log_softmax(logits)
            log_ratio = gather_logp(lp, a) - old_lp
            ratio = j.exp(j.clip(log_ratio, -10.0, 10.0))
            pi = -j.minimum(ratio * adv, j.clip(ratio, 0.8, 1.2) * adv).mean()
            vl = value_loss(v, ret)
            ref_lp = jax.nn.log_softmax(anchor_(*obs, True)[0])
            probs = j.exp(lp)
            kl = (probs * (lp - ref_lp)).sum(-1).mean()
            ent = -(probs * lp).sum(-1).mean()
            approx_kl = (0.5 * (log_ratio ** 2)).mean()
            clip_frac = (j.abs(ratio - 1.0) > 0.2).mean()
            total = pi + 0.5 * vl + kl_c * kl - ent_c * ent
            return total, j.stack([pi, vl, kl, ent, approx_kl, clip_frac])

        @jax.jit(donate_argnums=(0, 1, 2))
        def update_ppo(net, ema, state, anchor_, flat, key, kl_c, ent_c):
            sel_idx = jax.random.permutation(key, total_n)[:K]
            is_cap_flat = flat[5].astype(j.float32)
            cap_kept = is_cap_flat[sel_idx].sum()
            cap_total = is_cap_flat.sum()
            perm = sel_idx.reshape(num_steps, args.accum, args.batch)

            def outer(c, step_idx):
                net, ema, state = c

                def micro(g_acc, idx):
                    mb = jax.tree.map(lambda x: x[idx], flat)
                    (_, m), g = jax.value_and_grad(ppo_loss, has_aux=True)(net, anchor_, mb, kl_c, ent_c)
                    return jax.tree.map(j.add, g_acc, g), m

                zero_g = jax.tree.map(j.zeros_like, net)
                g_sum, ms = jax.lax.scan(micro, zero_g, step_idx)
                grad = jax.tree.map(lambda g: g / args.accum, g_sum)
                gnorm = optax.global_norm(grad)
                updates, state = tx_ppo.update(grad, state, net)
                net = eqx.apply_updates(net, updates)
                ema = optax.incremental_update(net, ema, 0.001)
                return (net, ema, state), j.concatenate([ms.mean(0), gnorm[None]])

            (net, ema, state), ustats = jax.lax.scan(outer, (net, ema, state), perm)
            return (net, ema, state), ustats, j.stack([cap_kept, cap_total])

        return update_ppo

    upd_critic_sym = make_critic_update(N_sym, K_sym)
    upd_critic_opp = make_critic_update(N_opp, K_opp)
    upd_ppo_sym = make_ppo_update(N_sym, K_sym)
    upd_ppo_opp = make_ppo_update(N_opp, K_opp)
    reset_envs_jit = jax.jit(reset_envs)

    key = jax.random.PRNGKey(args.seed)
    key, k_sym, k_fast, k_macro, k_opp = jax.random.split(key, 5)
    carry_sym = (*reset_envs_jit(k_sym), j.zeros((2 * n,), j.float32))
    carry_fast = (*reset_envs_jit(k_fast), j.zeros((n,), j.float32))
    carry_macro = (*reset_envs_jit(k_macro), j.zeros((n,), j.float32))
    carry_opp = (*reset_envs_jit(k_opp), j.zeros((n,), j.float32))

    opp_pool = []
    start_iter = 0
    cur_opp_idx = -1
    opp_hold_rem = 0
    rng_np = np.random.default_rng(args.seed)

    ckpt_path = run_dir / 'latest.eqx'
    state_path = run_dir / 'train_state.json'
    cfg_path = run_dir / 'config.json'

    if args.resume:
        start_iter, net, ema, opt_critic, opt_ppo, key, carry_sym, carry_fast, carry_macro, carry_opp = eqx.tree_deserialise_leaves(
            ckpt_path, (start_iter, net, ema, opt_critic, opt_ppo, key, carry_sym, carry_fast, carry_macro, carry_opp)
        )
        start_iter = int(start_iter)
        for p in [f for f in sorted(snap_dir.glob('ema_*.npz')) if int(f.stem[4:]) <= start_iter][-args.pool_size:]:
            opp_pool.append(network.load(p))
        if state_path.exists():
            st = json.loads(state_path.read_text())
            cur_opp_idx = int(st['cur_opp_idx'])
            opp_hold_rem = int(st['opp_hold_rem'])
            if 'rng_np_state' in st:
                rng_np.bit_generator.state = st['rng_np_state']
        print(f"[RESUME] start_iter={start_iter} -> stop_iter={stop_iter}/{args.iters} | pool={len(opp_pool)}", flush=True)
    else:
        cfg_path.write_text(json.dumps(vars(args), indent=2))

    cur_opp_net = GenNet(jax.tree.map(j.asarray, opp_pool[cur_opp_idx])) if (0 <= cur_opp_idx < len(opp_pool)) else None

    print(
        f"Stage 2B League | init={init_path.name} | fast={fast_path.name} | macro={macro_path.name} | "
        f"envs={n}x{T} uniform K={K_sym}/{K_opp} | aux={args.aux_start}->{args.aux_end}(frac={args.aux_anneal_frac}) | "
        f"lr={args.lr}->{args.lr_end} kl={args.kl_start}->{args.kl_end} ent={args.ent_start}->{args.ent_end} | "
        f"sched={sched_counts} steps={total_ppo_steps} | stop_at={stop_iter}/{args.iters}",
        flush=True,
    )

    def log_row(row):
        s = json.dumps(row, allow_nan=False)
        print(s, flush=True)
        with (run_dir / 'metrics.jsonl').open('a') as f:
            f.write(s + '\n')

    def save_full_state(it_now):
        export_npz(run_dir / 'latest_ema.npz', ema)
        export_npz(run_dir / 'latest_raw.npz', net)
        save_ckpt(ckpt_path, (it_now, net, ema, opt_critic, opt_ppo, key, carry_sym, carry_fast, carry_macro, carry_opp))
        state_path.write_text(json.dumps(dict(
            iter=it_now,
            cur_opp_idx=cur_opp_idx,
            opp_hold_rem=opp_hold_rem,
            pool_len=len(opp_pool),
            rng_np_state=rng_np.bit_generator.state,
        ), indent=2))

    def unpack_cap_diag(vec, kept_pair=None):
        c_frames, c_adv_s, c_pos, h_ok, h_n, ha_ok, ha_n = [float(x) for x in vec]
        out = dict(
            cap_frames=int(round(c_frames)),
            cap_adv_raw_mean=safe_ratio(c_adv_s, c_frames),
            cap_adv_pos_frac=safe_ratio(c_pos, c_frames),
            cap_hold100_rate=safe_ratio(h_ok, h_n),
            cap_hold100_n=int(round(h_n)),
            cap_hold100_alive_rate=safe_ratio(ha_ok, ha_n),
            cap_hold100_alive_n=int(round(ha_n)),
        )
        if kept_pair is not None:
            out['cap_keep_frac'] = safe_ratio(kept_pair[0], kept_pair[1])
        return out

    def run_league_eval(it_now, eval_key):
        k_f, k_m = jax.random.split(eval_key)
        for bench_name, target, bk in (('fast', fast_net, k_f), ('macro', macro_net, k_m)):
            for mtag, model in (('raw', net), ('ema', ema)):
                te0 = time.perf_counter()
                es = np.asarray(eval_vs_target(model, target, bk))
                esec = time.perf_counter() - te0
                eeps = max(1.0, float(es[0]))
                ew, el = float(es[1]), float(es[2])
                log_row(dict(
                    iter=it_now, phase=f'eval_{bench_name}_{mtag}', sec=round(esec, 3),
                    eval_episodes=int(round(es[0])),
                    eval_avg_len=round(float(es[11]) / eeps, 1),
                    eval_w=int(round(ew)), eval_l=int(round(el)),
                    eval_d=int(round(es[0] - ew - el)),
                    eval_wr=round(ew / max(1.0, ew + el), 4),
                    eval_wr_lt600=safe_ratio(es[3], es[4]),
                    eval_n_lt600=int(round(es[4])),
                    eval_wr_ge600=safe_ratio(es[5], es[6]),
                    eval_n_ge600=int(round(es[6])),
                    eval_net_caps_ep=round(float(es[7]) / eeps, 3),
                    eval_opp_caps_ep=round(float(es[8]) / eeps, 3),
                    eval_net_c_pre=round(float(es[9]) / eeps, 3),
                    eval_opp_c_pre=round(float(es[10]) / eeps, 3),
                    eval_cap_hold100_rate=safe_ratio(es[12], es[13]),
                    eval_cap_hold100_n=int(round(es[13])),
                    eval_cap_hold100_alive_rate=safe_ratio(es[14], es[15]),
                    eval_cap_hold100_alive_n=int(round(es[15])),
                ))

    if start_iter >= stop_iter:
        print(f"[NOOP] Already at start_iter={start_iter} >= stop_iter={stop_iter}/{args.iters}.", flush=True)
        return

    for it in range(start_iter + 1, stop_iter + 1):
        t0 = time.perf_counter()
        key, k_roll, k_upd, k_eval = jax.random.split(key, 4)

        if it <= args.critic_warmup:
            w_aux = float(args.aux_start)
            wphase = schedule_phase_for_warmup(it)
            if wphase in ('warmup_fast', 'warmup_macro'):
                is_fast = (wphase == 'warmup_fast')
                target = fast_net if is_fast else macro_net
                carry_in = carry_fast if is_fast else carry_macro
                carry_out, flat, rstats = rollout_vs_opp(net, target, carry_in, k_roll, j.float32(w_aux))
                if is_fast:
                    carry_fast = carry_out
                else:
                    carry_macro = carry_out
                (net, opt_critic), vls = upd_critic_opp(net, opt_critic, flat, k_upd)
                ema = jax.tree.map(j.copy, net)
                jax.block_until_ready((net, vls))
                sec = time.perf_counter() - t0
                rs = np.asarray(rstats)
                eps = max(1.0, float(rs[0]))
                w0, l0 = float(rs[6]), float(rs[7])
                row = dict(
                    iter=it, phase=wphase, w_aux=round(w_aux, 4),
                    sec=round(sec, 3), env_sps=round(n * T / sec, 1), episodes=int(round(rs[0])),
                    avg_len=round(float(rs[12]) / eps, 1),
                    win_rate=round(w0 / max(1.0, w0 + l0), 4), w=int(round(w0)), l=int(round(l0)),
                    net_caps_ep=round(float(rs[8]) / eps, 3), opp_caps_ep=round(float(rs[9]) / eps, 3),
                    val_loss=float(np.mean(vls)),
                    gae_ev=round(float(rs[1]), 4), shaped_mc_ev=round(float(rs[2]), 4),
                    terminal_mc_ev=round(float(rs[3]), 4), mc_valid_frac=round(float(rs[4]), 4),
                    vbias=round(float(rs[5]), 4),
                )
                row.update(unpack_cap_diag(rs[13:20]))
                log_row(row)
            else:
                carry_sym, flat, rstats = rollout_sym(net, carry_sym, k_roll, j.float32(w_aux))
                (net, opt_critic), vls = upd_critic_sym(net, opt_critic, flat, k_upd)
                ema = jax.tree.map(j.copy, net)
                jax.block_until_ready((net, vls))
                sec = time.perf_counter() - t0
                rs = np.asarray(rstats)
                eps = max(1.0, float(rs[0]))
                row = dict(
                    iter=it, phase='warmup_sym', w_aux=round(w_aux, 4),
                    sec=round(sec, 3), env_sps=round(n * T / sec, 1), episodes=int(round(rs[0])),
                    avg_len=round(float(rs[8]) / eps, 1),
                    caps_ep=round(float(rs[6]) / (2.0 * eps), 3),
                    c_pre=round(float(rs[7]) / (2.0 * eps), 3),
                    val_loss=float(np.mean(vls)),
                    gae_ev=round(float(rs[1]), 4), shaped_mc_ev=round(float(rs[2]), 4),
                    terminal_mc_ev=round(float(rs[3]), 4), mc_valid_frac=round(float(rs[4]), 4),
                    vbias=round(float(rs[5]), 4),
                )
                row.update(unpack_cap_diag(rs[9:16]))
                log_row(row)
        else:
            ppo_it = it - args.critic_warmup
            prog = min(1.0, (ppo_it - 1) / max(1, ppo_iters - 1))
            kl_c = args.kl_start + (args.kl_end - args.kl_start) * min(1.0, prog / 0.6)
            ent_c = args.ent_start + (args.ent_end - args.ent_start) * prog
            w_aux = compute_aux_weight(ppo_it, ppo_iters, args.aux_start, args.aux_end, args.aux_anneal_frac)
            phase = schedule_phase_for_ppo(ppo_it, args.pool_every, use_pool_slot=(len(opp_pool) > 0))

            if phase in ('ppo_fast', 'ppo_macro', 'ppo_opp'):
                extra = {}
                if phase == 'ppo_fast':
                    carry_fast, flat, rstats = rollout_vs_opp(net, fast_net, carry_fast, k_roll, j.float32(w_aux))
                elif phase == 'ppo_macro':
                    carry_macro, flat, rstats = rollout_vs_opp(net, macro_net, carry_macro, k_roll, j.float32(w_aux))
                else:
                    if cur_opp_net is None or opp_hold_rem <= 0 or cur_opp_idx >= len(opp_pool):
                        cur_opp_idx = int(rng_np.integers(len(opp_pool)))
                        cur_opp_net = GenNet(jax.tree.map(j.asarray, opp_pool[cur_opp_idx]))
                        opp_hold_rem = max(1, args.opp_hold_iters)
                    opp_hold_rem -= 1
                    extra = dict(opp_idx=cur_opp_idx, opp_hold_rem=opp_hold_rem, pool_len=len(opp_pool))
                    carry_opp, flat, rstats = rollout_vs_opp(net, cur_opp_net, carry_opp, k_roll, j.float32(w_aux))

                (net, ema, opt_ppo), ustats, kept = upd_ppo_opp(
                    net, ema, opt_ppo, anchor, flat, k_upd, j.float32(kl_c), j.float32(ent_c)
                )
                jax.block_until_ready((net, ustats))
                sec = time.perf_counter() - t0
                rs, us, kp = np.asarray(rstats), np.asarray(ustats).mean(0), np.asarray(kept)
                eps = max(1.0, float(rs[0]))
                w0, l0 = float(rs[6]), float(rs[7])
                row = dict(
                    iter=it, phase=phase, **extra, w_aux=round(w_aux, 4),
                    sec=round(sec, 3), env_sps=round(n * T / sec, 1), episodes=int(round(rs[0])),
                    avg_len=round(float(rs[12]) / eps, 1),
                    win_rate=round(w0 / max(1.0, w0 + l0), 4), w=int(round(w0)), l=int(round(l0)),
                    net_caps_ep=round(float(rs[8]) / eps, 3), opp_caps_ep=round(float(rs[9]) / eps, 3),
                    net_c_pre=round(float(rs[10]) / eps, 3), opp_c_pre=round(float(rs[11]) / eps, 3),
                    gae_ev=round(float(rs[1]), 4), shaped_mc_ev=round(float(rs[2]), 4),
                    terminal_mc_ev=round(float(rs[3]), 4), mc_valid_frac=round(float(rs[4]), 4),
                    vbias=round(float(rs[5]), 4),
                    kl_c=round(kl_c, 5), ent_c=round(ent_c, 5),
                    pi=float(us[0]), vl=float(us[1]), kl=float(us[2]),
                    ent=float(us[3]), approx_kl=float(us[4]), clip=float(us[5]), gnorm=float(us[6]),
                )
                row.update(unpack_cap_diag(rs[13:20], kp))
                log_row(row)
            else:
                carry_sym, flat, rstats = rollout_sym(net, carry_sym, k_roll, j.float32(w_aux))
                (net, ema, opt_ppo), ustats, kept = upd_ppo_sym(
                    net, ema, opt_ppo, anchor, flat, k_upd, j.float32(kl_c), j.float32(ent_c)
                )
                jax.block_until_ready((net, ustats))
                sec = time.perf_counter() - t0
                rs, us, kp = np.asarray(rstats), np.asarray(ustats).mean(0), np.asarray(kept)
                eps = max(1.0, float(rs[0]))
                row = dict(
                    iter=it, phase='ppo_sym', w_aux=round(w_aux, 4),
                    sec=round(sec, 3), env_sps=round(n * T / sec, 1), episodes=int(round(rs[0])),
                    avg_len=round(float(rs[8]) / eps, 1),
                    caps_ep=round(float(rs[6]) / (2.0 * eps), 3),
                    c_pre=round(float(rs[7]) / (2.0 * eps), 3),
                    gae_ev=round(float(rs[1]), 4), shaped_mc_ev=round(float(rs[2]), 4),
                    terminal_mc_ev=round(float(rs[3]), 4), mc_valid_frac=round(float(rs[4]), 4),
                    vbias=round(float(rs[5]), 4),
                    kl_c=round(kl_c, 5), ent_c=round(ent_c, 5),
                    pi=float(us[0]), vl=float(us[1]), kl=float(us[2]),
                    ent=float(us[3]), approx_kl=float(us[4]), clip=float(us[5]), gnorm=float(us[6]),
                )
                row.update(unpack_cap_diag(rs[9:16], kp))
                log_row(row)

            if args.pool_every > 0 and ppo_it % args.pool_every == 0:
                opp_pool.append(jax.device_get(ema.weights))
                if len(opp_pool) > args.pool_size:
                    opp_pool.pop(0)
                    if cur_opp_idx > 0:
                        cur_opp_idx -= 1
                    else:
                        opp_hold_rem = 0
                export_npz(snap_dir / f'ema_{it:05d}.npz', ema)

        del flat

        if args.eval_every > 0 and (it % args.eval_every == 0 or it == stop_iter):
            run_league_eval(it, k_eval)

        if it % args.save_every == 0 or it == stop_iter:
            save_full_state(it)
        elif it % args.export_every == 0:
            export_npz(run_dir / 'latest_ema.npz', ema)
            export_npz(run_dir / 'latest_raw.npz', net)


if __name__ == '__main__':
    main()
