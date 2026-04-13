import os
import pickle
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import CoTDNDataset, collate_fn
from models.transition_phi import build_transition_phi_topk
from models.CoTDN_model import CoTDNTowerUserCatTimeEffect
from metrics.ranking_metrics import evaluate_main_metrics
from metrics.template_metrics import evaluate_template_metrics
from metrics.gate_metrics import evaluate_gate_stats
from utils.logger import setup_logger
from utils.io_utils import build_poi_cat_ids, parse_float_list


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--save_path", type=str, default="CoTDN_gatedB_phi_periodgate.pth")
    ap.add_argument("--log_dir", type=str, default="logs")

    ap.add_argument("--seq_len", type=int, default=50)
    ap.add_argument("--hist_len", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--early_stop", type=int, default=5)

    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--attn_dim", type=int, default=64)
    ap.add_argument("--num_heads", type=int, default=4)

    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--bias_dim", type=int, default=64)

    ap.add_argument("--time_mode", type=str, default="time_slot",
                    choices=["auto", "hour_weekday", "hour_only", "time_slot"])
    ap.add_argument("--time_slots", type=int, default=12)

    ap.add_argument("--n_periods", type=int, default=4, help="Number of coarse periods per day for factorized gate.")
    ap.add_argument("--use_phi", action="store_true", help="Enable Φ(last_poi) transition prior.")
    ap.add_argument("--phi_topk", type=int, default=200, help="Top-K outgoing transitions per src POI.")
    ap.add_argument("--phi_smoothing", type=float, default=1e-6, help="Additive smoothing for transition probs.")
    ap.add_argument("--eta_phi", type=float, default=0.1, help="Initial eta_phi (learnable).")
    ap.add_argument("--phi_use_log", action="store_true", help="If set, store Φ as log-prob (recommended).")

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2025)

    ap.add_argument("--use_gatedB_train", action="store_true",
                    help="If set, training optimizes gatedB score directly.")
    ap.add_argument("--lambda_global", type=float, default=1.0,
                    help="Global scale for subtraction.")
    ap.add_argument("--beta_gate", type=float, default=0.0,
                    help="Optional regularizer: beta * mean(lambda_gate).")
    ap.add_argument("--gate_floor", type=float, default=0.02,
                    help="Lower bound for lambda_gate.")
    ap.add_argument("--beta_entropy", type=float, default=0.0,
                    help="Entropy regularizer on lambda_gate.")
    ap.add_argument("--lambda_sweep", type=str, default="",
                    help="Optional sweep for fixed schemeB: e.g. '0,0.25,0.5,0.75,1.0'.")

    ap.add_argument("--template_k", type=int, default=50)
    ap.add_argument("--export_template_csv", action="store_true")
    ap.add_argument("--export_gate_csv", action="store_true")

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    log_f = setup_logger(args.log_dir)
    try:
        meta_path = os.path.join(args.data_dir, "tsmc_meta.pkl")
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        n_users = int(meta["n_users"])
        n_pois = int(meta["n_pois"])
        n_cats = int(meta["n_cats"])
        print(f"[meta] users={n_users}, pois={n_pois}, cats={n_cats}")

        train_df = pd.read_parquet(os.path.join(args.data_dir, "train.parquet"))
        val_df = pd.read_parquet(os.path.join(args.data_dir, "val.parquet"))
        test_df = pd.read_parquet(os.path.join(args.data_dir, "test.parquet"))

        print(f"[data] train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
        print(f"[data] columns={list(train_df.columns)}")

        phi_idx, phi_val = None, None
        if args.use_phi:
            print(f"[phi] building Φ from train transitions: topk={args.phi_topk}, smoothing={args.phi_smoothing}, log={args.phi_use_log}")
            phi_idx, phi_val = build_transition_phi_topk(
                train_df=train_df,
                n_pois=n_pois,
                topk=args.phi_topk,
                smoothing=args.phi_smoothing,
                use_log=args.phi_use_log,
            )

        train_ds = CoTDNDataset(train_df, seq_len=args.seq_len, hist_len=args.hist_len,
                                time_mode=args.time_mode, time_slots=args.time_slots, n_periods=args.n_periods, mode="train")
        val_ds = CoTDNDataset(val_df, seq_len=args.seq_len, hist_len=args.hist_len,
                              time_mode=train_ds.time_mode, time_slots=args.time_slots, n_periods=args.n_periods, mode="val")
        test_ds = CoTDNDataset(test_df, seq_len=args.seq_len, hist_len=args.hist_len,
                               time_mode=train_ds.time_mode, time_slots=args.time_slots, n_periods=args.n_periods, mode="test")

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)

        poi_cat_ids = build_poi_cat_ids(args.data_dir, n_pois=n_pois)

        model = CoTDNTowerUserCatTimeEffect(
            n_users=n_users, n_pois=n_pois, n_cats=n_cats,
            embed_dim=args.embed_dim, hidden_dim=args.hidden_dim,
            attn_dim=args.attn_dim, num_heads=args.num_heads,
            time_mode=train_ds.time_mode, time_slots=args.time_slots,
            gamma=args.gamma, alpha=args.alpha, bias_dim=args.bias_dim,
            gate_floor=args.gate_floor,
            n_periods=args.n_periods,
            use_phi=args.use_phi,
            phi_topk=args.phi_topk,
            eta_phi_init=args.eta_phi,
            phi_idx=phi_idx,
            phi_val=phi_val,
            poi_cat_ids=poi_cat_ids,
        ).to(device)

        optim = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="max", patience=3, factor=0.5)

        best = -1.0
        patience = 0

        train_mode = "gatedB" if args.use_gatedB_train else "full"
        print(f"[train] train_mode={train_mode}, lambda_global={args.lambda_global}, beta_gate={args.beta_gate}, beta_entropy={args.beta_entropy}, gate_floor={args.gate_floor}, alpha={args.alpha}")
        print(f"[train] use_phi={args.use_phi}, phi_topk={args.phi_topk}, eta_phi_init={args.eta_phi}, n_periods={args.n_periods}")

        select_mode = "gatedB" if args.use_gatedB_train else "full"
        print(f"[select] model selection uses {select_mode} Recall@10 on val")

        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss, total_main, total_t, total_gate, total_ent = 0.0, 0.0, 0.0, 0.0, 0.0
            n_steps = 0

            for batch in tqdm(train_loader, desc=f"Train e{epoch}", leave=False):
                if batch is None:
                    continue
                batch = {k: v.to(device) for k, v in batch.items()}

                optim.zero_grad(set_to_none=True)
                loss, loss_main, loss_t = model(batch, train_mode=train_mode, lambda_global=args.lambda_global)

                if args.beta_gate > 0:
                    lam = model.lambda_gate(batch).mean()
                    loss = loss + args.beta_gate * lam
                    total_gate += float(lam.detach().item())

                if args.beta_entropy > 0:
                    lam_vec = model.lambda_gate(batch).clamp(min=1e-12, max=1-1e-12)
                    ent = -(lam_vec * torch.log(lam_vec) + (1 - lam_vec) * torch.log(1 - lam_vec)).mean()
                    loss = loss - args.beta_entropy * ent
                    total_ent += float(ent.detach().item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optim.step()

                total_loss += float(loss.item())
                total_main += float(loss_main.item())
                total_t += float(loss_t.item())
                n_steps += 1

            avg_loss = total_loss / max(1, n_steps)
            avg_main = total_main / max(1, n_steps)
            avg_t = total_t / max(1, n_steps)
            msg = f"[epoch {epoch}] train loss={avg_loss:.4f} (main={avg_main:.4f}, time_aux={avg_t:.4f})"
            if args.beta_gate > 0:
                msg += f" gate_mean~{(total_gate / max(1, n_steps)):.4f}"
            if args.beta_entropy > 0:
                msg += f" gate_ent~{(total_ent / max(1, n_steps)):.4f}"
            if args.use_phi:
                msg += f" eta_phi~{float(F.softplus(model.raw_eta_phi).detach().cpu().item()):.4f}"
            print(msg)

            val_metrics = evaluate_main_metrics(model, val_loader, device, mode=select_mode, lambda_global=args.lambda_global)
            print(f"[epoch {epoch}] val[{select_mode}] metrics: {val_metrics}")
            val_metric = val_metrics["Recall@10"]
            scheduler.step(val_metric)

            if val_metric > best:
                best = val_metric
                patience = 0
                os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
                torch.save({
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "meta": meta,
                }, args.save_path)
                print(f"[save] best model saved to {args.save_path} (val Recall@10={best:.4f})")
            else:
                patience += 1
                print(f"[early] no improvement. patience={patience}/{args.early_stop}")
                if patience >= args.early_stop:
                    print("[early] stop.")
                    break

        ckpt = torch.load(args.save_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        print("\n==================== TEST MAIN METRICS ====================")
        test_te = evaluate_main_metrics(model, test_loader, device, mode="full", lambda_global=args.lambda_global)
        test_dg = evaluate_main_metrics(model, test_loader, device, mode="drop_global", lambda_global=args.lambda_global)
        test_db = evaluate_main_metrics(model, test_loader, device, mode="drop_all", lambda_global=args.lambda_global)
        test_gb = evaluate_main_metrics(model, test_loader, device, mode="gatedB", lambda_global=args.lambda_global)

        print(f"[test] TE(full)     : {test_te}")
        print(f"[test] DropGlobal  : {test_dg}")
        print(f"[test] DropAll(y_m): {test_db}")
        print(f"[test] GatedB      : {test_gb}")

        sweep = parse_float_list(args.lambda_sweep)
        if sweep:
            print("\n==================== TEST fixed SchemeB (λ sweep) ====================")
            for lam in sweep:
                met = evaluate_main_metrics(model, test_loader, device, mode="schemeB", lambda_global=lam)
                print(f"[test] SchemeB fixed λ={lam}: {met}")

        print("\n==================== TEST TEMPLATE METRICS (TopK) ====================")
        outdir = os.path.join(os.path.dirname(args.save_path) or ".", "template_reports")
        os.makedirs(outdir, exist_ok=True)

        def _tmpl(mode, lam=args.lambda_global):
            csv_path = None
            if args.export_template_csv:
                tag = f"{mode}_lam{lam}".replace(".", "p")
                csv_path = os.path.join(outdir, f"template_slot_{tag}.csv")
            summ, _ = evaluate_template_metrics(
                model, test_loader, device,
                mode=mode, topk=args.template_k, lambda_global=lam,
                export_csv=csv_path
            )
            return summ

        summ_te = _tmpl("full", args.lambda_global)
        summ_dg = _tmpl("drop_global", args.lambda_global)
        summ_db = _tmpl("drop_all", args.lambda_global)
        summ_gb = _tmpl("gatedB", args.lambda_global)

        print(f"[template] TE(full)    : {summ_te}")
        print(f"[template] DropGlobal  : {summ_dg}")
        print(f"[template] DropAll(y_m): {summ_db}")
        print(f"[template] GatedB      : {summ_gb}")

        print("\n==================== GATE (λ(u,t)) STATS ====================")
        gate_csv = os.path.join(outdir, "lambda_gate_by_slot.csv") if args.export_gate_csv else None
        gate_stats = evaluate_gate_stats(model, test_loader, device, export_csv=gate_csv)
        print(f"[gate] overall: {gate_stats}")
        if gate_csv:
            print(f"[gate] per-slot csv: {gate_csv}")

    finally:
        try:
            log_f.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
