"""Thesis main figures from a run_scaling_sweep.py summary.

  fig1_raw_rate.pdf       raw rate vs params (log-x), gzip/LZMA2 as h-lines
  fig2_adjusted_rate.pdf  adjusted rate vs params (log-log), one curve per
                          data scale — the turnaround / rightward-shift figure
  fig3_in_context.pdf     bits/token vs relative position, one curve per model
  table_tokenizer.csv     tokens_per_byte + bits/byte per model (tokenization ch.)

Usage:
  python scripts/plot_scaling.py --in-dir results/scaling_text
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--fmt", default="pdf", choices=["pdf", "png"])
    args = ap.parse_args()
    d = Path(args.in_dir)
    summary = json.loads((d / "summary.json").read_text())
    baselines = (json.loads((d / "baselines.json").read_text())
                 if (d / "baselines.json").exists() else {})
    summary.sort(key=lambda e: e["n_params"])
    params = [e["n_params"] for e in summary]
    labels = [e["model"].split("/")[-1] for e in summary]
    scale_keys = list(summary[0]["scales"].keys())  # e.g. 0.1MB/1.0MB/10.0MB
    largest = scale_keys[-1]

    # ---- fig 1: raw rate vs model size ----
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(params, [e["scales"][largest]["raw_rate"] for e in summary],
            "o-", label=f"LLM + AC ({largest})")
    for name, style in (("gzip", "--"), ("lzma2", ":")):
        if largest in baselines and name in baselines[largest]:
            ax.axhline(baselines[largest][name], ls=style, c="gray",
                       label=f"{name} (chunk-wise)")
    ax.set_xscale("log")
    ax.set_xlabel("parameters")
    ax.set_ylabel("raw compression rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / f"fig1_raw_rate.{args.fmt}")

    # ---- fig 2: adjusted rate vs model size, per data scale ----
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for sk in scale_keys:
        ax.plot(params, [e["scales"][sk]["adjusted_rate"] for e in summary],
                "o-", label=f"data = {sk}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(1.0, ls="--", c="gray", lw=0.8)  # no-compression line
    ax.set_xlabel("parameters")
    ax.set_ylabel("adjusted compression rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / f"fig2_adjusted_rate.{args.fmt}")

    # ---- fig 3: in-context curves ----
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for e, lab in zip(summary, labels):
        curve = e["scales"][largest]["in_context_curve"]
        x = [i / len(curve) for i in range(len(curve))]
        ax.plot(x, curve, label=lab, lw=1)
    ax.set_xlabel("relative position in chunk")
    ax.set_ylabel("bits / token")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(d / f"fig3_in_context.{args.fmt}")

    # ---- tokenizer table ----
    with open(d / "table_tokenizer.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "n_params", "tokens_per_byte",
                    "bits_per_token", "bits_per_byte"])
        for e, lab in zip(summary, labels):
            m = e["scales"][largest]
            bpt = m["bits_per_byte"] / m["tokens_per_byte"]
            w.writerow([lab, e["n_params"], f"{m['tokens_per_byte']:.4f}",
                        f"{bpt:.3f}", f"{m['bits_per_byte']:.4f}"])

    print(f"wrote fig1/fig2/fig3.{args.fmt} and table_tokenizer.csv to {d}")


if __name__ == "__main__":
    main()
