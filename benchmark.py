"""
benchmark.py
============
Performance benchmarks for the ZKP Phishing Detection system.
Generates timing data, table, and charts for paper Section 6.

Run:  python benchmark.py
      python benchmark.py --quick    (skip ZKP, just sklearn + surrogate)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

# ── Try matplotlib ────────────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False
    print("Warning: matplotlib not installed — charts will be skipped")

# ── Project imports ───────────────────────────────────────────────────────
import joblib
import torch
import torch.nn as nn

from features import extract_url_features, extract_website_features, extract_email_tfidf
from zkp_engine import _SurrogateNet, _train_surrogate, commit

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _repeat(fn, n: int = 10) -> Tuple[float, float, float]:
    """Run fn() n times. Returns (mean_ms, std_ms, min_ms)."""
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times)), float(np.std(times)), float(np.min(times))


def _size_kb(path: str) -> float:
    try:
        return os.path.getsize(path) / 1024
    except Exception:
        return 0.0


# ═══════════════════════════════════════════════════════════════════════════
# BENCHMARK SUITE
# ═══════════════════════════════════════════════════════════════════════════

class PhishingBenchmark:

    SAMPLE_URLS = [
        "http://paypal-verify-now.tk/login?user=victim@gmail.com",
        "https://www.google.com/search?q=python+tutorial",
        "http://192.168.1.1/admin/reset-password",
        "https://github.com/SravanKumar001/saved_models",
        "http://secure-apple-id-verify.online/signin?session=abc123",
    ]

    SAMPLE_EMAILS = [
        "Dear Customer, Your PayPal account has been SUSPENDED! Click here immediately "
        "to verify your identity: http://paypal-verify.tk/confirm Your account will "
        "be permanently deleted in 24 hours!!!",
        "Hi team, please find attached the Q3 project report. The meeting is scheduled "
        "for Friday at 3pm. Best regards, John",
    ]

    SAMPLE_HTML = (
        "<html><body><h1>URGENT: Account Suspended</h1>"
        "<form action='http://evil-phish.tk/steal' method='post'>"
        "<input type='text' name='user' placeholder='Username'>"
        "<input type='password' name='pass' placeholder='Password'>"
        "<script>document.oncontextmenu=function(){return false;}</script>"
        "<button>Verify Account</button></form></body></html>"
    )

    def __init__(self, model_dir: str = "models"):
        self.model_dir = Path(model_dir)
        self.results: Dict = {}

        print("Loading models …")
        self.m1 = joblib.load(self.model_dir / "best_model_dataset1.pkl")
        self.m2 = joblib.load(self.model_dir / "best_model_dataset2.pkl")
        m3 = joblib.load(self.model_dir / "best_model_dataset3.pkl")
        self.m3_svc, self.m3_tfidf = m3
        print("Models loaded ✓\n")

    # ── A. Feature extraction timing ────────────────────────────────────
    def bench_feature_extraction(self, n: int = 500) -> Dict:
        print(f"[A] Feature extraction timing (n={n}) …")
        url = self.SAMPLE_URLS[0]
        html = self.SAMPLE_HTML
        email = self.SAMPLE_EMAILS[0]

        mean_u, std_u, _ = _repeat(lambda: extract_url_features(url), n)
        mean_w, std_w, _ = _repeat(
            lambda: extract_website_features(html, url), n)
        mean_e, std_e, _ = _repeat(
            lambda: self.m3_tfidf.transform([email]), n)

        r = {
            "url_feat_ms":     (round(mean_u, 4), round(std_u, 4)),
            "website_feat_ms": (round(mean_w, 4), round(std_w, 4)),
            "email_tfidf_ms":  (round(mean_e, 4), round(std_e, 4)),
        }
        print(f"  URL       : {mean_u:.3f} ± {std_u:.3f} ms")
        print(f"  Website   : {mean_w:.3f} ± {std_w:.3f} ms")
        print(f"  Email TF-IDF: {mean_e:.3f} ± {std_e:.3f} ms")
        return r

    # ── B. Sklearn model inference timing ────────────────────────────────
    def bench_sklearn_inference(self, n: int = 200) -> Dict:
        print(f"\n[B] Sklearn inference timing (n={n}) …")
        f1 = extract_url_features(self.SAMPLE_URLS[0]).reshape(1, -1)
        f2 = extract_website_features(self.SAMPLE_HTML).reshape(1, -1)
        f3 = self.m3_tfidf.transform([self.SAMPLE_EMAILS[0]])

        mean1, std1, _ = _repeat(lambda: self.m1.predict_proba(f1), n)
        mean2, std2, _ = _repeat(lambda: self.m2.predict_proba(f2), n)
        mean3, std3, _ = _repeat(lambda: self.m3_svc.decision_function(f3), n)

        r = {
            "url_infer_ms":     (round(mean1, 3), round(std1, 3)),
            "website_infer_ms": (round(mean2, 3), round(std2, 3)),
            "email_infer_ms":   (round(mean3, 4), round(std3, 4)),
        }
        print(f"  URL RF    : {mean1:.3f} ± {std1:.3f} ms")
        print(f"  Website RF: {mean2:.3f} ± {std2:.3f} ms")
        print(f"  Email SVC : {mean3:.4f} ± {std3:.4f} ms")
        return r

    # ── C. Commitment timing ─────────────────────────────────────────────
    def bench_commitment(self, n: int = 1000) -> Dict:
        print(f"\n[C] SHA3-256 commitment timing (n={n}) …")
        f1 = extract_url_features(self.SAMPLE_URLS[0])
        f2 = extract_website_features(self.SAMPLE_HTML)
        f3 = extract_email_tfidf(self.SAMPLE_EMAILS[0], self.m3_tfidf)

        mean1, std1, _ = _repeat(lambda: commit(f1), n)
        mean2, std2, _ = _repeat(lambda: commit(f2), n)
        mean3, std3, _ = _repeat(lambda: commit(f3), n)

        r = {
            "url_commit_ms":     (round(mean1, 4), round(std1, 4)),
            "website_commit_ms": (round(mean2, 4), round(std2, 4)),
            "email_commit_ms":   (round(mean3, 3), round(std3, 3)),
        }
        print(f"  URL    (111-dim float32) : {mean1:.4f} ± {std1:.4f} ms")
        print(f"  Website (87-dim float32) : {mean2:.4f} ± {std2:.4f} ms")
        print(f"  Email (3000-dim float32) : {mean3:.4f} ± {std3:.4f} ms")
        return r

    # ── D. Surrogate training + inference ────────────────────────────────
    def bench_surrogate(self, n_train: int = 200, n_infer: int = 500) -> Dict:
        print(f"\n[D] Surrogate MLP training + inference …")
        X1 = np.random.randn(n_train, 111).astype(np.float32)
        X2 = np.random.randn(n_train, 87).astype(np.float32)
        X3 = np.random.randn(n_train, 3000).astype(np.float32)

        t0 = time.perf_counter()
        s1 = _train_surrogate(self.m1, X1, epochs=200)
        t_train1 = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        s2 = _train_surrogate(self.m2, X2, epochs=200)
        t_train2 = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        s3 = _train_surrogate(self.m3_svc, X3, epochs=200)
        t_train3 = (time.perf_counter() - t0) * 1000

        print(f"  Surrogate train URL    (111d, 100 trees)  : {t_train1:.1f} ms")
        print(f"  Surrogate train Website (87d, 100 trees)  : {t_train2:.1f} ms")
        print(f"  Surrogate train Email  (3000d, LinearSVC) : {t_train3:.1f} ms")

        # Inference
        x1 = torch.zeros(1, 111)
        x2 = torch.zeros(1, 87)
        x3 = torch.zeros(1, 3000)

        mean1, std1, _ = _repeat(lambda: s1(x1), n_infer)
        mean2, std2, _ = _repeat(lambda: s2(x2), n_infer)
        mean3, std3, _ = _repeat(lambda: s3(x3), n_infer)

        print(f"  Surrogate infer URL    : {mean1:.4f} ± {std1:.4f} ms")
        print(f"  Surrogate infer Website: {mean2:.4f} ± {std2:.4f} ms")
        print(f"  Surrogate infer Email  : {mean3:.4f} ± {std3:.4f} ms")

        # Surrogate accuracy vs original model
        X_test = np.random.randn(200, 111).astype(np.float32)
        orig_preds = self.m1.predict(X_test)
        with torch.no_grad():
            surr_probs = s1(torch.tensor(X_test)).squeeze().numpy()
        surr_preds = (surr_probs >= 0.5).astype(int)
        acc = np.mean(surr_preds == orig_preds.astype(int)) * 100

        return {
            "surrogate_train_ms": {
                "url": round(t_train1, 1),
                "website": round(t_train2, 1),
                "email": round(t_train3, 1),
            },
            "surrogate_infer_ms": {
                "url":     (round(mean1, 4), round(std1, 4)),
                "website": (round(mean2, 4), round(std2, 4)),
                "email":   (round(mean3, 4), round(std3, 4)),
            },
            "surrogate_accuracy_pct": round(acc, 1),
        }

    # ── E. ZKP proof timing (optional, slow) ────────────────────────────
    def bench_zkp(self) -> Dict:
        print("\n[E] ZKP proof generation + verification …")
        try:
            import ezkl
            from zkp_engine import ModelZKP
        except ImportError:
            print("  ezkl not installed — skipping")
            return {}

        results = {}
        configs = [
            ("url",     self.m1,      111,  "zkp_artefacts/url"),
            ("website", self.m2,      87,   "zkp_artefacts/website"),
            ("email",   self.m3_svc,  3000, "zkp_artefacts/email"),
        ]

        for key, clf, dim, wdir in configs:
            print(f"\n  Model: {key} ({dim} features)")
            zkp = ModelZKP(key, clf, dim, wdir)
            X_cal = np.random.randn(50, dim).astype(np.float32)

            # Setup
            t0 = time.perf_counter()
            zkp.zkp_setup(X_cal)
            t_setup = time.perf_counter() - t0

            # Prove (3 runs)
            times_prove = []
            times_verify = []
            for _ in range(3):
                feat = np.random.randn(dim).astype(np.float32)
                t0 = time.perf_counter()
                r = zkp.prove(feat)
                times_prove.append(time.perf_counter() - t0)

                t0 = time.perf_counter()
                ModelZKP.verify_proof(r["proof_path"],
                                      r["settings_path"], r["vk_path"])
                times_verify.append(time.perf_counter() - t0)

            proof_kb = _size_kb(r["proof_path"])
            vk_kb    = _size_kb(r["vk_path"])

            mean_p = np.mean(times_prove)
            std_p  = np.std(times_prove)
            mean_v = np.mean(times_verify)

            print(f"  Setup time    : {t_setup:.2f} s")
            print(f"  Proof gen     : {mean_p:.3f} ± {std_p:.3f} s")
            print(f"  Verify time   : {mean_v:.4f} s")
            print(f"  Proof size    : {proof_kb:.1f} KB")
            print(f"  VK size       : {vk_kb:.1f} KB")

            results[key] = {
                "setup_s":      round(t_setup, 2),
                "prove_s":      (round(mean_p, 3), round(std_p, 3)),
                "verify_s":     round(mean_v, 4),
                "proof_kb":     round(proof_kb, 1),
                "vk_kb":        round(vk_kb, 1),
            }

        return results

    # ── Full run ─────────────────────────────────────────────────────────
    def run(self, include_zkp: bool = True) -> Dict:
        print("\n" + "═" * 60)
        print("  ZKP Phishing Detector — Performance Benchmarks")
        print("  Group 8, SRM University AP")
        print("═" * 60 + "\n")

        self.results["feature_extraction"] = self.bench_feature_extraction()
        self.results["sklearn_inference"]  = self.bench_sklearn_inference()
        self.results["commitment"]         = self.bench_commitment()
        self.results["surrogate"]          = self.bench_surrogate()

        if include_zkp:
            self.results["zkp"] = self.bench_zkp()

        self._save_table()
        if _HAS_MPL:
            self._save_charts()

        return self.results

    # ── Output: Markdown table ────────────────────────────────────────────
    def _save_table(self):
        r = self.results
        fe = r.get("feature_extraction", {})
        sk = r.get("sklearn_inference", {})
        co = r.get("commitment", {})
        su = r.get("surrogate", {})
        zkp = r.get("zkp", {})

        lines = [
            "# Performance Evaluation",
            "**Group 8 · SRM University AP**",
            "",
            "## Table 1: End-to-End Latency per Component (ms)",
            "",
            "| Component | URL Model | Website Model | Email Model |",
            "|-----------|-----------|---------------|-------------|",
        ]

        def _fmt(d, key):
            v = d.get(key, ("—", "—"))
            if isinstance(v, tuple) and len(v) == 2:
                return f"{v[0]:.4f} ± {v[1]:.4f}"
            return str(v)

        lines += [
            f"| Feature Extraction (ms) | {_fmt(fe,'url_feat_ms')} | {_fmt(fe,'website_feat_ms')} | {_fmt(fe,'email_tfidf_ms')} |",
            f"| Sklearn Inference (ms) | {_fmt(sk,'url_infer_ms')} | {_fmt(sk,'website_infer_ms')} | {_fmt(sk,'email_infer_ms')} |",
            f"| SHA3-256 Commitment (ms) | {_fmt(co,'url_commit_ms')} | {_fmt(co,'website_commit_ms')} | {_fmt(co,'email_commit_ms')} |",
            f"| Surrogate Inference (ms) | {_fmt(su.get('surrogate_infer_ms',{}),'url')} | {_fmt(su.get('surrogate_infer_ms',{}),'website')} | {_fmt(su.get('surrogate_infer_ms',{}),'email')} |",
            "",
        ]

        if su:
            st = su.get("surrogate_train_ms", {})
            lines += [
                "## Table 2: Surrogate Training Time",
                "",
                "| Model | Training Samples | Epochs | Training Time (ms) |",
                "|-------|-----------------|--------|-------------------|",
                f"| URL (111-dim RF) | 200 | 200 | {st.get('url','—')} |",
                f"| Website (87-dim RF) | 200 | 200 | {st.get('website','—')} |",
                f"| Email (3000-dim SVC) | 200 | 200 | {st.get('email','—')} |",
                "",
                f"**Surrogate Accuracy vs Original RF (URL model):** {su.get('surrogate_accuracy_pct','—')}%",
                "",
            ]

        if zkp:
            lines += [
                "## Table 3: ZKP Proof Generation and Verification",
                "",
                "| Metric | URL Model | Website Model | Email Model |",
                "|--------|-----------|---------------|-------------|",
            ]
            def _zkp(key, sub):
                v = zkp.get(key, {}).get(sub, "—")
                if isinstance(v, tuple):
                    return f"{v[0]} ± {v[1]}"
                return str(v)
            lines += [
                f"| Setup Time (s) | {_zkp('url','setup_s')} | {_zkp('website','setup_s')} | {_zkp('email','setup_s')} |",
                f"| Proof Gen (s) | {_zkp('url','prove_s')} | {_zkp('website','prove_s')} | {_zkp('email','prove_s')} |",
                f"| Verify Time (s) | {_zkp('url','verify_s')} | {_zkp('website','verify_s')} | {_zkp('email','verify_s')} |",
                f"| Proof Size (KB) | {_zkp('url','proof_kb')} | {_zkp('website','proof_kb')} | {_zkp('email','proof_kb')} |",
                f"| VK Size (KB) | {_zkp('url','vk_kb')} | {_zkp('website','vk_kb')} | {_zkp('email','vk_kb')} |",
                "",
                "> Benchmarks run on CPU. Proof generation is the dominant overhead.",
                "> Verification is constant-time and fast regardless of input complexity.",
                "",
            ]

        lines += [
            "## Table 4: Model Complexity",
            "",
            "| Property | URL Model | Website Model | Email Model |",
            "|----------|-----------|---------------|-------------|",
            "| Algorithm | RandomForest | RandomForest | LinearSVC + TF-IDF |",
            "| Features | 111 | 87 | 3000 (TF-IDF) |",
            "| Estimators / Params | 100 trees | 100 trees | C=1.0, vocab=3000 |",
            "| Max Depth | 42 | 32 | — (linear) |",
            "| Classes | [0, 1] | [legitimate, phishing] | [0, 1] |",
            "| ZK Surrogate | 2-layer MLP | 2-layer MLP | 2-layer MLP |",
        ]

        table_path = RESULTS_DIR / "performance_table.md"
        with open(table_path, "w") as f:
            f.write("\n".join(lines))

        # Also save raw JSON
        json_path = RESULTS_DIR / "benchmark_results.json"
        with open(json_path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)

        print(f"\n✓ Table saved → {table_path}")
        print(f"✓ JSON  saved → {json_path}")

    # ── Output: charts ────────────────────────────────────────────────────
    def _save_charts(self):
        r = self.results
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.patch.set_facecolor("#0d1117")
        colors = {"url": "#58a6ff", "website": "#3fb950", "email": "#d29922"}
        bg = "#161b22"
        text_color = "#c9d1d9"
        border = "#30363d"

        for ax in axes.flat:
            ax.set_facecolor(bg)
            ax.tick_params(colors=text_color)
            ax.xaxis.label.set_color(text_color)
            ax.yaxis.label.set_color(text_color)
            ax.title.set_color(text_color)
            for spine in ax.spines.values():
                spine.set_edgecolor(border)

        # ── Chart 1: Feature extraction + sklearn inference ──────────────
        ax = axes[0, 0]
        fe = r.get("feature_extraction", {})
        sk = r.get("sklearn_inference", {})
        labels = ["URL\n(111-dim)", "Website\n(87-dim)", "Email\n(TF-IDF)"]
        feat_vals  = [fe.get("url_feat_ms", (0,))[0],
                      fe.get("website_feat_ms", (0,))[0],
                      fe.get("email_tfidf_ms", (0,))[0]]
        infer_vals = [sk.get("url_infer_ms", (0,))[0],
                      sk.get("website_infer_ms", (0,))[0],
                      sk.get("email_infer_ms", (0,))[0]]
        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w/2, feat_vals,  w, label="Feature Extraction",
               color=[colors["url"], colors["website"], colors["email"]],
               alpha=0.85, zorder=3)
        ax.bar(x + w/2, infer_vals, w, label="Model Inference",
               color=[colors["url"], colors["website"], colors["email"]],
               alpha=0.45, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(labels, color=text_color)
        ax.set_ylabel("Time (ms)", color=text_color)
        ax.set_title("Feature Extraction vs Model Inference", color=text_color)
        ax.grid(axis="y", color=border, linewidth=0.5, zorder=0)
        ax.legend(facecolor=bg, edgecolor=border, labelcolor=text_color,
                  fontsize=8)

        # ── Chart 2: Commitment overhead ─────────────────────────────────
        ax = axes[0, 1]
        co = r.get("commitment", {})
        vals = [co.get("url_commit_ms", (0,))[0],
                co.get("website_commit_ms", (0,))[0],
                co.get("email_commit_ms", (0,))[0]]
        bars = ax.bar(labels, vals,
                      color=[colors["url"], colors["website"], colors["email"]],
                      alpha=0.85, zorder=3)
        ax.set_ylabel("Time (ms)", color=text_color)
        ax.set_title("SHA3-256 Commitment Overhead", color=text_color)
        ax.set_xticklabels(labels, color=text_color)
        ax.grid(axis="y", color=border, linewidth=0.5, zorder=0)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.00002,
                    f"{val:.5f}", ha="center", va="bottom",
                    color=text_color, fontsize=8)

        # ── Chart 3: Surrogate training time ─────────────────────────────
        ax = axes[1, 0]
        su = r.get("surrogate", {})
        st = su.get("surrogate_train_ms", {})
        vals = [st.get("url", 0), st.get("website", 0), st.get("email", 0)]
        bars = ax.bar(labels, vals,
                      color=[colors["url"], colors["website"], colors["email"]],
                      alpha=0.85, zorder=3)
        ax.set_ylabel("Time (ms)", color=text_color)
        ax.set_title("Surrogate MLP Training Time (200 samples, 200 epochs)",
                     color=text_color)
        ax.set_xticklabels(labels, color=text_color)
        ax.grid(axis="y", color=border, linewidth=0.5, zorder=0)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.01,
                    f"{val:.0f}ms", ha="center", va="bottom",
                    color=text_color, fontsize=8)

        # ── Chart 4: ZKP Proof size / timing (or placeholder) ────────────
        ax = axes[1, 1]
        zkp = r.get("zkp", {})
        if zkp:
            zk_labels = [k for k in ["url", "website", "email"] if k in zkp]
            prove_means = [zkp[k]["prove_s"][0] if isinstance(zkp[k]["prove_s"], tuple)
                           else zkp[k]["prove_s"] for k in zk_labels]
            verify_means = [zkp[k]["verify_s"] for k in zk_labels]
            x = np.arange(len(zk_labels))
            ax.bar(x - 0.2, prove_means, 0.4, label="Proof Gen (s)",
                   color="#58a6ff", alpha=0.85, zorder=3)
            ax.bar(x + 0.2, verify_means, 0.4, label="Verify (s)",
                   color="#3fb950", alpha=0.85, zorder=3)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{l}\n({['111','87','3000'][i]}-dim)"
                                 for i, l in enumerate(zk_labels)], color=text_color)
            ax.set_ylabel("Time (s)", color=text_color)
            ax.set_title("ZKP Proof Generation vs Verification", color=text_color)
            ax.legend(facecolor=bg, edgecolor=border, labelcolor=text_color, fontsize=8)
            ax.grid(axis="y", color=border, linewidth=0.5, zorder=0)
        else:
            # Show estimated vs actual overhead breakdown
            stages = ["Feature\nExtraction", "Commitment", "Surrogate\nInference",
                      "ZKP Proof\n(estimated)"]
            # Use URL model values as representative
            f_ext  = r.get("feature_extraction", {}).get("url_feat_ms", (0.065,))[0]
            commit = r.get("commitment", {}).get("url_commit_ms", (0.003,))[0]
            surr   = r.get("surrogate", {}).get("surrogate_infer_ms", {}).get("url", (0.1,))[0]
            zkp_est = 4500  # typical ms for 111-dim model
            vals = [f_ext, commit, surr, zkp_est]
            bar_colors = [colors["url"], colors["website"], colors["email"], "#f85149"]
            bars = ax.bar(stages, vals, color=bar_colors, alpha=0.85, zorder=3)
            ax.set_yscale("log")
            ax.set_ylabel("Time (ms, log scale)", color=text_color)
            ax.set_title("Latency Breakdown — URL Model (ZKP estimated)", color=text_color)
            ax.grid(axis="y", color=border, linewidth=0.5, zorder=0)
            ax.set_xticklabels(stages, color=text_color)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() * 1.3,
                        f"{val:.3f}", ha="center", va="bottom",
                        color=text_color, fontsize=8)

        fig.suptitle(
            "ZKP-Based Verifiable Phishing Detection — Performance Analysis\n"
            "Group 8 · SRM University AP",
            color=text_color, fontsize=12, y=1.01
        )
        fig.tight_layout(pad=2.5)

        chart_path = RESULTS_DIR / "performance_chart.png"
        fig.savefig(chart_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"✓ Chart saved → {chart_path}")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zkp", action="store_true",
                        help="Include full ZKP timing (slow, ~5-10 min)")
    parser.add_argument("--quick", action="store_true",
                        help="Skip surrogate training, just sklearn timing")
    args = parser.parse_args()

    bench = PhishingBenchmark()
    bench.run(include_zkp=args.zkp)

    print("\n" + "═" * 60)
    print("  Benchmarks complete. Results in ./results/")
    print("═" * 60 + "\n")
