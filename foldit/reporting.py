"""Refined HTML report pages: shared layout, figures, and report builders."""

from __future__ import annotations

import csv
import html
import math
import re
from pathlib import Path
from typing import Any, List, Mapping, Sequence

import numpy as np

from .metrics import (
    calculate_tm_score,
    kabsch_align,
    pairwise_tm,
    rmsd_after_alignment,
)
from .schema import normalize_metrics


_PAGE_CSS = """
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 32px 64px; background: #f6f7f9;
  color: #1c2430; font: 14px/1.5 -apple-system, "Segoe UI", Roboto, sans-serif; }
.page { max-width: 1240px; margin: 0 auto; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 30px 0 12px; padding-top: 6px;
  border-top: 1px solid #e2e6ec; }
h3 { margin: 0 0 10px; font-size: 15px; }
.sub { color: #5b6675; margin: 0 0 16px; }
.jump-nav { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 16px; }
.jump-nav a { display: inline-block; padding: 4px 10px; border-radius: 999px;
  background: #eef2f7; color: #1b5fbe; text-decoration: none; font-size: 12px; }
.kpi-grid { display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px; margin: 12px 0 6px; }
.kpi { background: #fff; border: 1px solid #e2e6ec; border-radius: 10px;
  padding: 10px 14px; min-width: 0; }
.kpi .label { font-size: 11px; letter-spacing: .03em;
  color: #6b7684; }
.kpi .value { font-size: 20px; font-weight: 600; }
.kpi .hint { font-size: 11px; color: #8b95a3; }
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px; align-items: start; }
.grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 16px; align-items: start; }
.grid-2 > *, .grid-3 > * { min-width: 0; }
.card { background: #fff; border: 1px solid #e2e6ec; border-radius: 10px;
  padding: 16px 18px; margin: 14px 0; overflow-x: auto; }
.card.compact { max-width: 720px; }
.grid-2 > .card, .grid-3 > .card { margin: 0; }
.card h3 { margin: 0 0 10px; font-size: 15px; }
.fig { margin: 8px 0; }
.grid-2 > .fig, .grid-3 > .fig { margin: 0; }
.plotly-graph-div { max-width: 100%; }
.table-wrap { overflow-x: auto; max-height: 520px; overflow-y: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { padding: 5px 10px; border-bottom: 1px solid #eceff3; }
th { text-align: left; background: #f2f4f7; font-weight: 600;
  white-space: nowrap; position: sticky; top: 0; z-index: 1; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
tr:nth-child(even) td { background: #fafbfc; }
.note { color: #6b7684; font-size: 12px; margin-top: 8px; }
a { color: #1b5fbe; }
.back { margin-bottom: 12px; display: inline-block; }
details.aux { background: #fff; border: 1px solid #e2e6ec; border-radius: 10px;
  margin: 18px 0; }
details.aux > summary { cursor: pointer; list-style: none; padding: 12px 16px;
  font-weight: 600; color: #1c2430; display: flex; align-items: center;
  gap: 8px; }
details.aux > summary::-webkit-details-marker { display: none; }
details.aux > summary::before { content: "▸"; color: #6b7684;
  transition: transform .15s ease; }
details.aux[open] > summary::before { transform: rotate(90deg); }
details.aux > .aux-body { padding: 0 16px 16px; }
.tip { border-bottom: 1px dotted #8b95a3; cursor: help; }
.tip:focus { outline: 1px dotted #1b5fbe; outline-offset: 2px; }
#tip-popup { position: fixed; z-index: 9999; max-width: 360px;
  padding: 8px 10px; border-radius: 6px; background: #1c2430;
  color: #fff; font-size: 12px; line-height: 1.45;
  box-shadow: 0 4px 14px rgba(0,0,0,.25); pointer-events: none;
  opacity: 0; transition: opacity .08s ease; }
#tip-popup.on { opacity: 1; }
.glossary-group { margin: 4px 0 14px; }
.glossary-group h4 { margin: 10px 0 6px; font-size: 13px;
  color: #1b5fbe; }
.glossary-item { margin: 0 0 7px; font-size: 12.5px; }
.glossary-term { font-weight: 600; color: #1c2430; }
.glossary-alias { color: #8b95a3; font-weight: 400; font-size: 11.5px; }
.glossary-def { color: #3d4754; }
@media (max-width: 1100px) {
  .grid-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 900px) {
  body { padding: 16px; }
  .grid-2, .grid-3 { grid-template-columns: 1fr; }
}
"""

_RESIZE_SCRIPT = """
<script>
(function () {
  function resizePlots(root) {
    if (!window.Plotly || !window.Plotly.Plots) { return; }
    var scope = root || document;
    var plots = scope.querySelectorAll(".plotly-graph-div");
    for (var i = 0; i < plots.length; i++) {
      var el = plots[i];
      if (el.offsetWidth > 0) {
        try { window.Plotly.Plots.resize(el); } catch (err) {}
      }
    }
  }
  function observe() {
    resizePlots(document);
    if (window.ResizeObserver) {
      var ro = new ResizeObserver(function (entries) {
        for (var i = 0; i < entries.length; i++) {
          resizePlots(entries[i].target);
        }
      });
      document.querySelectorAll(".card.fig").forEach(function (card) {
        ro.observe(card);
      });
    }
  }
  window.addEventListener("load", observe);
  document.addEventListener("toggle", function (event) {
    if (event.target && event.target.tagName === "DETAILS"
        && event.target.open) {
      window.setTimeout(function () { resizePlots(event.target); }, 0);
    }
  }, true);
})();
</script>
"""

_TIP_SCRIPT = """
<script>
(function () {
  var popup = null;
  function ensure() {
    if (popup) { return popup; }
    popup = document.createElement('div');
    popup.id = 'tip-popup';
    document.body.appendChild(popup);
    return popup;
  }
  function place(x, y) {
    var el = ensure();
    var rect = el.getBoundingClientRect();
    var pad = 12;
    var left = Math.min(x + pad, window.innerWidth - rect.width - 8);
    var top = y + pad;
    if (top + rect.height > window.innerHeight - 8) {
      top = y - rect.height - pad;
    }
    el.style.left = Math.max(8, left) + 'px';
    el.style.top = Math.max(8, top) + 'px';
  }
  function show(target, x, y) {
    var el = ensure();
    el.textContent = target.getAttribute('data-tip') || '';
    el.classList.add('on');
    place(x, y);
  }
  function hide() {
    if (popup) { popup.classList.remove('on'); }
  }
  function targetOf(event) {
    return event.target && event.target.closest
      ? event.target.closest('.tip') : null;
  }
  document.addEventListener('mouseover', function (event) {
    var target = targetOf(event);
    if (target) { show(target, event.clientX, event.clientY); }
  });
  document.addEventListener('mousemove', function (event) {
    if (popup && popup.classList.contains('on')) {
      place(event.clientX, event.clientY);
    }
  });
  document.addEventListener('mouseout', function (event) {
    var target = targetOf(event);
    if (!target) { return; }
    var next = event.relatedTarget;
    if (!next || !target.contains(next)) { hide(); }
  });
  document.addEventListener('focusin', function (event) {
    var target = targetOf(event);
    if (!target) { return; }
    var rect = target.getBoundingClientRect();
    show(target, rect.left, rect.bottom);
  });
  document.addEventListener('focusout', hide);
  window.addEventListener('scroll', hide, true);
  document.addEventListener('keydown', function (event) {
    if (event.key === 'Escape') { hide(); }
  });
})();
</script>
"""


def resolve_plotlyjs(
    output_dir: Path, mode: str = "directory", *, depth: int = 0
) -> str | bool:
    """Prepare offline Plotly JS for a report directory."""
    if mode == "inline":
        return True
    if mode == "cdn":
        return "cdn"
    if mode != "directory":
        raise ValueError(f"Unknown plotly_js mode: {mode!r}")
    from plotly.offline import get_plotlyjs

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    js_path = target / "plotly.min.js"
    if not js_path.exists():
        js_path.write_text(get_plotlyjs(), encoding="utf-8")
    return "/".join([".."] * int(depth) + ["plotly.min.js"])


def _is_numeric_cell(value: str) -> bool:
    text = (
        value.strip().replace(",", "").replace("±", "").replace("%", "")
        .replace("/", " ")
    )
    parts = text.split()
    if not parts:
        return False
    for part in parts:
        try:
            float(part)
        except ValueError:
            return False
    return True


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    return f"{number:.{digits}f}"


def _mean_text(values: Any, digits: int = 4) -> str:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if not finite.size:
        return "—"
    return f"{finite.mean():.{digits}f}"


def _metric_value(record: Mapping[str, Any], *keys: str) -> float:
    for key in keys:
        if key in record and record[key] is not None:
            try:
                value = float(record[key])
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                return value
    return float("nan")


def _normalized(record: Mapping[str, Any] | None) -> dict[str, Any]:
    if not record:
        return {}
    return normalize_metrics(dict(record))


def _protein_identity(protein_id: Any, chain: Any, length: Any) -> str:
    raw = str(protein_id or "protein")
    stem = Path(raw).stem
    return f"{stem} · Chain {chain} (L = {int(length)})"


_DEFINITION_GROUPS: tuple[tuple[str, tuple[tuple[tuple[str, ...], str], ...]],
                           ...] = (
    ("Notation & metadata", (
        (("L", "Length", "Valid Length", "Valid Length (L)",
          "Valid length (residues)"),
         "Number of valid Cα residues in a chain (L ≥ 1); a size, not a "
         "quality score, so higher is neither better nor worse."),
        (("K", "K samples"),
         "Number of stochastic samples drawn per model for each protein "
         "(positive integer). Larger K gives smoother variance estimates "
         "at higher compute cost."),
        (("M", "Ensemble size M"),
         "Number of independently trained ensemble members (positive "
         "integer; M ≥ 2 for the aleatoric/epistemic decomposition)."),
        (("N", "N proteins"),
         "Number of proteins/chains summarised in the report (positive "
         "integer)."),
        (("Seed", "seed"),
         "Random seed used for training, sampling, or bootstrap resampling; "
         "no direction, only reproducibility."),
        (("Checkpoint", "checkpoint"),
         "Model checkpoint evaluated; metadata, not a score."),
        (("Split", "split"),
         "Dataset split evaluated in this report (e.g. valid; test is held "
         "out until final evaluation)."),
        (("Sampler", "sampler"),
         "Stochastic sampler used to generate draws (e.g. SDE); metadata."),
        (("Tau", "tau"),
         "SDE sampling temperature (noise scale); metadata, not a score."),
        (("Sample steps", "steps"),
         "Number of flow-matching integration steps per draw (SDE or ODE "
         "sampler); more steps usually cost more compute."),
        (("Seconds / protein", "seconds_per_protein"),
         "Wall-clock generation time per protein (s); lower is faster."),
        (("Cutoff (Å)", "cutoff", "15 Å cutoff"),
         "Spatial distance cutoff (15 Å here) defining residue neighbourhoods "
         "for local uncertainty and lDDT; only pairs inside the cutoff count."),
        (("Å", "Ångström"),
         "Ångström, a distance unit equal to 0.1 nm; in error metrics "
         "larger values are worse."),
        (("Å²", "Å² (variance)"),
         "Squared Ångström, the unit of pairwise-distance variance; lower "
         "means a tighter ensemble for the same metric."),
        (("Ground truth", "ground-truth", "Ground Truth"),
         "Reference experimental Cα structure used only to compute errors; "
         "it is never fed to the model."),
        (("Residue Position (0-indexed)",),
         "Zero-based residue index along the chain; not a score."),
        (("M×K draws",),
         "All samples for a protein: M models times K draws per model."),
        (("Median",),
         "Middle value (50th percentile) of a distribution; robust to "
         "outliers."),
        (("Mean",),
         "Arithmetic average; can be sensitive to outliers."),
        (("Std", "SD", "SE"),
         "Standard deviation (spread across items/subsets) or standard "
         "error (uncertainty of a mean), depending on context; lower means "
         "less spread or more precision."),
        (("IQR",),
         "Interquartile range (25th–75th percentile); a robust spread "
         "measure."),
        (("95% CI",),
         "95% bootstrap confidence interval for an estimate; narrower means "
         "more precise."),
        (("min–max", "min / median / max"),
         "Minimum-to-maximum observed range; descriptive only."),
        (("log–log", "log scale"),
         "Logarithmic axis scaling for positive heavy-tailed values; it does "
         "not by itself indicate better or worse."),
        (("y = x", "y=x"),
         "Diagonal reference where the two plotted quantities are equal."),
        (("RMS", "Implied RMS Spread"),
         "Root-mean-square; square root of a variance, reported in Å; lower "
         "means a tighter spread."),
        (("CV", "Cross-Subset CV"),
         "Coefficient of variation (std/mean) across random M-subsets; "
         "≥ 0, lower means more stable estimates."),
        (("SO(3)",),
         "Proper 3D rotations only (no reflections); the standard alignment "
         "group for TM-score and RMSD."),
        (("O(3)",),
         "Proper rotations plus mirror reflections; used for "
         "mirror-invariant scores."),
        (("Kabsch alignment", "proper Kabsch"),
         "Least-squares optimal rigid-body superposition before "
         "distance/error computation."),
        (("Bootstrap", "protein-clustered bootstrap"),
         "Resampling whole proteins with replacement to form a 95% CI; "
         "respects within-chain dependence."),
        (("Local Geometry",),
         "KPI combining bond-length error and steric-clash excess; lower is "
         "better for both components."),
        (("Chirality & Flips",),
         "KPI combining right-handed α-helical block chirality (higher "
         "better) and mirror flips (lower better)."),
        (("Active Estimator",),
         "Whether displayed variances use the Unbiased or Plug-in estimator; "
         "see each estimator's definition."),
    )),
    ("Accuracy & structure metrics", (
        (("TM-score", "TM", "TM Mean (SO(3))", "TM Mean"),
         "Global fold similarity to ground truth after a single global "
         "Kabsch superposition (proper rotations only; conservative relative "
         "to iterative TMalign); range 0–1, higher is better (roughly >0.5 "
         "means same fold). Mean is over the draws in the current report "
         "(K for one model, M×K for an ensemble)."),
        (("TM Medoid (SO(3))", "TM Medoid"),
         "TM-score of the sample medoid; range 0–1, higher is better."),
        (("TM Oracle (SO(3))", "TM Oracle"),
         "Best TM-score among the draws; range 0–1, higher is better; an "
         "optimistic upper bound."),
        (("TM Mirror-Inv (O(3))", "TM Mirror-Inv"),
         "Best TM-score over proper and mirrored alignments (O(3)); range "
         "0–1, higher is better; ignores handedness."),
        (("TM Ens-Medoid (SO(3))", "TM Ens-Medoid"),
         "TM-score of the pairwise-TM consensus medoid selected among member "
         "medoids; range 0–1, higher is better."),
        (("TM Mean / Medoid / Oracle",
          "TM Mean / Ens-Medoid / Mirror-Inv"),
         "Three TM-score summaries in slash order; all are in 0–1 with "
         "higher better."),
        (("1 − TM Mean", "1 − TM Mirror-Inv", "1 − Ens-Medoid TM"),
         "TM-derived fold error proxy; range 0–1, lower is better (0 = "
         "perfect fold similarity, 1 = worst); not an Ångström distance."),
        (("Hard lDDT-Cα", "Hard lDDT", "lDDT-Cα", "lDDT",
          "Hard lDDT-Cα (Mean / Medoid)",
          "Hard lDDT-Cα (K-draw mean / medoid)"),
         "Canonical hard-threshold Cα local distance agreement; range 0–1, "
         "higher is better; thresholds 0.5/1/2/4 Å with 15 Å cutoff. It "
         "ignores pairs beyond 15 Å, so local lDDT can be high even when the "
         "global fold is wrong."),
        (("Hard lDDT-Cα (mean)", "Hard lDDT-Cα (M×K mean)",
          "Hard lDDT-Cα (mean over K draws)",
          "Hard lDDT-Cα (mean over M×K draws)"),
         "Mean hard lDDT-Cα over valid residues and the stated draws (K for "
         "one model, M×K for an ensemble); range 0–1, higher is better."),
        (("Hard lDDT-Cα (medoid)",),
         "Hard lDDT-Cα of the medoid structure; range 0–1, higher is "
         "better."),
        (("Smooth lDDT-Cα", "Smooth lDDT-Cα (medoid)",
          "Smooth lDDT-Cα (medoid, sigmoid)",
          "Smooth lDDT-Cα (mean over member medoids)"),
         "Differentiable sigmoid-surrogate lDDT using the same thresholds "
         "0.5/1/2/4 Å and 15 Å cutoff as hard lDDT; averaging "
         "sigmoid(c − |Δd|) over those thresholds saturates at ≈0.804 even "
         "at zero error, so it is not on the same 0–1 scale as hard lDDT; "
         "higher is better."),
        (("1 − Hard lDDT-Cα", "1 − Hard lDDT-Cα (M×K mean)",
          "1 − Hard lDDT-Cα (mean over M×K draws)",
          "1 − Hard lDDT-Cα (per residue)",
          "1 − Hard lDDT-Cα (per residue, M×K mean)",
          "Ground-truth 1 − Hard lDDT-Cα (mean over M×K draws)",
          "Ground-truth 1 − Hard lDDT-Cα (per residue, M×K mean)"),
         "lDDT error proxy: 1 minus hard lDDT-Cα against ground truth; "
         "range 0–1, lower is better; a local-distance residual (not Å) "
         "averaged over draws when stated."),
        (("Hard lDDT-Cα < 0.60", "lDDT < 0.60",
          "Hard lDDT-Cα &lt; 0.60", "lDDT &lt; 0.60"),
         "Binary high-error flag when mean hard lDDT-Cα is below 0.60; a "
         "descriptive threshold."),
        (("Cα Error (Å)", "Cα error", "Cα error (Å)",
          "Ground-truth Cα error (mean over M×K draws)",
          "Ground-truth Cα Error (Å, M×K mean)", "True Cα Error (Å)",
          "Ground-truth Cα error (Å)"),
         "Per-residue Euclidean Cα distance after Kabsch alignment to ground "
         "truth; Å, ≥ 0, lower is better; averaged over draws when stated."),
        (("RMSD (Å)", "RMSD Medoid (Å)", "Mean RMSD over M×K draws (Å)"),
         "Root-mean-square Cα deviation after Kabsch alignment; Å, ≥ 0, "
         "lower is better."),
        (("GDT-TS",),
         "Global Distance Test Total Score: average fraction of aligned Cα "
         "residues with per-residue distance ≤ 1/2/4/8 Å after a single "
         "global Kabsch superposition (conservative relative to iterative "
         "LGA); range 0–1, higher is better."),
        (("Bond Length Error (Å)", "Bond Err (Å)"),
         "Mean absolute deviation of consecutive Cα–Cα virtual bond "
         "(pseudo-bond) lengths from 3.80 Å; Å, ≥ 0, lower is better."),
        (("Steric Clash Excess (Å/res)", "Clash (Å/res)"),
         "Mean excess overlap over non-local Cα pairs with sequence "
         "separation ≥ 3: sum of max(0, 3.8 Å − d_ij) divided by L; Å/res, "
         "≥ 0, lower is better."),
        (("Chirality Right (%)",),
         "Percent of contiguous α-helix-like four-residue Cα blocks (true "
         "Cα dihedral 30–80°) whose mean predicted dihedral is positive "
         "(right-handed); 0–100%, higher is better; NaN if no such blocks "
         "exist."),
        (("Mirror Flip (%)", "Mirror Flip %", "Mirror Flip Rate (%)"),
         "Percent of draws where a mirror-reflected alignment beats the "
         "proper alignment; 0–100%, lower is better; indicates handedness "
         "ambiguity, not direct accuracy."),
        (("Mean Cα RMSF (Å)", "RMSF (Å)", "RMSF",
          "Ensemble RMSF (Å)", "Ens RMSF", "Ensemble RMSF"),
         "Root-mean-square Cα fluctuation across samples after alignment; "
         "Å, ≥ 0, lower means a tighter ensemble; it is spread, not "
         "ground-truth error."),
        (("Mean Pairwise Dist σ (Å)",),
         "Mean per-pair standard deviation of Cα–Cα distances across draws; "
         "Å, ≥ 0, lower means more consistent distances."),
        (("Neighbor Count (min / median / max)",),
         "Number of valid residues within the cutoff around each residue; "
         "integer ≥ 0; context only, not a score."),
    )),
    ("Uncertainty decomposition", (
        (("Aleatoric", "Aleatoric variance", "ALE"),
         "Within-model variance across a model's K draws; Å², ≥ 0; lower "
         "means less stochastic spread, though it is not an accuracy score."),
        (("Epistemic", "Epistemic variance", "EPI"),
         "Between-model variance of per-model means across M members; Å², "
         "≥ 0; lower means models agree more, though it is not an accuracy "
         "score."),
        (("Total variance", "Total", "TOT", "Total Var"),
         "Sum of aleatoric and epistemic variances; Å², ≥ 0; lower means a "
         "tighter ensemble, not necessarily smaller error."),
        (("Global", "Global variance", "Global Aleatoric",
          "Global Epistemic", "Global Total", "Global Epi", "Global Ale"),
         "Variance averaged over all off-diagonal residue pairs (strict "
         "upper triangle); Å², ≥ 0; lower means a tighter ensemble."),
        (("Local", "Local 15 Å", "Local variance", "Local Aleatoric",
          "Local Epistemic", "Local Total", "Local Aleatoric Mean",
          "Local Epistemic Mean", "Local Total Mean",
          "Local 15 Å Aleatoric", "Local 15 Å Epistemic",
          "Local 15 Å Total", "Local Epi", "Local Ale"),
         "Per-residue average of neighbour-pair variances within 15 Å; "
         "averaged across valid residues when reported as a protein-level "
         "scalar; Å², ≥ 0; lower means a tighter local ensemble."),
        (("Global Aleatoric — Unbiased (Å²)",
          "Global Epistemic — Unbiased (Å²)",
          "Global Total — Unbiased (Å²)",
          "Local Aleatoric — Unbiased (Å²)",
          "Local Epistemic — Unbiased (Å²)",
          "Local Total — Unbiased (Å²)",
          "Global Aleatoric Var — Unbiased (Å²)",
          "Global Epistemic Var — Unbiased (Å²)",
          "Local 15 Å Aleatoric — Unbiased (Å²)",
          "Local 15 Å Epistemic — Unbiased (Å²)",
          "Local 15 Å Total — Unbiased (Å²)"),
         "Unbiased (finite-K corrected) version of the named variance; Å², "
         "≥ 0."),
        (("Global Aleatoric — Plug-in (Å²)",
          "Local Aleatoric — Plug-in (Å²)"),
         "Plug-in (ddof=0) within-model variance; expected value is "
         "(K−1)/K × true variance, so downward-biased for small K; Å², ≥ 0."),
        (("Global Epistemic — Plug-in (Å²)",
          "Local Epistemic — Plug-in (Å²)"),
         "Plug-in (ddof=0) between-model variance of model means; expected "
         "value combines a downward (M−1)/M Bessel factor with upward "
         "within-model leakage σ_w²/K, so bias direction depends on M, K, "
         "and the variance ratio; Å², ≥ 0."),
        (("Global Total — Plug-in (Å²)",
          "Local Total — Plug-in (Å²)"),
         "Plug-in sum of aleatoric and epistemic variance; slightly "
         "downward-biased: the ±σ_w²/K within-model leakage cancels in the "
         "sum, leaving finite-M and finite-MK Bessel shrinkage; Å², ≥ 0."),
        (("Unbiased",),
         "Finite-K bias-corrected variance estimator (ddof=1; between-model "
         "variance subtracts within/K and clips at 0); Å², ≥ 0."),
        (("Plug-in",),
         "Biased finite-sample estimator using population variance "
         "(ddof=0); Å², ≥ 0; see component-specific plug-in definitions "
         "for direction."),
        (("Epistemic Share", "Epistemic Share (%)",
          "Epistemic Share — Unbiased (%)",
          "Global Epistemic Share", "Global Epistemic Share (%)",
          "Global Epistemic Share — Unbiased (%)",
          "Global Epistemic Share (global, Unbiased) (%)", "Epi Share"),
         "100 × global epistemic variance / global total variance "
         "(Unbiased); 0–100%, higher means model disagreement dominates; "
         "direction depends on calibration, not inherently good or bad. "
         "In one-way random-effects ANOVA this is the Intraclass "
         "Correlation Coefficient (ICC), the variance share attributable "
         "to model-to-model disagreement."),
        (("Epistemic Fraction", "Epistemic Fraction (global, ...)",
          "Epistemic Fraction (global, Unbiased) (%)"),
         "Synonym for epistemic share (the one-way random-effects ANOVA "
         "Intraclass Correlation Coefficient, ICC); 0–100%."),
        (("Implied RMS Spread",),
         "Square root of a variance, in Å; ≥ 0, lower means a tighter "
         "ensemble."),
        (("Pairwise Aleatoric", "Pairwise Epistemic"),
         "Entry-wise pairwise-distance variance matrices; Å², ≥ 0; lower "
         "means more consistent distances."),
        (("Variance Decomposition",),
         "ANOVA split of distance variance into within-model (aleatoric) and "
         "between-model (epistemic) components."),
        (("OOD Detection AUROC", "OOD AUROC"),
         "AUROC [95% bootstrap CI] for separating two shift rungs using an "
         "uncertainty score; 0.5 = chance, 1.0 = perfect separation."),
        (("NMR RMSF", "NMR local variance", "NMR Local Variance"),
         "Experimental flexibility from the 10-model NMR bundle: "
         "per-residue rigid-core-aligned RMSF (Å) and per-residue local "
         "15 Å pairwise distance variance (Å²)."),
        (("Rigid core", "Flexible tails"),
         "Rigid core = bottom-50% experimental NMR RMSF residues after "
         "iterative core alignment; flexible tails = top-25% NMR RMSF "
         "residues."),
        (("Distribution-shift rung", "Distribution shift", "Shuffled"),
         "Shift-ladder regime: ID (train subset), Near-OOD (valid), "
         "Post-2023 De Novo Far-OOD, or Shuffled (composition-preserving "
         "unphysical control)."),
    )),
    ("Correlation & calibration", (
        (("Spearman ρ", "Spearman rank correlation", "ρ"),
         "Rank correlation in [−1,1]; +1 = perfect monotonic increase, −1 = "
         "perfect monotonic decrease, 0 = no monotonic association; robust "
         "to outliers and monotone transforms. For uncertainty vs an error "
         "target, positive is the desired direction."),
        (("Pearson r", "Pearson"),
         "Linear correlation in [−1,1]; +1/−1 = perfect linear increase/"
         "decrease, 0 = no linear association; sensitive to outliers. For "
         "uncertainty vs error, positive is the desired direction."),
        (("Pooled", "Pooled residue ρ", "Pooled ρ [95% CI]",
          "Pooled residue ρ [95% CI]", "Pooled Residue Correlations",
          "Pooled residue ρ (local epistemic vs 1 − Hard lDDT-Cα)",
          "Pooled residue ρ (all residues concatenated; protein-clustered CI)"),
         "Correlation between a per-residue predictor (typically local "
         "epistemic variance) and a residue error target (1 − Hard lDDT-Cα "
         "or Cα error), computed after concatenating all residues from all "
         "chains; [−1,1]; can be dominated by between-protein differences; "
         "pooled CIs resample whole chains."),
        (("Within-chain ρ", "Within-chain median ρ",
          "Within-chain Spearman ρ", "Within-chain Pearson r",
          "Within-protein Spearman ρ", "Within-protein Pearson r",
          "Within-Protein ρ", "Within-Protein Median ρ",
          "Within-Chain ρ",
          "Within-chain ρ (local epistemic vs 1 − Hard lDDT-Cα)",
          "Within-chain ρ (local epistemic vs Cα error)",
          "Within-chain ρ (local epistemic vs 1 − Hard lDDT-Cα / Cα error)",
          "Within-chain ρ (1 − Hard lDDT-Cα / Cα error)",
          "Within-chain Spearman ρ (local epistemic vs 1 − Hard lDDT-Cα)",
          "Within-chain Pearson r (local epistemic vs 1 − Hard lDDT-Cα)",
          "Within-chain Spearman ρ (local epistemic vs Cα error)",
          "Within-chain Pearson r (local epistemic vs Cα error)"),
         "Correlation between a per-residue predictor (typically local "
         "epistemic variance) and a residue error target (1 − Hard lDDT-Cα "
         "or Cα error), computed across the residues inside each chain (one "
         "ρ per chain), then summarised (median/IQR/fraction > 0) across "
         "chains; [−1,1]; tests residue ranking within a chain, not between "
         "proteins. When a header shows two values (x / y), they are the "
         "two error targets, both correlated against local epistemic "
         "variance."),
        (("Across-protein ρ", "Protein ρ", "Protein Correlation Summary",
          "Per-Protein Correlations",
          "Across-Protein Correlations",
          "Across-protein ρ (global epistemic vs 1 − TM Mean)",
          "Across-protein ρ (global epistemic vs 1 − Ens-Medoid TM)",
          "Across-protein ρ (global epistemic vs 1 − Hard lDDT-Cα)"),
         "Correlation between a per-chain predictor (typically global "
         "epistemic variance or its local mean) and a per-chain error "
         "target (e.g. 1 − TM Mean or 1 − Hard lDDT-Cα), computed across "
         "chains; [−1,1]; a between-protein association, not a "
         "within-protein correlation."),
        (("Fraction > 0", "Fraction of chains with ρ > 0",
          "Fraction &gt; 0",
          "Fraction of chains with ρ &gt; 0"),
         "Fraction of chains whose within-chain ρ is positive; 0–1 (or "
         "0–100%), 0.5 = chance."),
        (("AURC", "AURC (mean selective risk)"),
         "Area under the risk–coverage curve = mean selective risk over all "
         "coverage levels; lower is better; 0–1 for normalized risks; "
         "depends on the ranking and risk scale."),
        (("Oracle AURC",),
         "AURC when items are ordered by true error; a best-possible "
         "reference; lower is better; 0–1."),
        (("E-AURC", "E-AURC (AURC − oracle)",
          "E-AURC (AURC − oracle AURC)"),
         "Excess AURC = AURC − Oracle AURC; ≥ 0, lower is better; 0 means "
         "the ordering matches the oracle."),
        (("Selective risk",),
         "Mean error among retained items at a given coverage; 0–1, lower "
         "is better."),
        (("Coverage (%)",),
         "Fraction of items retained when ranking by uncertainty; 0–100%."),
        (("Retained TM @ Coverage", "Retained TM @ 50%",
          "Retained TM @ 80%", "Retained TM @ 100%", "Retained @ 50%",
          "Retained @ 70%", "Retained @ 80%", "Retained @ 90%",
          "Retained @ 100%"),
         "Mean TM-score of the retained lowest-uncertainty fraction at "
         "the stated coverage; 0–1, higher is better; retained quality = "
         "1 − selective risk."),
        (("Risk–coverage", "Risk–coverage curve"),
         "Curve of selective risk against coverage; a ranking is better when "
         "it keeps risk lower at high coverage."),
        (("AUROC", "AUROC (TM < 0.50)",
          "AUROC (TM Mean < 0.50)",
          "AUROC (Hard lDDT-Cα < 0.60)", "AUROC (lDDT < 0.60)",
          "AUROC (Cα > 4 Å)", "AUROC (Cα error > 4 Å)",
          "AUROC (TM Mean &lt; 0.50)",
          "AUROC (Hard lDDT-Cα &lt; 0.60)",
          "AUROC (Cα error &gt; 4 Å)"),
         "Area under the ROC curve for a binary high-error flag; 0–1, "
         "0.5 = chance, 1 = perfect ranking, higher is better; probability "
         "a random high-error item outranks a random low-error item."),
        (("High-Error AUROC (Protein)",
          "High-Error AUROC (protein level)"),
         "AUROC for detecting high-error proteins (one scalar per chain); "
         "0–1, 0.5 = chance, 1 = perfect, higher is better."),
        (("High-Error AUROC (Residue)",
          "High-Error AUROC (residue level)"),
         "AUROC for detecting high-error residues across all chains; 0–1, "
         "0.5 = chance, 1 = perfect, higher is better."),
        (("Random",),
         "Random ordering of items; the no-information baseline for "
         "selective prediction and AUROC."),
        (("Oracle",),
         "Best-possible ordering by true error; a lower-bound reference for "
         "risk/AURC that is not attainable in practice."),
        (("Binned Error vs. Uncertainty (Deciles)", "Reliability",
          "Decile Reliability", "Reliability Diagram",
          "Uncertainty Decile"),
         "Error–uncertainty stratification check: sorts items into "
         "uncertainty deciles and compares mean error per bin; ideally "
         "error rises with uncertainty. Like Spearman ρ, AUROC, and AURC, "
         "it evaluates error–uncertainty stratification/ranking, not "
         "scale-matched probabilistic calibration against y = x."),
        (("Mean uncertainty",),
         "Average predicted uncertainty within a binned error-vs-uncertainty "
         "decile bin; descriptive, no direction by itself."),
        (("Mean error",),
         "Average target error within a binned error-vs-uncertainty decile "
         "bin; 0–1, lower is better."),
        (("Within-bin SD", "Std error", "Within-bin standard deviation"),
         "Within-bin standard deviation of target error; the binned "
         "error-vs-uncertainty plot's error bars use SE = SD/√count."),
        (("Count",),
         "Number of items in a binned error-vs-uncertainty decile bin."),
        (("Flag", "TM Mean < 0.50", "TM Mean &lt; 0.50",
          "Cα Error > 4.0 Å", "Cα Error &gt; 4.0 Å",
          "Cα error > 4 Å", "Cα error &gt; 4 Å"),
         "Binary high-error definition used by AUROC; descriptive threshold."),
        (("Gaussian NLL", "NLL", "Pairwise-Distance Gaussian NLL",
          "Probabilistic Calibration (NLL)"),
         "Mean negative log-likelihood (nats) of true Cα–Cα pairwise "
         "distances under a Gaussian predictive density "
         "N(μ_ij, σ²_ij + ε); lower is better; scores both the predicted "
         "mean distances and their predictive variances."),
        (("95% PI coverage", "PI95 coverage",
          "95% Prediction-Interval Coverage"),
         "Fraction of true pairwise distances inside "
         "μ_ij ± 1.959964·sqrt(σ²_ij + ε); 0–1, target 0.95 for a "
         "scale-calibrated predictive variance."),
        (("RMS z", "RMS z-score", "rms_z"),
         "Root-mean-square standardized residual "
         "z = (d_true − μ)/sqrt(σ² + ε); ideal ≈ 1.0; >1 means the "
         "predictive variance is too small (under-dispersed)."),
        (("CV-calibrated NLL", "cal NLL", "cal_nll"),
         "Out-of-fold protein-level 5-fold CV Gaussian NLL after fitting "
         "one global variance multiplier alpha > 0 on the training "
         "folds; lower is better."),
        (("alpha", "Variance scale alpha"),
         "Global scalar multiplier applied to the predicted variance in "
         "CV calibration (alpha·σ² + ε fitted on train folds); "
         "alpha = 1 means no rescaling is needed."),
        (("Homoscedastic Baseline", "Homoscedastic baseline"),
         "5-fold CV constant-variance baseline: σ² is the train-fold mean "
         "squared distance error (identical for every pair); lower NLL "
         "is better."),
        (("Single-Model Spread Baseline", "Baseline 1"),
         "Formal baseline computed independently per model from its own "
         "un-decomposed within-model distance variance / local variance "
         "/ RMSF, summarised as mean ± std across M models plus "
         "model_00 alone."),
        (("Variance floor", "Variance-Floor Sensitivity",
          "Variance-Floor"),
         "Small positive constant ε (Å²) added to predicted variance "
         "before NLL / PI computation; guards against zero variance "
         "(e.g. ODE / tau = 0 samples)."),
        (("ODE", "ODE sampler"),
         "Deterministic probability-flow ODE sampler: given an initial "
         "noise draw x0 it produces one deterministic output; τ and η "
         "are ignored."),
        (("SDE", "SDE sampler"),
         "Stochastic differential-equation sampler; τ scales the "
         "injected noise and η stabilises the drift coefficient."),
        (("Sampling temperature τ", "Sampling temperature",
          "τ (tau)"),
         "SDE temperature/noise scale τ; higher injects more noise "
         "and spreads samples, while ODE ignores it; the sweep axis."),
        (("Finite-K Bias", "Finite-K Subsampling Bias",
          "Finite-K subsampling"),
         "Recomputing the ANOVA decomposition on random subsets of K_s "
         "draws per model (R repeats) to expose finite-K plug-in bias "
         "versus the unbiased estimator."),
        (("Subsample size K_s", "K_s"),
         "Number of draws per model used in a finite-K subsampling "
         "replicate (2 ≤ K_s ≤ K); a size, not a score."),
        (("Zero-clipped pairs (%)", "% zero-clipped pairs",
          "Zero-clipped pairs"),
         "Percent of between-model (epistemic) variance entries clipped "
         "to 0 by the unbiased max(0, ...) correction; higher means "
         "uncertainty is pinned at the boundary."),
        (("Aleatoric–Epistemic Collinearity",
          "Aleatoric–Epistemic Collinearity ρ", "Collinearity ρ"),
         "Spearman correlation between aleatoric and epistemic "
         "variances; lower means the two uncertainty components are "
         "more separable."),
        (("TM Oracle-250", "TM Oracle (best-of-250)",
          "TM Oracle-250 (best-of-MK)"),
         "Per-protein maximum TM-score over all M×K draws, averaged "
         "over chains; an optimistic upper bound."),
        (("Single-Model Aleatoric", "Single-model aleatoric"),
         "Within-model variance of a single model's K draws only "
         "(no ensemble disagreement)."),
        (("Deep-Ensemble Total", "Ensemble Total (Unbiased)"),
         "Deep-ensemble predictive mean with total unbiased variance "
         "(aleatoric + epistemic); lower NLL is better."),
        (("M Scaling", "Ensemble size M", "M ablation", "Subsets"),
         "Recomputing statistics from random subsets of ensemble members; "
         "Subsets is the number of random subsets per M."),
        (("Ens-Medoid TM Err", "Ens-Medoid TM Error",
          "1 − Ens-Medoid TM"),
         "1 − TM-score of the consensus ensemble medoid vs ground truth; "
         "0–1, lower is better."),
        (("Protein E-AURC (Ens-Medoid TM)",
          "Across-protein E-AURC (1 − Ens-Medoid TM)",
          "Across-protein E-AURC (global epistemic vs 1 − Ens-Medoid TM)",
          "Protein E-AURC"),
         "E-AURC when ranking proteins by global epistemic uncertainty "
         "against risk 1 − consensus-medoid TM; lower is better; ≥ 0."),
        (("Archetype", "Diagnostic Archetype"),
         "Heuristic diagnostic label based on quantile ranks of "
         "uncertainty/error; not a formal statistical test."),
        (("Well-Calibrated Confident",),
         "Low error and low uncertainty; calibration is well-behaved."),
        (("Well-Calibrated Uncertain",),
         "High error is correctly signalled by high uncertainty."),
        (("Overconfident Failure",),
         "Low global uncertainty despite large global fold error (low TM "
         "Mean); local lDDT may still be high."),
        (("Underconfident Conservative",),
         "Low error despite high uncertainty; uncertainty is over-conservative."),
        (("High-Aleatoric Flexible",),
         "Error/uncertainty dominated by within-model aleatoric spread."),
        (("Mirror-Flip Case",),
         "Mirror-inverted draws dominate; a chirality/fold-sign issue."),
        (("Evenly Spaced",),
         "Fallback representative protein not chosen by an archetype rule."),
        (("High Epistemic", "High Aleatoric", "Low Uncertainty",
          "Highlighted"),
         "Selection group in the highlight table; descriptive, not a metric."),
        (("Global Epi / Ale (Å²)",
          "Global Epi / Ale — Unbiased (Å²)"),
         "Shorthand pair: global epistemic / global aleatoric variance in "
         "Å²."),
    )),
    ("Structures & display terms", (
        (("Medoid", "medoids", "Member medoid", "Member medoids",
          "member medoids"),
         "A sample chosen to maximise total pairwise TM similarity to the "
         "other samples (not necessarily the most accurate draw)."),
        (("Ensemble medoid", "Ensemble medoids", "ensemble medoids",
          "Consensus medoid", "Consensus medoids", "Ens-Medoid",
          "Pairwise-TM consensus"),
         "The member medoid with the largest sum of pairwise TM similarities "
         "across members; used as the ensemble representative."),
        (("Ground Truth Ghost", "ground-truth ghost", "light-gray ghost"),
         "Solid light-gray ground-truth Cα trace, rigidly superposed with "
         "the prediction (alignment direction varies by view); reference "
         "only."),
        (("Ghost", "translucent ghost"),
         "Non-medoid structures drawn with reduced opacity while retaining "
         "their model/residue colour."),
        (("Residue Index", "Residue index (N → C)",
          "Residue Index (medoid solid N→C gradient, other samples "
          "translucent N→C ghosts)"),
         "Sequence-order colouring from N- to C-terminus; a visual ordering, "
         "not an error metric."),
        (("Plain",),
         "Structure colouring mode: each sample/member uses its source-model "
         "colour."),
        (("N → C",),
         "N-terminus to C-terminus direction along the sequence."),
        (("All K Samples", "All M×K draws"),
         "All stochastic samples displayed together."),
        (("3D Error vs. Uncertainty Comparison",),
         "Two panels on the same consensus-medoid geometry: ground-truth "
         "1 − hard lDDT-Cα (left) and predicted local epistemic variance "
         "(right)."),
        (("Ensemble Structure Spread",),
         "Medoid and draw ensemble overlays showing structural spread."),
        (("Per-Residue Profile",),
         "Synchronised per-residue error/uncertainty traces along the chain."),
        (("Per-Residue Calibration Scatter",),
         "Scatter of local epistemic variance against ground-truth "
         "1 − hard lDDT-Cα."),
        (("Selective risk (1 − TM Mean)",),
         "Selective risk measured as 1 − TM Mean; 0–1, lower is better."),
        (("Selective risk (1 − Hard lDDT-Cα)",),
         "Selective risk measured as 1 − Hard lDDT-Cα; 0–1, lower is better."),
    )),
    ("Table & page terms", (
        (("Ensemble",),
         "Collection of M independently trained models, each with K draws "
         "per protein."),
        (("Proteins",),
         "Number of evaluated proteins/chains (N)."),
        (("Predictor",),
         "Uncertainty signal being tested as a score; not a quality score "
         "by itself."),
        (("Target Error", "Error"),
         "Reference error used as the prediction/ranking target (e.g. "
         "1 − TM Mean, 1 − Hard lDDT-Cα, Cα error, or RMSD)."),
        (("Metric",),
         "Name of a reported quantity; hover the metric for its definition."),
        (("Component",),
         "Variance component being decomposed (aleatoric, epistemic, total; "
         "global or local)."),
        (("Protein",),
         "Protein/chain identifier."),
        (("Field",),
         "Metadata field name."),
        (("Best",),
         "Top-ranked proteins by TM Mean (top 3 curated examples in this "
         "report)."),
        (("Worst",),
         "Bottom-ranked proteins by TM Mean (bottom 3 curated examples in "
         "this report)."),
        (("Ranked by",),
         "Uncertainty score used to sort items from most to least certain."),
        (("Risk",),
         "Error metric being selectively reduced (e.g. 1 − TM Mean or "
         "1 − Hard lDDT-Cα)."),
        (("Pair",),
         "Uncertainty-to-error pair shown in the binned error-vs-uncertainty "
         "table."),
        (("Group",),
         "Curated selection group (Best/Median/Worst or highlight group)."),
        (("Archetype & Diagnosis",),
         "Archetype label plus short interpretation; heuristic, not a "
         "formal statistical test."),
        (("Protein / Chain / L",),
         "Protein identifier, chain letter, and valid residue count."),
        (("Protein ID", "Chain"),
         "Metadata identifying the evaluated protein and chain."),
        (("Member",),
         "Ensemble member model directory/name."),
        (("Best Step",),
         "Checkpoint step with the best validation TM for this member; not "
         "comparable across unrelated training runs."),
        (("Bin",),
         "Uncertainty decile bin index (1 = lowest uncertainty)."),
        (("n pos",),
         "Number of positive cases for the binary AUROC flag."),
        (("n neg",),
         "Number of negative cases for the binary AUROC flag."),
    )),
    ("UQ baselines & pLDDT", (
        (("pLDDT", "Predicted lDDT"),
         "Predicted per-residue lDDT confidence from a frozen-trunk 50-bin "
         "distributional head; 0–1, higher is more confident (and usually "
         "more accurate)."),
        (("SF1", "pLDDT SF1", "Single-sequence pLDDT"),
         "SimpleFold v1 parity pLDDT head: 4-layer sequence-only "
         "Transformer on flow-trunk latents (no pair track)."),
        (("SF2", "pLDDT SF2", "Pair+triangle pLDDT"),
         "SimpleFold2 monomer parity pLDDT head: 64-channel pair track "
         "(rank-64 outer sum + binned distances) with pair-biased "
         "attention and triangle multiplicative updates."),
        (("MC Dropout", "Locked-Mask MC Dropout",
          "Locked-Mask MC Dropout (M=10×K=25)"),
         "Variational dropout baseline using 10 persistent locked binary "
         "masks (identical across 200 SDE steps and all K draws) to form a "
         "virtual ensemble."),
        (("Single-Model Spread", "Single-Model Spread (K=250)",
          "Matched-Budget Single-Model Spread"),
         "Uncertainty baseline using spread among K=250 draws from one "
         "model (matched total sampling budget to M=10×K=25)."),
        (("Reranking", "pLDDT Reranking", "pLDDT-Reranked"),
         "Selecting the top-1 structure per protein by highest predicted "
         "pLDDT among the 250 Deep Ensemble draws."),
        (("ECE", "Expected Calibration Error"),
         "Weighted mean |mean predicted − mean observed| across 10 "
         "prediction bins; 0 is perfectly calibrated, lower is better."),
        (("MAE", "Mean Absolute Error"),
         "Mean |predicted pLDDT − true Hard lDDT-Cα|; lower is better."),
        (("RMSE", "Root-Mean-Square Error"),
         "Root mean squared prediction error; lower is better."),
        (("Cross-Entropy (50-bin)", "50-bin Cross-Entropy", "Binned CE"),
         "Residue-averaged negative log-likelihood (nats) of the true "
         "Hard lDDT-Cα bin under the 50-bin pLDDT distribution; lower is "
         "better."),
        (("Reliability Diagram",),
         "Binned predicted pLDDT vs observed Hard lDDT-Cα with the "
         "identity line; points on the diagonal are calibrated."),
        (("Pair Track", "64-channel pair track"),
         "L×L×64 representation combining rank-64 outer sums of the "
         "sequence state with binned predicted Cα distances."),
        (("Triangle Multiplicative Update", "Triangle Multiplication"),
         "AF2/AF3 gated outgoing + incoming updates propagating "
         "three-residue geometric constraints through the pair track."),
    )),
)

_DEFINITIONS: dict[str, str] = {}
_DEF_GROUPS_RESOLVED: List[
    tuple[str, List[tuple[str, tuple[str, ...], str]]]
] = []
for _group_name, _items in _DEFINITION_GROUPS:
    _resolved: List[tuple[str, tuple[str, ...], str]] = []
    for _terms, _definition in _items:
        _resolved.append((_terms[0], tuple(_terms[1:]), _definition))
        for _term in _terms:
            _DEFINITIONS[_term] = _definition
    _DEF_GROUPS_RESOLVED.append((_group_name, _resolved))

_DEFINITIONS_CI = {
    term.casefold(): definition for term, definition in _DEFINITIONS.items()
}
_TIP_MULTI = sorted(
    (term for term in _DEFINITIONS if len(term) > 1),
    key=len, reverse=True,
)
_TIP_SINGLE = {term.casefold() for term in _DEFINITIONS if len(term) == 1}
_TIP_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    + "|".join(re.escape(term) for term in _TIP_MULTI)
    + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _definition_for(term: str) -> str | None:
    return _DEFINITIONS.get(term) or _DEFINITIONS_CI.get(term.casefold())


def _tip_span(term: str, definition: str) -> str:
    tip = html.escape(definition, quote=True)
    return (
        f'<span class="tip" tabindex="0" role="note" data-tip="{tip}">'
        f'{term}</span>'
    )


def _decorate_text_node(segment: str) -> str:
    if not segment or not segment.strip():
        return segment

    def repl(match: re.Match) -> str:
        term = match.group(0)
        definition = _definition_for(term)
        if not definition:
            return term
        return _tip_span(term, definition)

    stripped = segment.strip()
    key = stripped.casefold()
    if key in _TIP_SINGLE and '<span class="tip"' not in segment:
        definition = _definition_for(stripped)
        if definition:
            lead = len(segment) - len(segment.lstrip())
            trail = len(segment) - len(segment.rstrip())
            end = len(segment) - trail
            return (
                segment[:lead]
                + _tip_span(stripped, definition)
                + segment[end:]
            )
    return _TIP_RE.sub(repl, segment)


def _decorate_html_fragment(text: str) -> str:
    if not text:
        return text
    parts = re.split(r"(<[^>]*>)", text)
    for idx in range(0, len(parts), 2):
        parts[idx] = _decorate_text_node(parts[idx])
    return "".join(parts)


def _decorate_text(value: Any) -> str:
    return _decorate_html_fragment(html.escape(str(value)))


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


def _visible_page_text(html_text: str) -> str:
    cleaned = re.sub(
        r"<(script|style)\b[^>]*>.*?</\1>",
        " ",
        html_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    return _normalize_text(cleaned)


def _term_appears(term: str, text: str) -> bool:
    if not term:
        return False
    if len(term) <= 2:
        pattern = (
            r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])"
        )
        return re.search(pattern, text, re.IGNORECASE) is not None
    return term.casefold() in text.casefold()


def _used_definition_groups(
    reference_html: str,
) -> List[tuple[str, List[tuple[str, tuple[str, ...], str]]]]:
    tip_definitions = {
        _normalize_text(match.group(1))
        for match in re.finditer(r'data-tip="([^"]*)"', reference_html)
    }
    visible = _visible_page_text(reference_html)
    groups: List[
        tuple[str, List[tuple[str, tuple[str, ...], str]]]
    ] = []
    for group_name, entries in _DEF_GROUPS_RESOLVED:
        kept: List[tuple[str, tuple[str, ...], str]] = []
        for canonical, aliases, definition in entries:
            terms = (canonical, *aliases)
            if (
                _normalize_text(definition) in tip_definitions
                or any(_term_appears(term, visible) for term in terms)
            ):
                kept.append((canonical, aliases, definition))
        if kept:
            groups.append((group_name, kept))
    return groups


def _glossary_body(
    groups: Sequence[
        tuple[str, List[tuple[str, tuple[str, ...], str]]]
    ] | None = None,
) -> str:
    active_groups = _DEF_GROUPS_RESOLVED if groups is None else groups
    parts: List[str] = []
    for group_name, entries in active_groups:
        items: List[str] = []
        for canonical, _aliases, definition in entries:
            items.append(
                '<p class="glossary-item">'
                f'<span class="glossary-term">'
                f'{html.escape(canonical)}</span> — '
                f'<span class="glossary-def">'
                f'{html.escape(definition)}</span></p>'
            )
        parts.append(
            f'<div class="glossary-group"><h4>{html.escape(group_name)}</h4>'
            + "".join(items) + "</div>"
        )
    return "".join(parts)


def render_summary_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    note: str = "",
    raw_html: bool = False,
) -> str:
    """Render a titled card with a scrollable, sticky-header table."""
    head = "".join(
        f"<th>{_decorate_text(h)}</th>" for h in headers)
    body: List[str] = []
    for row in rows:
        cells = []
        for cell in row:
            text = str(cell)
            numeric = _is_numeric_cell(text)
            if raw_html:
                marked = _decorate_html_fragment(text)
            else:
                marked = _decorate_text(text)
            cells.append(
                f'<td class="num">{marked}</td>'
                if numeric else f"<td>{marked}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    note_html = (
        f'<div class="note">{_decorate_html_fragment(note)}</div>'
        if note else "")
    title_html = (
        f"<h3>{_decorate_text(title)}</h3>" if title else "")
    card_class = "card compact" if len(headers) == 2 else "card"
    return (
        f'<div class="{card_class}">{title_html}<div class="table-wrap">'
        f"<table><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>"
        f"{note_html}</div>"
    )


def _file_size_text(path: Path) -> str:
    try:
        size = path.stat().st_size
    except OSError:
        return "—"
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.2f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} B"


def _raw_file_entry(
    out_dir: Path,
    name: str,
    description: str,
    rows: int | None,
) -> dict[str, Any]:
    return {
        "name": name,
        "href": name,
        "description": description,
        "rows": rows,
        "size": _file_size_text(out_dir / name),
    }


def render_raw_data_card(
    entries: Sequence[Mapping[str, Any]],
) -> str:
    rows: List[List[str]] = []
    for entry in entries:
        name = str(entry["name"])
        href = str(entry.get("href", name))
        row_count = entry.get("rows")
        rows_text = (
            "—" if row_count is None else f"{int(row_count):,} rows"
        )
        rows.append([
            f'<a href="{html.escape(href)}">{html.escape(name)}</a>',
            html.escape(str(entry.get("description", ""))),
            rows_text,
            html.escape(str(entry.get("size", "—"))),
        ])
    return render_summary_table(
        "Raw Data Files",
        ["File", "Description", "Rows", "Size"],
        rows,
        raw_html=True,
        note="Sibling raw data files written alongside this report.",
    )


def _nav_href(anchor: str) -> str:
    text = str(anchor)
    if text.startswith("#") or "/" in text or ".html" in text:
        return text
    return f"#{text}"


def render_html_page(
    title: str,
    subtitle: str,
    kpis: Sequence[tuple[str, str, str]],
    sections: Sequence[str],
    *,
    plotly_js_src: str | bool | None = None,
    back_link: tuple[str, str] | None = None,
    nav: Sequence[tuple[str, str]] | None = None,
) -> str:
    """Assemble a standalone report page inside a constrained container."""
    kpi_parts: List[str] = []
    for label, value, hint in kpis:
        hint_html = (
            f'<div class="hint">{_decorate_text(hint)}</div>'
            if hint else ""
        )
        kpi_parts.append(
            '<div class="kpi">'
            f'<div class="label">{_decorate_text(label)}</div>'
            f'<div class="value">{html.escape(str(value))}</div>'
            f"{hint_html}</div>"
        )
    kpi_html = "".join(kpi_parts)
    if plotly_js_src is True:
        from plotly.offline import get_plotlyjs

        js_tag = f"<script>{get_plotlyjs()}</script>"
    elif isinstance(plotly_js_src, str):
        js_tag = f'<script src="{html.escape(plotly_js_src)}"></script>'
    else:
        js_tag = ""
    back_html = ""
    if back_link:
        href, label = back_link
        text = label or "Back"
        back_html = (
            f'<a class="back" href="{html.escape(str(href))}">'
            f"&larr; {html.escape(str(text))}</a>"
        )
    nav_html = ""
    if nav:
        links = "".join(
            f'<a href="{html.escape(_nav_href(str(anchor)))}">'
            f"{html.escape(str(label))}</a>"
            for anchor, label in nav
        )
        nav_html = f'<nav class="jump-nav">{links}</nav>'
    body = "\n".join(sections)
    kpi_block = (
        f'<div class="kpi-grid">{kpi_html}</div>' if kpi_html else ""
    )
    resize_script = _RESIZE_SCRIPT if plotly_js_src is not None else ""
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, '
        'initial-scale=1">'
        f"<title>{html.escape(title)}</title>"
        f"<style>{_PAGE_CSS}</style>{js_tag}</head><body>"
        '<div class="page">'
        f"{back_html}<h1>{html.escape(title)}</h1>"
        f'<p class="sub">{subtitle}</p>'
        f"{nav_html}{kpi_block}{body}</div>"
        f"{resize_script}{_TIP_SCRIPT}</body></html>"
    )


def render_section(section_id: str, title: str, content: str) -> str:
    """Render a top-level h2 section with an anchor id."""
    return (
        f'<section id="{html.escape(section_id)}">'
        f"<h2>{_decorate_text(title)}</h2>{content}</section>"
    )


def render_details(
    summary: str, body: str, *, details_id: str | None = None
) -> str:
    """Render a collapsed auxiliary disclosures block."""
    id_attr = (
        f' id="{html.escape(details_id)}"' if details_id else ""
    )
    return (
        f'<details class="aux"{id_attr}>'
        f"<summary>{_decorate_text(summary)}</summary>"
        f'<div class="aux-body">{body}</div></details>'
    )


def render_glossary(
    *, details_id: str = "glossary",
    title: str = "Glossary & Metric Definitions",
    reference_html: str | None = None,
) -> str:
    """Render the grouped glossary as a collapsible card.

    When ``reference_html`` is supplied, only definitions referenced by
    that markup (tooltips or visible text) are included.
    """
    if reference_html is None:
        return render_details(title, _glossary_body(), details_id=details_id)
    groups = _used_definition_groups(reference_html)
    count = sum(len(entries) for _name, entries in groups)
    if not count:
        return ""
    summary = f"{title} ({count} terms used on this page)"
    return render_details(
        summary, _glossary_body(groups), details_id=details_id
    )


def _figure_html(fig) -> str:
    return fig.to_html(
        include_plotlyjs=False,
        full_html=False,
        config={"displaylogo": False},
    )


def render_figure_card(
    fig, *, title: str = "", note: str = ""
) -> str:
    """Render a Plotly figure inside a titled card."""
    if title:
        fig.update_layout(title_text="")
    heading = (
        f"<h3>{_decorate_text(title)}</h3>" if title else "")
    note_html = (
        f'<div class="note">{_decorate_text(note)}</div>'
        if note else "")
    return (
        f'<div class="card fig">{heading}'
        f"{_figure_html(fig)}{note_html}</div>"
    )


def _grid(items: Sequence[str], cls: str = "grid-2") -> str:
    return f'<div class="{cls}">' + "".join(items) + "</div>"


def _fig_grid(items: Sequence[tuple], cls: str = "grid-2") -> str:
    cards = []
    for item in items:
        if len(item) == 2:
            fig, title = item
            caption = ""
        else:
            fig, title, caption = item
        cards.append(render_figure_card(fig, title=title, note=caption))
    return _grid(cards, cls=cls)


def _scaled_marker_sizes(
    values: Any,
    max_value: float,
    *,
    base: float = 5.0,
    span: float = 17.0,
    power: float = 1.0,
) -> np.ndarray:
    """Map non-negative metric values to visible node sizes."""
    arr = np.asarray(values, dtype=np.float64)
    top = float(max_value) if np.isfinite(max_value) and max_value > 0 else 1.0
    norm = np.where(
        np.isfinite(arr), np.clip(arr / top, 0.0, 1.0), 0.0)
    return base + span * np.power(norm, power)


def _add_chain(
    fig,
    xyz,
    valid,
    col,
    *,
    name="",
    color="lightgray",
    width=3,
    marker_size=4,
    values=None,
    value_sizes=None,
    colorscale="Viridis",
    value_range=(0.0, 1.0),
    cbar_title="",
    cbar_x=0.24,
    cbar_y=-0.06,
    cbar_len=0.38,
    opacity=1.0,
    show_legend=True,
    show_colorbar=True,
    legendgroup=None,
    mode="lines+markers",
) -> List[int]:
    import plotly.graph_objects as go

    added: List[int] = []
    for n, run in enumerate(_segments(valid)):
        pts = xyz[run]
        if values is not None:
            sizes = (
                np.full(len(xyz), float(marker_size))
                if value_sizes is None else value_sizes
            )
            marker = dict(
                size=sizes[run], color=values[run],
                colorscale=colorscale, cmin=value_range[0],
                cmax=value_range[1],
                showscale=(n == 0 and show_colorbar),
                colorbar=dict(
                    title=dict(text=cbar_title, side="top"),
                    orientation="h", x=cbar_x, xanchor="center",
                    y=cbar_y, yanchor="top", len=cbar_len, thickness=12,
                    thicknessmode="pixels"))
        else:
            marker = dict(size=marker_size, color=color)
        group = legendgroup or name
        legend_visible = n == 0 and bool(name) and show_legend
        if mode == "lines+markers":
            fig.add_trace(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="lines",
                line=dict(color=color, width=width),
                name=f"{name}_line" if name else "",
                legendgroup=group,
                showlegend=False,
                opacity=opacity,
                hoverinfo="skip",
            ), row=1, col=col)
            added.append(len(fig.data) - 1)
            fig.add_trace(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="markers",
                marker=marker,
                name=name,
                legendgroup=group,
                showlegend=legend_visible,
                opacity=opacity,
            ), row=1, col=col)
            added.append(len(fig.data) - 1)
        else:
            trace_kwargs = dict(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode=mode,
                name=name,
                legendgroup=group,
                showlegend=legend_visible,
                opacity=opacity,
            )
            if mode == "markers":
                trace_kwargs["marker"] = marker
            else:
                trace_kwargs["line"] = dict(color=color, width=width)
                trace_kwargs["marker"] = dict(size=0, color=color)
            fig.add_trace(
                go.Scatter3d(**trace_kwargs), row=1, col=col)
            added.append(len(fig.data) - 1)
    return added


def _segments(mask: np.ndarray):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    return np.split(idx, splits)


def _align_structures_to_reference(
    structures: Any, reference: Any
) -> np.ndarray:
    """Align a stack of (L, 3) structures onto one reference by Kabsch."""
    arr = np.asarray(structures, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != ref.shape:
        raise ValueError("structures must have shape (N, L, 3)")
    out = arr.copy()
    valid = np.isfinite(ref).all(axis=-1)
    if valid.any():
        for i in range(arr.shape[0]):
            out[i, valid] = kabsch_align(ref[valid], arr[i, valid])
    return out


def _add_ghost_structure(
    fig, coords, col, *, color="#8a94a6", width=1.2, opacity=0.22,
    name="", showlegend=False,
) -> int:
    import plotly.graph_objects as go

    fig.add_trace(go.Scatter3d(
        x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
        mode="lines", line=dict(color=color, width=width), name=name,
        showlegend=showlegend, opacity=opacity, hoverinfo="skip",
    ), row=1, col=col)
    return len(fig.data) - 1


def _add_gradient_ghost_structure(
    fig, coords, residue_indices, col, *, colorscale="Viridis",
    cmin=0.0, cmax=1.0, opacity=0.3, width=1.2,
    show_markers=False, marker_size=3.0,
) -> int:
    """Add a translucent chain still colored by N→C residue order."""
    import plotly.graph_objects as go

    idx = np.asarray(residue_indices, dtype=np.float64)
    line = dict(
        color=idx, colorscale=colorscale, cmin=cmin, cmax=cmax,
        width=width)
    trace_kwargs = dict(
        x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
        mode="lines+markers" if show_markers else "lines",
        line=line, name="", showlegend=False, opacity=opacity,
        hoverinfo="skip")
    if show_markers:
        trace_kwargs["marker"] = dict(
            size=marker_size, color=idx, colorscale=colorscale,
            cmin=cmin, cmax=cmax, showscale=False,
            line=dict(width=0))
    fig.add_trace(go.Scatter3d(**trace_kwargs), row=1, col=col)
    return len(fig.data) - 1


def _add_ground_truth_ghost(
    fig, coords, col, *, name="Ground truth ghost", showlegend=False,
    opacity=0.85,
) -> List[int]:
    """Add the solid light-gray GT trace used across protein plots."""
    valid = np.ones(len(coords), dtype=bool)
    return _add_chain(
        fig, coords, valid, col, name=name, color="lightgray", width=3,
        marker_size=4, opacity=opacity, show_legend=showlegend,
        legendgroup="Ground Truth", show_colorbar=False)


def _add_gradient_structure(
    fig, coords, residue_indices, col, *, name="",
    colorscale="Viridis", cmin=0.0, cmax=1.0,
    cbar_title="Residue index (N → C)", show_colorbar=True,
    cbar_x=0.24, cbar_y=-0.06, cbar_len=0.38,
    showlegend=False, marker_size=6, line_width=4.0,
) -> int:
    """Add a solid chain colored along residue order (N → C)."""
    import plotly.graph_objects as go

    idx = np.asarray(residue_indices, dtype=np.float64)
    marker = dict(
        size=marker_size, color=idx, colorscale=colorscale,
        cmin=cmin, cmax=cmax, showscale=show_colorbar,
        line=dict(color="white", width=0.5),
    )
    if show_colorbar:
        marker["colorbar"] = dict(
            title=dict(text=cbar_title, side="top"),
            orientation="h", x=cbar_x, xanchor="center",
            y=cbar_y, yanchor="top", len=cbar_len, thickness=12,
            thicknessmode="pixels")
    fig.add_trace(go.Scatter3d(
        x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
        mode="lines+markers",
        line=dict(
            color=idx, colorscale=colorscale, cmin=cmin, cmax=cmax,
            width=line_width),
        marker=marker, name=name, showlegend=showlegend,
    ), row=1, col=col)
    return len(fig.data) - 1


def ensemble_structure_figure(
    member_medoids,
    all_draws=None,
    *,
    medoid_index: int | None = None,
    residue_indices=None,
    true_coords=None,
    title: str = "",
    default_mode: str = "plain",
    height: int = 600,
):
    """Plot M member medoids and all draws with a residue-index toggle."""
    from plotly.colors import qualitative
    from plotly.subplots import make_subplots

    medoids = np.asarray(member_medoids, dtype=np.float64)
    if medoids.ndim != 3 or medoids.shape[-1] != 3:
        raise ValueError("member_medoids must have shape (M, L, 3)")
    n_members, length, _ = medoids.shape
    if medoid_index is None:
        pair_tm = pairwise_tm(medoids)
        medoid_index = int(np.argmax(pair_tm.sum(axis=1)))
    medoid_index = int(np.clip(int(medoid_index), 0, n_members - 1))
    reference = medoids[medoid_index]
    aligned_medoids = np.round(
        _align_structures_to_reference(medoids, reference), 2)
    consensus = aligned_medoids[medoid_index]

    aligned_draws = None
    n_draws = 0
    if all_draws is not None:
        draws = np.asarray(all_draws, dtype=np.float64)
        if draws.ndim == 4:
            draws = draws.reshape(-1, draws.shape[-2], draws.shape[-1])
        if draws.ndim != 3 or draws.shape[1:] != consensus.shape:
            raise ValueError("all_draws must have shape (D, L, 3)")
        aligned_draws = np.round(
            _align_structures_to_reference(draws, reference), 2)
        n_draws = aligned_draws.shape[0]

    indices = (
        np.arange(1, length + 1, dtype=np.float64)
        if residue_indices is None
        else np.asarray(residue_indices, dtype=np.float64)
    )
    if indices.shape != (length,):
        indices = np.arange(1, length + 1, dtype=np.float64)
    cmin, cmax = float(indices.min()), float(indices.max())
    if cmin == cmax:
        cmax = cmin + 1.0

    ncols = 2 if aligned_draws is not None else 1
    panels = [f"Model Ensemble Medoids (M={n_members})"]
    if ncols == 2:
        panels.append(f"All Model Draws (M×K={n_draws})")
    fig = make_subplots(
        rows=1, cols=ncols,
        specs=[[{"type": "scene"}] * ncols],
        subplot_titles=panels, horizontal_spacing=0.03,
    )
    plain_indices: List[int] = []
    index_indices: List[int] = []
    common_indices: List[int] = []

    if true_coords is not None:
        true_arr = np.asarray(true_coords, dtype=np.float64)
        if true_arr.shape == consensus.shape and np.isfinite(true_arr).all():
            aligned_true = np.round(_align_structures_to_reference(
                true_arr[None], reference)[0], 2)
            for col in range(1, ncols + 1):
                common_indices.extend(_add_ground_truth_ghost(
                    fig, aligned_true, col,
                    name="Ground truth ghost" if col == 1 else "",
                    showlegend=(col == 1)))

    palette = qualitative.Plotly
    valid = np.ones(length, dtype=bool)
    for member in range(n_members):
        is_consensus = member == medoid_index
        idxs = _add_chain(
            fig, aligned_medoids[member], valid, 1,
            name=f"model {member:02d}",
            color=palette[member % len(palette)],
            width=4.5 if is_consensus else 2.2,
            marker_size=6 if is_consensus else 4,
            opacity=1.0 if is_consensus else 0.42,
            show_legend=False)
        plain_indices.extend(idxs)

    if aligned_draws is not None:
        per_model = n_draws // n_members if n_members else n_draws
        per_model = max(per_model, 1)
        for draw_idx in range(n_draws):
            model_idx = draw_idx // per_model
            plain_indices.append(_add_ghost_structure(
                fig, aligned_draws[draw_idx], 2,
                color=palette[model_idx % len(palette)],
                width=1.4, opacity=0.17))

    index_indices.append(_add_gradient_structure(
        fig, consensus, indices, 1, name="Consensus medoid (N → C)",
        cmin=cmin, cmax=cmax, cbar_x=0.24, cbar_y=-0.06,
        cbar_len=0.36, show_colorbar=True))
    for member in range(n_members):
        if member == medoid_index:
            continue
        index_indices.append(_add_gradient_ghost_structure(
            fig, aligned_medoids[member], indices, 1,
            cmin=cmin, cmax=cmax, opacity=0.42, width=1.4,
            show_markers=True, marker_size=3.5))
    if aligned_draws is not None:
        index_indices.append(_add_gradient_structure(
            fig, consensus, indices, 2, name="Consensus medoid (N → C)",
            cmin=cmin, cmax=cmax, show_colorbar=False))
        for draw_idx in range(n_draws):
            index_indices.append(_add_gradient_ghost_structure(
                fig, aligned_draws[draw_idx], indices, 2,
                cmin=cmin, cmax=cmax, opacity=0.20, width=1.1))

    def visibility(mode: str) -> List[bool]:
        vis = [False] * len(fig.data)
        for i in common_indices:
            vis[i] = True
        source = plain_indices if mode == "plain" else index_indices
        for i in source:
            vis[i] = True
        return vis

    plain_vis = visibility("plain")
    index_vis = visibility("index")
    active = 0 if default_mode == "plain" else 1
    initial = plain_vis if active == 0 else index_vis
    for i, flag in enumerate(initial):
        fig.data[i].visible = flag
    fig.update_scenes(
        xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
        aspectmode="data", camera=dict(eye=dict(x=1.0, y=1.0, z=1.0)))
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=height, margin=dict(l=10, r=10, t=75, b=150),
        paper_bgcolor="white", showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.24,
                    x=0.5, xanchor="center"),
        updatemenus=[dict(
            type="buttons", direction="right", showactive=True,
            active=active, x=0.01, xanchor="left", y=1.14,
            yanchor="bottom", bgcolor="white", bordercolor="#bbb",
            font=dict(size=12),
            buttons=[
                dict(label="Plain", method="update",
                     args=[{"visible": plain_vis}]),
                dict(label="Residue Index", method="update",
                     args=[{"visible": index_vis}]),
            ])],
    )
    return fig


def _finite_max(values: Any) -> float:
    if values is None:
        return 1e-10
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(finite.max()) if finite.size else 1e-10


def _resolve_estimator(
    scores: Mapping[str, np.ndarray], estimator: str = "auto"
) -> str:
    has_unbiased = False
    for key in (
        "local_within_unbiased", "local_between_unbiased",
        "within_unbiased", "between_unbiased", "local_total_unbiased",
        "total_unbiased",
    ):
        if key in scores:
            arr = np.asarray(scores[key], dtype=np.float64)
            if np.isfinite(arr).any():
                has_unbiased = True
                break
    if estimator == "auto":
        return "unbiased" if has_unbiased else "plugin"
    if estimator not in ("unbiased", "plugin"):
        raise ValueError(f"Unknown estimator: {estimator!r}")
    if estimator == "unbiased" and not has_unbiased:
        return "plugin"
    return estimator


def _score_fields(
    scores: Mapping[str, np.ndarray], resolved: str
) -> dict[str, Any]:
    suffix = "_unbiased" if resolved == "unbiased" else ""
    fields: dict[str, Any] = {}
    for base in (
        "within", "between", "total", "local_within", "local_between",
        "local_total",
    ):
        key = f"{base}{suffix}"
        fields[base] = (
            np.asarray(scores[key], dtype=np.float64)
            if key in scores else None
        )
    if (
        fields["local_total"] is None
        and fields["local_within"] is not None
        and fields["local_between"] is not None
    ):
        fields["local_total"] = (
            fields["local_within"] + fields["local_between"])
    if (
        fields["total"] is None
        and fields["within"] is not None
        and fields["between"] is not None
    ):
        fields["total"] = fields["within"] + fields["between"]
    return fields


_ESTIMATOR_LABEL = {"unbiased": "Unbiased", "plugin": "Plug-in"}


def _offdiag_mean(matrix: Any) -> float:
    if matrix is None:
        return float("nan")
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return float("nan")
    rows, cols = np.triu_indices(arr.shape[0], k=1)
    vals = arr[rows, cols]
    vals = vals[np.isfinite(vals)]
    return float(vals.mean()) if vals.size else float("nan")


def _nanmean_or_nan(values: Any) -> float:
    if values is None:
        return float("nan")
    arr = np.asarray(values, dtype=np.float64)
    vals = arr[np.isfinite(arr)]
    return float(vals.mean()) if vals.size else float("nan")


def _log_positive_mask(values: Any) -> np.ndarray:
    """Finite positive values safe for a logarithmic axis."""
    arr = np.asarray(values, dtype=np.float64)
    return np.isfinite(arr) & (arr > 0.0)


def _histogram_figure(
    values, *, title: str = "", xaxis_title: str, nbins: int = 30,
    height: int = 340, color: str = "#2b6cb0",
):
    import plotly.graph_objects as go

    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    fig = go.Figure(go.Histogram(
        x=arr, nbinsx=nbins, marker_color=color))
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        height=height, margin=dict(l=58, r=18, t=48, b=48),
        paper_bgcolor="white", showlegend=False,
        xaxis_title=xaxis_title,
    )
    return fig


def _scatter_figure(
    x, y, *, title: str = "", xaxis_title: str, yaxis_title: str,
    priority_mask=None, priority_label: str = "flagged",
    marker_label: str = "proteins", height: int = 340,
    log_x: bool = False, log_y: bool = False, diagonal: bool = False,
    color: str = "#4a7fb5",
):
    import plotly.graph_objects as go

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    if log_x:
        keep &= _log_positive_mask(x)
    if log_y:
        keep &= _log_positive_mask(y)
    fig = go.Figure()
    if priority_mask is not None:
        pm = np.asarray(priority_mask, dtype=bool) & keep
        fig.add_trace(go.Scatter(
            x=x[keep & ~pm], y=y[keep & ~pm], mode="markers",
            name="proper-fold",
            marker=dict(size=6, color=color, opacity=0.75)))
        fig.add_trace(go.Scatter(
            x=x[pm], y=y[pm], mode="markers", name=priority_label,
            marker=dict(size=8, color="#c0392b", symbol="diamond")))
    else:
        fig.add_trace(go.Scatter(
            x=x[keep], y=y[keep], mode="markers", name=marker_label,
            marker=dict(size=6, color=color, opacity=0.75)))
    if diagonal and keep.any():
        xs = np.concatenate([x[keep], y[keep]])
        lo = float(xs.min())
        hi = float(xs.max())
        if log_x or log_y:
            positive = xs[xs > 0]
            if positive.size:
                lo, hi = float(positive.min()), float(positive.max())
        if lo == hi:
            lo, hi = lo * 0.9, hi * 1.1
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[lo, hi], mode="lines", name="y = x",
            line=dict(color="#8b95a3", width=1.5, dash="dash")))
    if (log_x or log_y) and not bool(keep.any()):
        fig.add_annotation(
            text="No positive finite values for log axis",
            xref="paper", yref="paper", x=0.5, y=0.5,
            xanchor="center", yanchor="middle", showarrow=False,
            font=dict(size=12, color="#8b95a3"))
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        height=height, margin=dict(l=60, r=18, t=48, b=52),
        paper_bgcolor="white",
        xaxis_title=xaxis_title, yaxis_title=yaxis_title,
        legend=dict(orientation="h", yanchor="bottom", y=1.0,
                    xanchor="right", x=1.0),
    )
    if log_x:
        fig.update_xaxes(type="log", dtick=1)
    if log_y:
        fig.update_yaxes(type="log", dtick=1)
    return fig


_PROTEIN_TABLE_ORDER = (
    ("Protein ID", "id", None),
    ("Chain", "chain", None),
    ("Valid Length", "length", None),
    ("K", "K", None),
    ("Medoid Index", "medoid", None),
    ("TM Mean (SO(3))", "tm_mean", 3),
    ("TM Medoid (SO(3))", "tm_medoid", 3),
    ("TM Oracle (SO(3))", "tm_oracle", 3),
    ("TM Mirror-Inv (O(3))", "tm_mirror_inv_mean", 3),
    ("Hard lDDT-Cα (medoid)", "lddt_ca_hard_medoid", 4),
    ("Hard lDDT-Cα (mean over K draws)", "lddt_ca_hard_mean", 4),
    ("Smooth lDDT-Cα (medoid, sigmoid)", "lddt_ca_smooth_medoid", 4),
    ("RMSD Medoid (Å)", "rmsd_medoid_angstrom", 3),
    ("GDT-TS", "gdt_ts", 3),
    ("Bond Length Error (Å)", "bond_len_err_angstrom", 4),
    ("Steric Clash Excess (Å/res)", "clash_excess_per_res_angstrom", 4),
    ("Chirality Right (%)", "chirality_right_pct", 2),
    ("Mirror Flip (%)", "mirror_flip_pct", 2),
    ("Mean Cα RMSF (Å)", "rmsf_mean_angstrom", 4),
    ("Mean Pairwise Dist σ (Å)", "pairwise_dist_std_mean_angstrom", 4),
    ("Checkpoint", "checkpoint", None),
)


_PROTEIN_HEADLINE_KEYS = frozenset({
    "tm_mean",
    "tm_medoid",
    "tm_oracle",
    "tm_mirror_inv_mean",
    "lddt_ca_hard_medoid",
    "lddt_ca_hard_mean",
    "rmsd_medoid_angstrom",
    "bond_len_err_angstrom",
    "clash_excess_per_res_angstrom",
    "chirality_right_pct",
    "mirror_flip_pct",
})


def _protein_metric_rows(
    source: Mapping[str, Any],
    *,
    exclude_keys: frozenset[str] = frozenset(),
) -> List[tuple[str, str]]:
    rows: List[tuple[str, str]] = []
    for label, key, digits in _PROTEIN_TABLE_ORDER:
        if key in exclude_keys:
            continue
        if key not in source or source[key] is None:
            continue
        value = source[key]
        text = str(value) if digits is None else _fmt(value, digits)
        rows.append((label, text))
    return rows


def protein_figure(
    coords, true=None, valid=None, *, lddt=None, lddt_hard=None,
    rmsf=None, medoid=0, title="", residue_indices=None,
):
    """Build a 1x2 3D structure figure with clean subplot titles."""
    from plotly.colors import qualitative
    from plotly.subplots import make_subplots

    coords = np.asarray(coords, dtype=np.float32)
    valid = (
        np.asarray(valid) > 0 if valid is not None
        else np.ones(coords.shape[1], dtype=bool)
    )
    K = int(coords.shape[0])
    medoid = int(np.clip(medoid, 0, K - 1))
    true_arr = None
    if true is not None:
        candidate = np.asarray(true, dtype=np.float32)
        if candidate.shape == (coords.shape[1], 3):
            t_values = candidate[valid]
            if t_values.size and np.isfinite(t_values).all():
                true_arr = candidate
    has_gt = true_arr is not None

    res_indices = (
        np.arange(1, coords.shape[1] + 1, dtype=np.float64)
        if residue_indices is None
        else np.asarray(residue_indices, dtype=np.float64)
    )
    if res_indices.shape != (coords.shape[1],):
        res_indices = np.arange(1, coords.shape[1] + 1, dtype=np.float64)
    aligned = np.zeros_like(coords)
    tms = None
    if has_gt:
        t_valid = true_arr[valid]
        tms = np.zeros(K, dtype=np.float32)
        for k in range(K):
            aligned[k, valid] = kabsch_align(t_valid, coords[k, valid])
            tms[k] = calculate_tm_score(aligned[k, valid], t_valid)
        true_m = np.where(
            valid[:, None], true_arr, 0.0).astype(np.float32)
    else:
        reference = coords[medoid][valid]
        for k in range(K):
            aligned[k, valid] = kabsch_align(reference, coords[k, valid])
        true_m = None

    panels = [
        "Ground Truth vs. Medoid" if has_gt else "Prediction (Medoid)"
    ]
    if K > 1:
        panels.append(f"All K Samples (K={K})")
    fig = make_subplots(
        rows=1, cols=len(panels),
        specs=[[{"type": "scene"}] * len(panels)],
        subplot_titles=panels, horizontal_spacing=0.03,
    )
    cbar_x = 0.24 if K > 1 else 0.5

    if has_gt:
        _add_chain(
            fig, true_m, valid, 1, name="Ground Truth", color="lightgray",
            width=3, marker_size=4, show_legend=True,
            legendgroup="Ground Truth")

    pred = aligned[medoid]
    groups: dict[str, List[int]] = {}
    groups["plain"] = _add_chain(
        fig, pred, valid, 1, name="prediction", color="#1f77b4",
        width=3, marker_size=5, show_legend=False, legendgroup="prediction")

    def bad_size(badness):
        return _scaled_marker_sizes(badness, 1.0, base=5.0, span=17.0)

    lddt_used = None
    lddt_label = None
    if has_gt and lddt_hard is not None:
        lddt_used = np.asarray(lddt_hard, dtype=np.float32)
        lddt_label = "Hard lDDT-Cα"
    elif has_gt and lddt is not None:
        lddt_used = np.asarray(lddt, dtype=np.float32)
        lddt_label = "Smooth lDDT-Cα"
    if lddt_used is not None:
        vals = np.where(valid, lddt_used[medoid], 0.0)
        badness = 1.0 - np.clip(vals, 0.0, 1.0)
        groups["lddt"] = _add_chain(
            fig, pred, valid, 1, name="lddt", color="#555555", width=2.5,
            values=vals, value_sizes=bad_size(badness),
            colorscale="RdYlBu", value_range=(0.0, 1.0),
            cbar_title=f"per-residue {lddt_label} vs truth (blue=good)",
            cbar_x=cbar_x, show_legend=False)

    if has_gt:
        err = np.linalg.norm(pred - true_m, axis=-1)
        err = np.where(valid, err, 0.0).astype(np.float32)
        emax = max(float(err[valid].max()), 1e-3) if valid.any() else 1.0
        groups["error"] = _add_chain(
            fig, pred, valid, 1, name="error", color="#555555", width=2.5,
            values=err, value_sizes=bad_size(err / emax),
            colorscale="RdYlBu_r", value_range=(0.0, emax),
            cbar_title="per-residue Cα error (Å, vs truth; blue=good)",
            cbar_x=cbar_x, show_legend=False)

    if rmsf is not None:
        vals = np.where(valid, np.asarray(rmsf, dtype=np.float32), 0.0)
        rmax = max(float(vals[valid].max()), 1e-3) if valid.any() else 1.0
        groups["rmsf"] = _add_chain(
            fig, pred, valid, 1, name="rmsf", color="#555555", width=2.5,
            values=vals, value_sizes=bad_size(vals / rmax),
            colorscale="RdYlBu_r", value_range=(0.0, rmax),
            cbar_title="ensemble RMSF (Å, confidence; blue=good)",
            cbar_x=cbar_x, show_legend=False)

    sample_indices: List[int] = []
    if K > 1:
        if has_gt:
            _add_chain(
                fig, true_m, valid, 2, name="Ground Truth",
                color="lightgray", width=2, marker_size=3,
                show_legend=False, legendgroup="Ground Truth")
        palette = qualitative.Plotly
        first_other = next((k for k in range(K) if k != medoid), None)
        for k in range(K):
            is_medoid = k == medoid
            sample_indices.extend(_add_chain(
                fig, aligned[k], valid, 2,
                name="Medoid" if is_medoid else "Other Samples",
                color=palette[k % len(palette)],
                width=4 if is_medoid else 2,
                marker_size=6 if is_medoid else 4,
                opacity=1.0 if is_medoid else 0.55,
                show_legend=(is_medoid or k == first_other),
                legendgroup="Medoid" if is_medoid else "Other Samples"))

    segments = _segments(valid)
    valid_indices = res_indices[valid]
    cmin = float(valid_indices.min()) if valid_indices.size else 0.0
    cmax = float(valid_indices.max()) if valid_indices.size else 1.0
    if cmin == cmax:
        cmax = cmin + 1.0
    index_traces: List[int] = []
    for n, run in enumerate(segments):
        index_traces.append(_add_gradient_structure(
            fig, pred[run], res_indices[run], 1,
            name="Medoid (N → C)", cmin=cmin, cmax=cmax,
            cbar_x=cbar_x, cbar_y=-0.06, cbar_len=0.38,
            show_colorbar=(n == 0), showlegend=(n == 0)))
    if K > 1:
        for run in segments:
            index_traces.append(_add_gradient_structure(
                fig, pred[run], res_indices[run], 2,
                name="Medoid (N → C)", cmin=cmin, cmax=cmax,
                show_colorbar=False, showlegend=False))
        for k in range(K):
            if k == medoid:
                continue
            for run in segments:
                index_traces.append(_add_gradient_ghost_structure(
                    fig, aligned[k][run], res_indices[run], 2,
                    cmin=cmin, cmax=cmax, opacity=0.38, width=1.3,
                    show_markers=True, marker_size=3.0))
    if index_traces:
        groups["index"] = index_traces

    labels = {
        "plain": "Plain", "error": "Cα Error (Å)",
        "rmsf": "RMSF (Å)", "index": "Residue Index",
    }
    if "lddt" in groups:
        labels["lddt"] = lddt_label or "lDDT"
    default = "lddt" if "lddt" in groups else "plain"
    for key, idxs in groups.items():
        for idx in idxs:
            fig.data[idx].visible = (key == default)

    def visible_for(mode):
        vis = [True] * len(fig.data)
        for key, idxs in groups.items():
            if key != mode:
                for idx in idxs:
                    vis[idx] = False
        if mode == "index":
            for idx in sample_indices:
                vis[idx] = False
        return vis

    buttons = [
        dict(label=labels[key], method="update",
             args=[{"visible": visible_for(key)}])
        for key in groups
    ]
    fig.update_scenes(
        xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
        aspectmode="data", camera=dict(eye=dict(x=1.0, y=1.0, z=1.0)))
    fig.update_layout(
        title=dict(text=title, xref="paper", yref="paper",
                   x=0.012, xanchor="left", y=0.995, yanchor="top"),
        height=620, margin=dict(l=10, r=10, t=95, b=125),
        paper_bgcolor="white", showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.32,
                    x=0.5, xanchor="center"),
        updatemenus=[dict(
            type="buttons", direction="right", showactive=True,
            active=list(groups).index(default),
            x=0.01, xanchor="left", y=1.14, yanchor="bottom",
            bgcolor="white", bordercolor="#bbb", font=dict(size=12),
            buttons=buttons)],
    )
    return fig


def protein_profile_figure(
    indices, *, lddt=None, lddt_label: str = "Hard lDDT-Cα",
    err_ca=None, rmsf=None, title: str = "", height: int = 360,
):
    """Build a synchronized medoid profile: error/variance and RMSF."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    indices = np.asarray(indices)
    has_top = lddt is not None or err_ca is not None
    has_bottom = rmsf is not None
    if has_top and has_bottom:
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
            specs=[[{"secondary_y": True}], [{}]])
        top_row, bottom_row, x_row = 1, 2, 2
    elif has_top:
        fig = make_subplots(
            rows=1, cols=1, specs=[[{"secondary_y": True}]])
        top_row, bottom_row, x_row = 1, None, 1
    else:
        fig = make_subplots(rows=1, cols=1)
        top_row, bottom_row, x_row = None, 1, 1

    if lddt is not None:
        vals = 1.0 - np.asarray(lddt, dtype=np.float64)
        fig.add_trace(go.Scatter(
            x=indices, y=vals, mode="lines+markers",
            name=f"1 − {lddt_label}",
            line=dict(color="#c0392b", width=1.8),
            marker=dict(size=4, color="#c0392b"),
            hovertemplate=(
                "Residue %{x}<br>1 − " + lddt_label
                + " = %{y:.4f}<extra></extra>"
            ),
        ), row=top_row, col=1, secondary_y=False)
        fig.update_yaxes(
            title_text=f"1 − {lddt_label}", range=[0.0, 1.0],
            row=top_row, col=1, secondary_y=False)
    if err_ca is not None:
        fig.add_trace(go.Scatter(
            x=indices, y=np.asarray(err_ca, dtype=np.float64),
            mode="lines+markers", name="Ground-truth Cα Error (Å)",
            line=dict(color="#e67e22", width=1.8, dash="dot"),
            marker=dict(size=4, color="#e67e22"),
            hovertemplate=(
                "Residue %{x}<br>Ground-truth Cα error = %{y:.3f} Å"
                "<extra></extra>"
            ),
        ), row=top_row, col=1, secondary_y=True)
        fig.update_yaxes(
            title_text="Ground-truth Cα error (Å)", row=top_row, col=1,
            secondary_y=True)
    if rmsf is not None:
        fig.add_trace(go.Scatter(
            x=indices, y=np.asarray(rmsf, dtype=np.float64),
            mode="lines+markers", name="Ensemble RMSF (Å)",
            line=dict(color="#2563eb", width=1.8),
            marker=dict(size=4, color="#2563eb"),
            hovertemplate=(
                "Residue %{x}<br>Ensemble RMSF = %{y:.4f} Å"
                "<extra></extra>"
            ),
        ), row=bottom_row, col=1)
        fig.update_yaxes(
            title_text="RMSF (Å)", row=bottom_row, col=1)
    fig.update_xaxes(
        title_text="Residue Position (0-indexed)", row=x_row, col=1)
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=height, margin=dict(l=58, r=62, t=50, b=48),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def write_protein_html(
    path,
    coords,
    true=None,
    valid=None,
    *,
    lddt=None,
    lddt_hard=None,
    rmsf=None,
    medoid=0,
    title="",
    subtitle=None,
    metrics=None,
    residue_indices=None,
    plotly_js="directory",
    js_dir=None,
    js_depth=0,
    back_link=None,
    glossary_href: str = "../evaluation_report.html#glossary",
) -> Path:
    """Write a clean per-protein page with headline + auxiliary sections."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    coords_arr = np.asarray(coords, dtype=np.float32)
    valid_arr = (
        np.asarray(valid) > 0 if valid is not None
        else np.ones(coords_arr.shape[1], dtype=bool)
    )
    K = int(coords_arr.shape[0])
    medoid = int(np.clip(int(medoid), 0, K - 1))
    true_arr = None
    if true is not None:
        candidate = np.asarray(true, dtype=np.float32)
        if (
            candidate.shape == (coords_arr.shape[1], 3)
            and valid_arr.any()
            and np.isfinite(candidate[valid_arr]).all()
        ):
            true_arr = candidate
    res_idx_full = (
        np.arange(1, coords_arr.shape[1] + 1, dtype=np.float64)
        if residue_indices is None
        else np.asarray(residue_indices, dtype=np.float64)
    )
    if res_idx_full.shape != (coords_arr.shape[1],):
        res_idx_full = np.arange(
            1, coords_arr.shape[1] + 1, dtype=np.float64)
    computed: dict[str, Any] = {"K": K, "medoid": medoid}
    profile_err_ca = None
    if true_arr is not None:
        t_valid = true_arr[valid_arr]
        tms = np.array([
            calculate_tm_score(
                kabsch_align(t_valid, coords_arr[k, valid_arr]), t_valid)
            for k in range(K)
        ])
        aligned_med = kabsch_align(
            t_valid, coords_arr[medoid, valid_arr])
        profile_err_ca = np.linalg.norm(
            aligned_med - t_valid, axis=-1)
        computed.update({
            "tm_mean": float(tms.mean()),
            "tm_medoid": float(tms[medoid]),
            "tm_oracle": float(tms.max()),
            "rmsd_medoid_angstrom": rmsd_after_alignment(
                aligned_med, t_valid),
        })
    if lddt_hard is not None and valid_arr.any():
        hard = np.asarray(lddt_hard, dtype=np.float64)
        if hard.ndim == 2:
            computed.setdefault(
                "lddt_ca_hard_mean",
                float(np.nanmean(hard[:, valid_arr])))
            computed.setdefault(
                "lddt_ca_hard_medoid",
                float(np.nanmean(hard[medoid][valid_arr])))
    if lddt is not None and valid_arr.any():
        smooth = np.asarray(lddt, dtype=np.float64)
        if smooth.ndim == 2:
            computed.setdefault(
                "lddt_ca_smooth_medoid",
                float(np.nanmean(smooth[medoid][valid_arr])))
    source: dict[str, Any] = dict(computed)
    source.update({
        key: value for key, value in _normalized(metrics).items()
        if value is not None
    })

    def triple(*keys: str, digits: int = 3) -> str:
        parts = []
        for key in keys:
            value = _metric_value(source, key)
            parts.append(
                "—" if not np.isfinite(value)
                else f"{value:.{digits}f}")
        return " / ".join(parts)

    headline_rows = [
        ["TM Mean / Medoid / Oracle",
         triple("tm_mean", "tm_medoid", "tm_oracle", digits=3)],
        ["TM Mirror-Inv (O(3))",
         _fmt(source.get("tm_mirror_inv_mean"), 4)],
        ["Hard lDDT-Cα (K-draw mean / medoid)",
         triple("lddt_ca_hard_mean", "lddt_ca_hard_medoid", digits=4)],
        ["RMSD Medoid (Å)", _fmt(source.get("rmsd_medoid_angstrom"), 3)],
        ["Bond Length Error (Å)",
         _fmt(source.get("bond_len_err_angstrom"), 4)],
        ["Steric Clash Excess (Å/res)",
         _fmt(source.get("clash_excess_per_res_angstrom"), 4)],
        ["Chirality Right (%)",
         _fmt(source.get("chirality_right_pct"), 2)],
        ["Mirror Flip (%)", _fmt(source.get("mirror_flip_pct"), 2)],
    ]
    headline = render_summary_table(
        "Headline Summary", ["Metric", "Value"], headline_rows,
        note=("TM scores use proper-rotation Kabsch (SO(3)); TM Mirror-Inv "
              "is the O(3) mirror-invariant fold score."))
    full_rows = _protein_metric_rows(
        source, exclude_keys=_PROTEIN_HEADLINE_KEYS)
    full_table = render_summary_table(
        "Additional Metrics (not shown above)", ["Metric", "Value"],
        full_rows,
        note=("Metrics already displayed in the Headline Summary table are "
              "omitted. Hard lDDT-Cα uses thresholds 0.5/1/2/4 Å at "
              "15 Å cutoff; Smooth lDDT-Cα uses a sigmoid surrogate "
              "(max ≈0.804 at zero error)."))
    fig = protein_figure(
        coords_arr, true_arr, valid_arr, lddt=lddt, lddt_hard=lddt_hard,
        rmsf=rmsf, medoid=medoid, title="",
        residue_indices=res_idx_full)
    figure_title = (
        "3D Structure — Ground Truth vs. Medoid & Samples"
        if true_arr is not None
        else "3D Structure — Prediction & Sample Ensemble"
    )
    available = []
    if lddt_hard is not None:
        available.append("Hard lDDT-Cα")
    elif lddt is not None:
        available.append("Smooth lDDT-Cα")
    if true_arr is not None:
        available.append("Cα Error (Å)")
    if rmsf is not None:
        available.append("RMSF (Å)")
    available.append(
        "Residue Index (medoid solid N→C gradient, other samples "
        "translucent N→C ghosts)")
    metric_text = "; ".join(available)
    if true_arr is not None:
        figure_caption = (
            "Left: ground-truth Cα trace (light-gray ghost) and the "
            f"K={K} sample medoid; right: ground-truth ghost plus all "
            f"K={K} samples aligned onto the ground truth. "
            f"Toggle buttons: Plain; {metric_text}.")
    else:
        figure_caption = (
            f"No ground truth shown; K={K} samples are aligned onto the "
            f"medoid. Toggle buttons: Plain; {metric_text}.")
    figure_card = render_figure_card(
        fig, title=figure_title, note=figure_caption)

    profile_card = None
    if valid_arr.any():
        profile_lddt = None
        profile_label = "Hard lDDT-Cα"
        if lddt_hard is not None:
            arr = np.asarray(lddt_hard, dtype=np.float64)
            if arr.ndim == 2:
                profile_lddt = arr[medoid][valid_arr]
        elif lddt is not None:
            arr = np.asarray(lddt, dtype=np.float64)
            if arr.ndim == 2:
                profile_lddt = arr[medoid][valid_arr]
                profile_label = "Smooth lDDT-Cα"
        profile_rmsf = (
            None if rmsf is None
            else np.asarray(rmsf, dtype=np.float64)[valid_arr]
        )
        profile_parts = []
        if profile_lddt is not None:
            profile_parts.append(
                f"top: medoid 1 − {profile_label} (left axis)")
        if profile_err_ca is not None:
            profile_parts.append("ground-truth Cα error (Å, right axis)")
        if profile_rmsf is not None:
            profile_parts.append("ensemble RMSF Å (bottom panel)")
        if profile_parts:
            profile_fig = protein_profile_figure(
                res_idx_full[valid_arr], lddt=profile_lddt,
                lddt_label=profile_label, err_ca=profile_err_ca,
                rmsf=profile_rmsf)
            profile_title = (
                "Per-Residue Profile — Medoid vs Ground Truth"
                if true_arr is not None
                else "Per-Residue Profile — Ensemble RMSF"
            )
            profile_card = render_figure_card(
                profile_fig, title=profile_title,
                note=("Residue profile: " + "; ".join(profile_parts)
                      + "."))

    details = render_details(
        f"Auxiliary Diagnostics — Additional Metrics "
        f"({len(full_rows)} not shown above)",
        full_table, details_id="auxiliary")

    display_title = title or "Protein"
    context = subtitle
    if not context or context == display_title:
        context = "Per-protein diagnostic view"
    js_root = Path(js_dir) if js_dir is not None else path.parent
    js_src = resolve_plotlyjs(js_root, plotly_js, depth=js_depth)
    sections = [headline, figure_card]
    if profile_card is not None:
        sections.append(profile_card)
    sections.append(details)
    page = render_html_page(
        display_title, context, [], sections,
        plotly_js_src=js_src, back_link=back_link,
        nav=[("auxiliary", "Auxiliary Diagnostics"),
             (glossary_href, "Glossary")],
    )
    path.write_text(page, encoding="utf-8")
    return path


def uncertainty_backbone_figure(
    xyz, indices, scores: Mapping[str, np.ndarray], *, title: str = "",
    estimator: str = "auto", true_coords=None,
):
    """Build a shared-colorbar 1x2 3D local-variance backbone figure."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    xyz = np.asarray(xyz, dtype=np.float64)
    indices = np.asarray(indices)
    if len(xyz) != len(indices):
        raise ValueError(
            f"xyz length {len(xyz)} does not match indices length "
            f"{len(indices)}"
        )
    resolved = _resolve_estimator(scores, estimator)
    label = _ESTIMATOR_LABEL[resolved]
    fields = _score_fields(scores, resolved)
    local_ale = fields["local_within"]
    local_epi = fields["local_between"]
    if local_ale is None:
        local_ale = np.full(len(indices), np.nan)
    if local_epi is None:
        local_epi = np.full(len(indices), np.nan)
    shared_max = max(
        _finite_max(local_ale), _finite_max(local_epi), 1e-10)
    fig = make_subplots(
        rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            f"Local Aleatoric — {label} (Å²)",
            f"Local Epistemic — {label} (Å²)",
        ),
        horizontal_spacing=0.03,
    )
    valid = np.isfinite(xyz).all(axis=-1)
    for col in (1, 2):
        _add_chain(
            fig, xyz, valid, col, name="", color="lightgray", width=3,
            mode="lines", show_legend=False, show_colorbar=False)
    if true_coords is not None:
        true_arr = np.asarray(true_coords, dtype=np.float64)
        if true_arr.shape == xyz.shape and np.isfinite(true_arr).all():
            aligned_true = _align_structures_to_reference(
                true_arr[None], xyz)[0]
            for col in (1, 2):
                _add_ground_truth_ghost(
                    fig, aligned_true, col,
                    name="Ground truth ghost" if col == 1 else "",
                    showlegend=(col == 1))
    cbar_col = 2 if np.isfinite(local_epi).any() else 1
    cbar = dict(
        title=dict(text=f"Local variance (Å²) — {label}", side="top"),
        orientation="h", x=0.5, xanchor="center", y=-0.08, yanchor="top",
        len=0.55, thickness=12, thicknessmode="pixels")
    for col, values, trace_name in (
        (1, local_ale, "local aleatoric"),
        (2, local_epi, "local epistemic"),
    ):
        finite = np.isfinite(values)
        sizes = _scaled_marker_sizes(
            values, shared_max, base=5.0, span=15.0)
        if finite.any():
            _add_chain(
                fig, xyz, finite, col, name=trace_name, color="#555555",
                mode="markers", values=values, value_sizes=sizes,
                colorscale="Magma", value_range=(0.0, shared_max),
                cbar_title=f"Local variance (Å²) — {label}",
                cbar_x=0.5, cbar_y=-0.08, cbar_len=0.55,
                show_colorbar=(col == cbar_col), show_legend=False)
        else:
            marker = dict(
                size=5, color=[], colorscale="Magma", cmin=0.0,
                cmax=shared_max, showscale=(col == cbar_col),
                colorbar=cbar)
            fig.add_trace(go.Scatter3d(
                x=[], y=[], z=[], mode="markers", marker=marker,
                showlegend=False), row=1, col=col)
    fig.update_scenes(
        xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
        aspectmode="data", camera=dict(eye=dict(x=1.0, y=1.0, z=1.0)))
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=520, margin=dict(l=10, r=10, t=70, b=95),
        paper_bgcolor="white",
    )
    return fig


def uncertainty_matrix_figure(
    scores: Mapping[str, np.ndarray], indices, *, title: str = "",
    estimator: str = "auto",
):
    """Build a shared-colorbar 1x2 pairwise-distance variance heatmap."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    indices = np.asarray(indices)
    resolved = _resolve_estimator(scores, estimator)
    label = _ESTIMATOR_LABEL[resolved]
    fields = _score_fields(scores, resolved)
    within = fields["within"]
    between = fields["between"]
    shared_max = max(
        _finite_max(within), _finite_max(between), 1e-10)
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f"Pairwise Aleatoric — {label} (Å²)",
            f"Pairwise Epistemic — {label} (Å²)",
        ),
        horizontal_spacing=0.08,
    )
    for col, matrix, trace_name, showscale in (
        (1, within, "aleatoric", False),
        (2, between, "epistemic", True),
    ):
        if matrix is None:
            continue
        colorbar = None
        if showscale:
            colorbar = dict(
                title=dict(
                    text=f"Pair variance (Å²) — {label}", side="top"),
                x=1.02, xanchor="left", y=0.5, yanchor="middle",
                len=0.82, thickness=12)
        fig.add_trace(go.Heatmap(
            z=matrix, x=indices, y=indices, colorscale="Magma",
            zmin=0.0, zmax=shared_max, showscale=showscale,
            colorbar=colorbar, showlegend=False,
            hovertemplate=(
                f"{trace_name} pair ({label})<br>i=%{{x}}, j=%{{y}}"
                "<br>variance=%{z:.4f}<extra></extra>"
            ),
        ), row=1, col=col)
        anchor = "x" if col == 1 else "x2"
        fig.update_xaxes(
            title_text="Residue Position (0-indexed)",
            constrain="domain", row=1, col=col)
        fig.update_yaxes(
            title_text="Residue Position (0-indexed)",
            scaleanchor=anchor, scaleratio=1, constrain="domain",
            row=1, col=col)
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=470, margin=dict(l=55, r=95, t=55, b=50),
        paper_bgcolor="white",
    )
    return fig


def uncertainty_profile_figure(
    indices, scores: Mapping[str, np.ndarray], *, title: str = "",
    estimator: str = "auto",
):
    """Build a clean 1D per-residue local uncertainty profile."""
    import plotly.graph_objects as go

    indices = np.asarray(indices)
    resolved = _resolve_estimator(scores, estimator)
    label = _ESTIMATOR_LABEL[resolved]
    fields = _score_fields(scores, resolved)
    fig = go.Figure()
    neighbor_count = scores.get("neighbor_count")
    neighbors = None
    if neighbor_count is not None:
        candidate = np.asarray(neighbor_count, dtype=np.float64)
        if candidate.shape == indices.shape:
            neighbors = candidate
    for values, trace_name, color in (
        (fields["local_within"], f"Local Aleatoric — {label}",
         "#2b6cb0"),
        (fields["local_between"], f"Local Epistemic — {label}",
         "#c0392b"),
        (fields["local_total"], f"Local Total — {label}", "#27ae60"),
    ):
        if values is None:
            continue
        if neighbors is not None:
            hovertemplate = (
                f"{trace_name}<br>Residue Position %{{x}}"
                "<br>neighbours=%{customdata}"
                "<br>variance=%{y:.4f} Å²<extra></extra>"
            )
        else:
            hovertemplate = (
                f"{trace_name}<br>Residue Position %{{x}}"
                "<br>variance=%{y:.4f} Å²<extra></extra>"
            )
        trace = go.Scatter(
            x=indices, y=values, mode="lines+markers", name=trace_name,
            line=dict(color=color, width=1.5),
            marker=dict(size=4, color=color),
            hovertemplate=hovertemplate)
        if neighbors is not None:
            trace.customdata = neighbors
        fig.add_trace(trace)
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=350, margin=dict(l=58, r=18, t=50, b=48),
        paper_bgcolor="white",
        xaxis_title="Residue Position (0-indexed)",
        yaxis_title="Variance (Å²)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def _uncertainty_summary_rows(
    scores: Mapping[str, np.ndarray],
    resolved: str,
    *,
    metrics: Mapping[str, Any] | None = None,
    cutoff: float | None = None,
) -> List[tuple[str, str]]:
    rows: List[tuple[str, str]] = []
    info = _normalized(metrics)
    protein_id = info.get("id")
    if protein_id is not None:
        rows.append(("Protein ID", str(protein_id)))
    if info.get("chain") is not None:
        rows.append(("Chain", str(info["chain"])))
    if info.get("length") is not None:
        rows.append(("Valid Length", str(int(info["length"]))))
    cut = cutoff if cutoff is not None else scores.get("cutoff")
    if cut is not None:
        rows.append(("Cutoff (Å)", _fmt(cut, 1)))
    rows.append(("Active Estimator", _ESTIMATOR_LABEL[resolved]))
    entries = (
        ("Aleatoric Var (global, pairwise)", "within", _offdiag_mean),
        ("Epistemic Var (global, pairwise)", "between", _offdiag_mean),
        ("Total Var (global, pairwise)", "total", _offdiag_mean),
        ("Aleatoric Var (local)", "local_within", _nanmean_or_nan),
        ("Epistemic Var (local)", "local_between", _nanmean_or_nan),
        ("Total Var (local)", "local_total", _nanmean_or_nan),
    )
    for label, base, reducer in entries:
        plugin = reducer(scores.get(base))
        unbiased = reducer(scores.get(f"{base}_unbiased"))
        rows.append((f"{label} — Plug-in (Å²)", _fmt(plugin, 4)))
        rows.append((f"{label} — Unbiased (Å²)", _fmt(unbiased, 4)))
    fields = _score_fields(scores, resolved)
    global_total = _offdiag_mean(fields["total"])
    global_epistemic = _offdiag_mean(fields["between"])
    local_total = _nanmean_or_nan(fields["local_total"])
    active = _ESTIMATOR_LABEL[resolved]
    rows.append((
        f"Implied RMS Spread (global, {active}) (Å)",
        _fmt(
            np.sqrt(max(global_total, 0.0))
            if np.isfinite(global_total) else float("nan"), 4),
    ))
    rows.append((
        f"Implied RMS Spread (local, {active}) (Å)",
        _fmt(
            np.sqrt(max(local_total, 0.0))
            if np.isfinite(local_total) else float("nan"), 4),
    ))
    fraction = (
        100.0 * global_epistemic / global_total
        if np.isfinite(global_total) and global_total > 0
        else float("nan")
    )
    rows.append((
        f"Global Epistemic Share (global, {active}) (%)",
        _fmt(fraction, 2)))
    counts = scores.get("neighbor_count")
    if counts is not None:
        arr = np.asarray(counts, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            rows.append((
                "Neighbor Count (min / median / max)",
                f"{int(arr.min())} / {int(np.median(arr))} / "
                f"{int(arr.max())}",
            ))
    if info:
        for label, key, digits in (
            ("TM Mean (SO(3))", "tm_mean", 4),
            ("TM Mirror-Inv (O(3))", "tm_mirror_inv_mean", 4),
            ("Hard lDDT-Cα (mean over M×K draws)",
             "lddt_ca_hard_mean", 4),
            ("Smooth lDDT-Cα (mean over member medoids)",
             "lddt_ca_smooth_medoid", 4),
            ("RMSD Medoid (Å)", "rmsd_medoid_angstrom", 3),
            ("Mean Cα RMSF (Å)", "rmsf_mean_angstrom", 4),
        ):
            if info.get(key) is not None:
                rows.append((label, _fmt(info[key], digits)))
    return rows


def _uncertainty_additional_rows(
    scores: Mapping[str, np.ndarray],
    resolved: str,
    *,
    metrics: Mapping[str, Any] | None = None,
    cutoff: float | None = None,
) -> List[tuple[str, str]]:
    rows = _uncertainty_summary_rows(
        scores, resolved, metrics=metrics, cutoff=cutoff)
    info = _normalized(metrics)
    active = _ESTIMATOR_LABEL[resolved]
    headline_labels = {
        "Active Estimator",
        "Global Epistemic Share (%)",
        "Neighbor Count (min / median / max)",
    }
    if info.get("tm_mean") is not None:
        headline_labels.add("TM Mean (SO(3))")
    if info.get("lddt_ca_hard_mean") is not None:
        headline_labels.add("Hard lDDT-Cα (mean over M×K draws)")
    active_suffix = f"— {active} (Å²)"
    out: List[tuple[str, str]] = []
    for label, value in rows:
        if label in headline_labels:
            continue
        if label.startswith("Implied RMS Spread"):
            continue
        if label.startswith("Global Epistemic Share (global,"):
            continue
        if label.endswith(active_suffix):
            continue
        out.append((label, value))
    return out


def _var_triple(ale: float, epi: float, total: float) -> str:
    def cell(value: float) -> str:
        if not np.isfinite(value):
            return "—"
        rms = math.sqrt(max(value, 0.0))
        return f"{value:.3f} ({rms:.2f} Å)"

    return (
        f"Ale {cell(ale)} · Epi {cell(epi)} · Tot {cell(total)}"
    )


def write_uncertainty_html(
    path,
    xyz,
    indices,
    scores: Mapping[str, np.ndarray],
    *,
    title: str = "",
    subtitle: str | None = None,
    estimator: str = "auto",
    metrics: Mapping[str, Any] | None = None,
    cutoff: float | None = None,
    member_medoids=None,
    all_draws=None,
    ens_medoid_index: int | None = None,
    true_coords=None,
    plotly_js: str = "directory",
    js_dir=None,
    js_depth: int = 0,
    back_link=None,
    glossary_href: str = "../ensemble_report.html#glossary",
) -> Path:
    """Write a per-protein uncertainty page with split cards + auxiliary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved = _resolve_estimator(scores, estimator)
    label = _ESTIMATOR_LABEL[resolved]
    fields = _score_fields(scores, resolved)
    global_ale = _offdiag_mean(fields["within"])
    global_epi = _offdiag_mean(fields["between"])
    global_tot = _offdiag_mean(fields["total"])
    local_ale = _nanmean_or_nan(fields["local_within"])
    local_epi = _nanmean_or_nan(fields["local_between"])
    local_tot = _nanmean_or_nan(fields["local_total"])
    info = _normalized(metrics)
    rows: List[tuple[str, str]] = [
        ("Active Estimator", label),
        ("Global (Å², RMS Å)",
         _var_triple(global_ale, global_epi, global_tot)),
        ("Local 15 Å (Å², RMS Å)",
         _var_triple(local_ale, local_epi, local_tot)),
    ]
    fraction = (
        100.0 * global_epi / global_tot
        if np.isfinite(global_epi) and np.isfinite(global_tot)
        and global_tot > 0 else float("nan")
    )
    rows.append(("Global Epistemic Share (%)", _fmt(fraction, 2)))
    counts = scores.get("neighbor_count")
    if counts is not None:
        arr = np.asarray(counts, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            rows.append((
                "Neighbor Count (min / median / max)",
                f"{int(arr.min())} / {int(np.median(arr))} / "
                f"{int(arr.max())}",
            ))
    if info.get("tm_mean") is not None:
        rows.append(("TM Mean (SO(3))", _fmt(info.get("tm_mean"), 4)))
    if info.get("lddt_ca_hard_mean") is not None:
        rows.append((
            "Hard lDDT-Cα (mean over M×K draws)",
            _fmt(info.get("lddt_ca_hard_mean"), 4)))
    headline = render_summary_table(
        "Headline Summary", ["Metric", "Value"], rows,
        note=("Active estimator values are highlighted; variances are in "
              "Å². Global variances average over all off-diagonal residue "
              "pairs (self-pairs excluded); local variances average each "
              "residue's neighbours within 15 Å."))

    gt_note = (
        "Ground truth is the solid light-gray ghost."
        if true_coords is not None
        else "No ground truth reference is included on this page.")
    cards = []
    if member_medoids is not None:
        fig_structure = ensemble_structure_figure(
            member_medoids, all_draws, medoid_index=ens_medoid_index,
            residue_indices=indices, true_coords=true_coords)
        structure_caption = (
            "Left: M member-medoid structures aligned onto the "
            "pairwise-TM consensus medoid; right: all M×K individual "
            "model draws aligned onto the same consensus medoid. "
            "Residue Index shows the consensus medoid solid with an "
            "N→C sequence gradient and all other structures as "
            "translucent N→C-colored ghosts; Plain colors each "
            f"member/draw by source model. {gt_note}")
        cards.append(render_figure_card(
            fig_structure,
            title="Ensemble Structure Spread — Model Medoids & All Draws",
            note=structure_caption))
    fig_backbone = uncertainty_backbone_figure(
        xyz, indices, scores, title="", estimator=resolved,
        true_coords=true_coords)
    fig_matrix = uncertainty_matrix_figure(
        scores, indices, title="", estimator=resolved)
    fig_profile = uncertainty_profile_figure(
        indices, scores, title="", estimator=resolved)
    cards.extend([
        render_figure_card(
            fig_backbone,
            title=(f"3D Local Variance Backbones — {label} estimator"),
            note=("Consensus ensemble-medoid geometry colored by local "
                  f"aleatoric (within-model, left) and local epistemic "
                  f"(between-model, right) variance in Å² with a shared "
                  f"color scale ({label} estimator; 15 Å cutoff). "
                  f"{gt_note}")),
        render_figure_card(
            fig_matrix,
            title=(f"Pairwise Distance Variance Matrices — {label} "
                   "estimator"),
            note=("Pairwise Cα-distance variance matrices in Å²: "
                  "aleatoric (within-model, left) and epistemic "
                  f"(between-model, right), {label} estimator.")),
        render_figure_card(
            fig_profile,
            title=f"Per-Residue Uncertainty Profile — {label} estimator",
            note=("Local (15 Å cutoff) aleatoric, epistemic and total "
                  f"variance along residue position ({label} estimator, "
                  "Å²); hover includes neighbour count.")),
    ])
    aux_rows = _uncertainty_additional_rows(
        scores, resolved, metrics=metrics, cutoff=cutoff)
    aux_table = render_summary_table(
        "Additional Metrics (not shown above)", ["Metric", "Value"],
        aux_rows,
        note=("Metrics already displayed in the Headline Summary table are "
              "omitted. The non-active estimator variance components and "
              "other extra metrics are shown here; variances are in Å²."))
    details = render_details(
        f"Auxiliary Diagnostics — Additional Metrics "
        f"({len(aux_rows)} not shown above)",
        aux_table, details_id="auxiliary")

    display_title = title or "Uncertainty"
    context = subtitle
    if not context or context == display_title:
        context = f"Ensemble UQ · {label} estimator"
    js_root = Path(js_dir) if js_dir is not None else path.parent
    js_src = resolve_plotlyjs(js_root, plotly_js, depth=js_depth)
    page = render_html_page(
        display_title, context, [],
        [headline, *cards, details],
        plotly_js_src=js_src, back_link=back_link,
        nav=[("auxiliary", "Auxiliary Diagnostics"),
             (glossary_href, "Glossary")],
    )
    path.write_text(page, encoding="utf-8")
    return path


def _value_array(
    records: Sequence[Mapping[str, Any]], *keys: str
) -> np.ndarray:
    return np.array(
        [_metric_value(record, *keys) for record in records],
        dtype=np.float64)


def _link_map(links: Mapping[Any, str] | None) -> dict[int, str]:
    out: dict[int, str] = {}
    for key, value in (links or {}).items():
        try:
            out[int(key)] = str(value)
        except (TypeError, ValueError):
            continue
    return out


def _protein_cell(
    protein_id: Any, index: int, link_by_idx: Mapping[int, str]
) -> str:
    text = html.escape(str(protein_id))
    href = link_by_idx.get(index)
    if not href:
        return text
    return f'<a href="{html.escape(href)}">{text}</a>'


def _eval_curated_rows(
    records: Sequence[Mapping[str, Any]],
    link_by_idx: Mapping[int, str],
) -> List[List[str]]:
    n = len(records)
    if not n:
        return []
    tm = np.array(
        [_metric_value(record, "tm_mean") for record in records],
        dtype=np.float64)
    if link_by_idx:
        chosen = [i for i in link_by_idx if 0 <= i < n]
    else:
        order = np.argsort(-np.nan_to_num(tm, nan=-np.inf))
        chosen = order[:min(n, 9)].tolist()
    chosen = sorted(chosen, key=lambda i: -tm[i]
                    if np.isfinite(tm[i]) else np.inf)
    count = len(chosen)
    third = max(1, count // 3)
    groups: List[tuple[str, List[int]]] = [
        ("Best", chosen[:third]),
        ("Median", chosen[third:2 * third]),
        ("Worst", chosen[2 * third:]),
    ]
    rows: List[List[str]] = []
    for group, indices in groups:
        for idx in indices:
            rec = records[idx]
            rows.append([
                group,
                _protein_cell(rec.get("id", ""), idx, link_by_idx),
                _fmt(rec.get("length"), 0),
                _fmt(_metric_value(rec, "tm_mean"), 3),
                _fmt(_metric_value(rec, "lddt_ca_hard_mean"), 4),
                _fmt(_metric_value(rec, "rmsd_medoid_angstrom"), 3),
                _fmt(_metric_value(rec, "mirror_flip_pct"), 2),
            ])
    return rows


_EVALUATION_CSV_FIELDS = (
    "index", "id", "chain", "length", "medoid", "tm_mean", "tm_medoid",
    "tm_oracle", "tm_std", "tm_mirror_inv_mean", "mirror_flip_pct",
    "gdt_ts", "rmsd_medoid_angstrom", "bond_len_err_angstrom",
    "clash_excess_per_res_angstrom", "chirality_right_pct",
    "lddt_ca_hard_mean", "lddt_ca_hard_medoid",
    "lddt_ca_smooth_medoid", "rmsf_mean_angstrom",
    "pairwise_dist_std_mean_angstrom", "K", "checkpoint",
)


def _write_evaluation_csv(
    out_dir: Path, records: Sequence[Mapping[str, Any]]
) -> Path:
    csv_path = out_dir / "evaluation_per_protein.csv"
    rows = [{**record, "index": i} for i, record in enumerate(records)]
    present = {key for row in rows for key in row}
    fieldnames = [key for key in _EVALUATION_CSV_FIELDS if key in present]
    fieldnames.extend(
        sorted(key for key in present if key not in fieldnames)
    )
    if not fieldnames:
        fieldnames = list(_EVALUATION_CSV_FIELDS)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def write_evaluation_report(
    out_dir: Path | str,
    *,
    summary: Mapping[str, Any],
    per_protein: Sequence[Mapping[str, Any]],
    links: Mapping[int, str] | None = None,
    title: str = "Evaluation Report",
    plotly_js: str = "directory",
    include_full_tables: bool = False,
) -> Path:
    """Write the refined single-model evaluation report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    js_src = resolve_plotlyjs(out_dir, plotly_js, depth=0)
    records = [normalize_metrics(dict(record)) for record in per_protein]
    link_by_idx = _link_map(links)
    n = len(records)
    _write_evaluation_csv(out_dir, records)
    raw_entries = [
        _raw_file_entry(
            out_dir,
            "evaluation_per_protein.csv",
            f"Per-protein evaluation metrics ({n} proteins).",
            n,
        ),
    ]
    for name, description, rows in (
        ("summary.json", "Run-level evaluation summary.", None),
        (
            "per_protein.json",
            f"Per-protein JSON records ({n} proteins).",
            n,
        ),
    ):
        if (out_dir / name).is_file():
            raw_entries.append(
                _raw_file_entry(out_dir, name, description, rows)
            )
    tm = _value_array(records, "tm_mean")
    tm_medoid = _value_array(records, "tm_medoid")
    tm_mirror = _value_array(records, "tm_mirror_inv_mean")
    lddt_hard = _value_array(records, "lddt_ca_hard_mean")
    lddt_hard_medoid = _value_array(records, "lddt_ca_hard_medoid")
    lddt_smooth = _value_array(records, "lddt_ca_smooth_medoid")
    rmsd = _value_array(records, "rmsd_medoid_angstrom")
    bond = _value_array(records, "bond_len_err_angstrom")
    clash = _value_array(records, "clash_excess_per_res_angstrom")
    chirality = _value_array(records, "chirality_right_pct")
    mirror = _value_array(records, "mirror_flip_pct")
    rmsf = _value_array(records, "rmsf_mean_angstrom")
    lengths = np.array([
        _metric_value(record, "length") for record in records
    ], dtype=np.float64)
    kpi_rows = [
        ("Proteins", str(n),
         f"K={summary.get('K', '—')} · split={summary.get('split', '—')}"),
        ("TM Mean (SO(3))", _mean_text(tm),
         f"Medoid {_mean_text(tm_medoid)} · Mirror-Inv "
         f"{_mean_text(tm_mirror)}"),
        ("Hard lDDT-Cα (mean over K draws)", _mean_text(lddt_hard),
         f"Medoid {_mean_text(lddt_hard_medoid)}"),
        ("RMSD Medoid (Å)", _mean_text(rmsd, 3), "proper Kabsch"),
        ("Local Geometry", f"Bond {_mean_text(bond, 3)} Å",
         f"Clash {_mean_text(clash, 4)} Å/res"),
        ("Chirality & Flips", f"{_mean_text(chirality, 1)}% right",
         f"{_mean_text(mirror, 1)}% mirror flip"),
    ]

    headline_figs = [
        (_histogram_figure(
            tm, xaxis_title="TM Mean (SO(3))", height=340),
         "TM Mean (SO(3)) distribution",
         "Per-protein TM Mean against ground truth using proper-rotation "
         "Kabsch (SO(3)); higher is better."),
        (_histogram_figure(
            lddt_hard, xaxis_title="Hard lDDT-Cα", height=340),
         "Hard lDDT-Cα (mean over K draws) distribution",
         "Per-protein mean Hard lDDT-Cα over K draws against ground "
         "truth (hard thresholds 0.5/1/2/4 Å at 15 Å cutoff); higher is "
         "better."),
        (_scatter_figure(
            lengths, tm, xaxis_title="Valid length (residues)",
            yaxis_title="TM Mean (SO(3))", height=340),
         "TM Mean (SO(3)) vs. Chain Length",
         "Per-protein TM Mean (SO(3)) vs valid chain length in residues."),
        (_scatter_figure(
            tm, tm_mirror, xaxis_title="TM Mean (SO(3))",
            yaxis_title="TM Mirror-Inv (O(3))",
            priority_mask=tm_mirror > tm + 1e-9,
            priority_label="mirror-inv > SO(3)",
            diagonal=True, height=340),
         "TM Mean (SO(3)) vs. TM Mirror-Inv (O(3))",
         "Proper-rotation TM Mean vs mirror-invariant TM (O(3)); the "
         "dashed y=x line is the reference, points above prefer mirrored "
         "folds (red diamonds)."),
    ]
    charts_section = render_section(
        "charts", "Headline Diagnostics", _fig_grid(headline_figs))

    curated_rows = _eval_curated_rows(records, link_by_idx)
    curated_table = render_summary_table(
        "Curated Examples — Best 3 / Median 3 / Worst 3",
        ["Group", "Protein", "L", "TM Mean (SO(3))",
         "Hard lDDT-Cα (mean over K draws)", "RMSD Medoid (Å)",
         "Mirror Flip %"],
        curated_rows, raw_html=True,
        note=("Balanced examples ranked by TM Mean; rows link to the "
              "per-protein pages below."))
    examples_section = render_section(
        "examples", "Curated Examples", curated_table)

    secondary = _fig_grid([
        (_histogram_figure(rmsd, xaxis_title="RMSD (Å)", height=320),
         "RMSD Medoid (Å) distribution",
         "Per-protein medoid RMSD after Kabsch alignment to ground truth."),
        (_histogram_figure(
            bond, xaxis_title="Bond length error (Å)", height=320),
         "Bond Length Error (Å) distribution",
         "Per-protein mean absolute Cα–Cα bond-length deviation from "
         "3.80 Å."),
        (_scatter_figure(
            rmsf, tm, xaxis_title="Mean Cα RMSF (Å)",
            yaxis_title="TM Mean (SO(3))", height=320),
         "TM Mean (SO(3)) vs. Mean Cα RMSF (Å)",
         "Per-protein TM Mean vs mean Cα RMSF within the K sample draws "
         "(Å; larger means more within-model spread)."),
    ], cls="grid-3")
    full_headers = [
        "#", "Protein", "Chain", "L", "TM Mean (SO(3))",
        "TM Medoid (SO(3))", "TM Mirror-Inv (O(3))",
        "Hard lDDT-Cα (mean over K draws)",
        "Smooth lDDT-Cα (medoid)", "RMSD Medoid (Å)",
        "Mirror Flip %",
    ]
    full_rows: List[List[str]] = []
    for i, rec in enumerate(records):
        full_rows.append([
            str(i),
            _protein_cell(rec.get("id", ""), i, link_by_idx),
            html.escape(str(rec.get("chain", ""))),
            _fmt(rec.get("length"), 0),
            _fmt(_metric_value(rec, "tm_mean"), 3),
            _fmt(_metric_value(rec, "tm_medoid"), 3),
            _fmt(_metric_value(rec, "tm_mirror_inv_mean"), 3),
            _fmt(_metric_value(rec, "lddt_ca_hard_mean"), 4),
            _fmt(_metric_value(rec, "lddt_ca_smooth_medoid"), 4),
            _fmt(_metric_value(rec, "rmsd_medoid_angstrom"), 3),
            _fmt(_metric_value(rec, "mirror_flip_pct"), 2),
        ])
    full_block = ""
    if include_full_tables:
        full_table = render_summary_table(
            f"Full Per-Protein Table ({n} proteins)", full_headers,
            full_rows, raw_html=True,
            note=("Hard lDDT-Cα uses hard thresholds 0.5/1/2/4 Å at 15 Å "
                  "cutoff; Smooth lDDT-Cα uses the same thresholds with "
                  "a sigmoid surrogate (max ≈0.804 at zero error)."))
        full_block = (
            '<h3 style="margin-top:18px">Full Per-Protein Table</h3>'
            + full_table
        )
    meta_keys = (
        ("Checkpoint", "checkpoint"), ("Split", "split"),
        ("Sampler", "sampler"), ("Tau", "tau"),
        ("Sample steps", "steps"), ("K", "K"), ("Seed", "seed"),
        ("Proteins", "n_proteins"),
        ("Seconds / protein", "seconds_per_protein"),
    )
    meta_rows = [
        [label, html.escape(str(summary[key]))]
        for label, key in meta_keys if key in summary
    ]
    meta_table = render_summary_table(
        "Run Metadata", ["Field", "Value"], meta_rows, raw_html=True,
        note=("Hard lDDT-Cα = hard thresholds 0.5/1/2/4 Å at 15 Å cutoff; "
              "Smooth lDDT-Cα = same thresholds, sigmoid surrogate "
              "(max ≈0.804 at zero error)."))
    raw_card = render_raw_data_card(raw_entries)
    aux_body = (
        '<h3>Secondary Diagnostics</h3>' + secondary
        + full_block
        + meta_table
        + raw_card
    )
    label = (
        "Auxiliary Diagnostics — Secondary Charts, Full Per-Protein Table "
        f"({n} proteins), Run Metadata & Raw Data Files"
        if include_full_tables else
        "Auxiliary Diagnostics — Secondary Charts, Run Metadata & "
        "Raw Data Files"
    )
    details = render_details(label, aux_body, details_id="auxiliary")

    ckpt_raw = summary.get("checkpoint")
    if ckpt_raw:
        ckpt_path = Path(str(ckpt_raw))
        short_ckpt = (
            f"{ckpt_path.parent.name}/{ckpt_path.name}"
            if ckpt_path.parent.name else ckpt_path.name
        )
    else:
        short_ckpt = "—"
    sub_parts = [
        f"{key}={summary.get(key)}"
        for key in ("split", "sampler", "tau", "K", "steps")
        if summary.get(key) is not None
    ]
    sub_parts.append(f"checkpoint={short_ckpt}")
    subtitle = " · ".join(sub_parts)
    nav = [
        ("charts", "Headline Diagnostics"),
        ("examples", "Curated Examples"),
        ("auxiliary", "Auxiliary Diagnostics"),
        ("glossary", "Glossary"),
    ]
    body_sections = [charts_section, examples_section, details]
    glossary = render_glossary(
        reference_html="\n".join(body_sections)
    )
    sections = [*body_sections, glossary] if glossary else body_sections
    page = render_html_page(
        title, subtitle, kpi_rows,
        sections,
        plotly_js_src=js_src, nav=nav)
    path = out_dir / "evaluation_report.html"
    path.write_text(page, encoding="utf-8")
    return path


def _mean_std_text(mean: Any, std: Any, digits: int = 4) -> str:
    mean_f = _metric_value({"m": mean}, "m")
    if not np.isfinite(mean_f):
        return "—"
    std_f = _metric_value({"s": std}, "s")
    if not np.isfinite(std_f):
        return _fmt(mean_f, digits)
    return f"{_fmt(mean_f, digits)} ± {_fmt(std_f, digits)}"


def _member_range(
    members: Sequence[Mapping[str, Any]], key: str
) -> tuple[float, float, float]:
    values = np.array(
        [_metric_value(member, key) for member in members],
        dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return float("nan"), float("nan"), float("nan")
    return float(finite.mean()), float(finite.min()), float(finite.max())


def _member_range_text(
    mean: float, low: float, high: float, digits: int = 4
) -> str:
    if not np.isfinite(mean):
        return "—"
    if not np.isfinite(low) or not np.isfinite(high):
        return _fmt(mean, digits)
    return (
        f"{_fmt(mean, digits)} ({_fmt(low, digits)}–{_fmt(high, digits)})"
    )


def write_ensemble_report(
    out_dir: Path | str,
    *,
    summary: Mapping[str, Any],
    per_protein: Sequence[Mapping[str, Any]],
    links: Mapping[int, str] | None = None,
    title: str = "Ensemble UQ Report",
    plotly_js: str = "directory",
    include_full_tables: bool = False,
) -> Path:
    """Write the refined ensemble UQ report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    js_src = resolve_plotlyjs(out_dir, plotly_js, depth=0)
    records = list(per_protein)
    link_by_idx = _link_map(links)
    aggregates = summary.get("aggregates", {}) or {}
    members = summary.get("members") or []
    consensus = summary.get("consensus") or None
    M = summary.get("M", "—")
    K = summary.get("K", "—")
    N = summary.get("N", len(records))
    cutoff = summary.get("cutoff")

    def agg_mean(key: str) -> float:
        item = aggregates.get(key) or {}
        return _metric_value(item, "mean")

    def agg_std(key: str) -> float:
        item = aggregates.get(key) or {}
        return _metric_value(item, "std")

    ale_mean = agg_mean("aleatoric_global_unbiased")
    epi_mean = agg_mean("epistemic_global_unbiased")
    total_mean = agg_mean("total_global_unbiased")
    share_mean = agg_mean("epistemic_fraction_global_unbiased_pct")
    ratio = (
        100.0 * epi_mean / (epi_mean + ale_mean)
        if np.isfinite(epi_mean) and np.isfinite(ale_mean)
        and (epi_mean + ale_mean) > 0 else float("nan")
    )
    tm_ens = (
        _metric_value(consensus, "ensemble_medoid_tm_mean")
        if consensus else float("nan")
    )
    tm_member = (
        _metric_value(consensus, "member_tm_mean")
        if consensus else float("nan")
    )
    delta = (
        tm_ens - tm_member
        if np.isfinite(tm_ens) and np.isfinite(tm_member) else float("nan")
    )
    kpi_rows = [
        ("Ensemble", f"M={M} · K={K}",
         f"N={N} · split={summary.get('split', '—')}"),
        ("Ens-Medoid TM (SO(3))", _fmt(tm_ens, 4),
         f"{delta:+.4f} vs. single member {_fmt(tm_member, 4)}"
         if np.isfinite(delta) else "No ground truth"),
        ("Global Epistemic — Unbiased (Å²)", _fmt(epi_mean, 4),
         f"RMS {_fmt(math.sqrt(max(epi_mean, 0.0)), 2)} Å"
         if np.isfinite(epi_mean) else "—"),
        ("Global Aleatoric — Unbiased (Å²)", _fmt(ale_mean, 4),
         f"RMS {_fmt(math.sqrt(max(ale_mean, 0.0)), 2)} Å"
         if np.isfinite(ale_mean) else "—"),
        ("Global Epistemic Share — Unbiased (%)",
         f"{_fmt(share_mean, 1)}%" if np.isfinite(share_mean) else "—",
         f"Ratio of global means: {_fmt(ratio, 1)}%"
         if np.isfinite(ratio) else "—"),
    ]

    def decomp_row(label: str, ukey: str, pkey: str) -> List[str]:
        mean = agg_mean(ukey)
        std = agg_std(ukey)
        plugin = agg_mean(pkey)
        rms = math.sqrt(max(mean, 0.0)) if np.isfinite(mean) else float("nan")
        return [
            label,
            _mean_std_text(mean, std, 4),
            _fmt(rms, 2),
            _fmt(plugin, 4),
        ]

    decomp_rows = [
        decomp_row("Global Aleatoric", "aleatoric_global_unbiased",
                   "aleatoric_global_plugin"),
        decomp_row("Global Epistemic", "epistemic_global_unbiased",
                   "epistemic_global_plugin"),
        decomp_row("Global Total", "total_global_unbiased",
                   "total_global_plugin"),
        decomp_row("Local 15 Å Aleatoric", "aleatoric_local_unbiased",
                   "aleatoric_local_plugin"),
        decomp_row("Local 15 Å Epistemic", "epistemic_local_unbiased",
                   "epistemic_local_plugin"),
        decomp_row("Local 15 Å Total", "total_local_unbiased",
                   "total_local_plugin"),
    ]
    decomp_table = render_summary_table(
        "Variance Decomposition (Unbiased vs. Plug-in)",
        ["Component", "Unbiased Mean ± Std (Å²)", "RMS (Å)",
         "Plug-in Mean (Å²)"],
        decomp_rows, raw_html=True,
        note=("Unbiased values are finite-K bias-corrected; RMS = "
              "sqrt(mean unbiased variance)."))

    member_tm = _member_range(members, "tm_mean")
    member_mir = _member_range(members, "tm_mirror_inv_mean")
    member_hard = _member_range(members, "lddt_ca_hard_mean")
    member_bond = _member_range(members, "bond_len_err_angstrom")
    if consensus:
        cons_rows = [
            ["TM (SO(3))",
             _member_range_text(*member_tm, 4),
             _fmt(_metric_value(consensus, "ensemble_medoid_tm_mean"), 4)],
            ["TM Mirror-Inv (O(3))",
             _member_range_text(*member_mir, 4),
             _fmt(_metric_value(
                 consensus, "ensemble_medoid_tm_mirror_inv_mean"), 4)],
            ["Hard lDDT-Cα",
             _member_range_text(*member_hard, 4),
             _fmt(_metric_value(
                 consensus, "ensemble_medoid_lddt_ca_hard_mean"), 4)],
            ["Bond Err (Å)",
             _member_range_text(*member_bond, 4), "—"],
        ]
    else:
        cons_rows = [
            ["TM (SO(3))", _member_range_text(*member_tm, 4), "—"],
            ["TM Mirror-Inv (O(3))",
             _member_range_text(*member_mir, 4), "—"],
            ["Hard lDDT-Cα", _member_range_text(*member_hard, 4), "—"],
            ["Bond Err (Å)", _member_range_text(*member_bond, 4), "—"],
        ]
    consensus_table = render_summary_table(
        "Ensemble Consensus & Member Spread",
        ["Metric", "Single member mean (min–max)",
         "Ensemble medoid"],
        cons_rows, raw_html=True,
        note=("Member spread is min–max across the M member summaries; "
              "ensemble values come from pairwise-TM medoid consensus."))
    overview = _grid([decomp_table, consensus_table])

    ale_glob = _value_array(records, "aleatoric_global_unbiased")
    epi_glob = _value_array(records, "epistemic_global_unbiased")
    total_glob = _value_array(records, "total_global_unbiased")
    ale_loc = _value_array(records, "aleatoric_local_unbiased")
    epi_loc = _value_array(records, "epistemic_local_unbiased")
    share = _value_array(records, "epistemic_fraction_global_unbiased_pct")
    fig_global = _scatter_figure(
        ale_glob, epi_glob,
        xaxis_title="Global Aleatoric Var — Unbiased (Å²)",
        yaxis_title="Global Epistemic Var — Unbiased (Å²)",
        log_x=True, log_y=True, diagonal=True, marker_label="proteins",
        height=360)
    fig_share = _histogram_figure(
        share,
        xaxis_title="Global Epistemic Share — Unbiased (%)",
        height=360)
    charts = _fig_grid([
        (fig_global, "Global Aleatoric vs. Epistemic — Unbiased (Å²) "
         "(log–log)",
         "Per-protein global aleatoric vs epistemic variance (Unbiased, "
         "Å²), log–log; dashed y=x line marks equal contributions. "
         "Points above the line are epistemic-dominated."),
        (fig_share, "Per-Protein Global Epistemic Share — Unbiased (%)",
         "Histogram of per-protein global epistemic share of total global "
         "variance (%)."),
    ])
    charts_section = render_section(
        "charts", "Uncertainty Charts", charts)

    n_rec = len(records)
    raw_entries = [
        _raw_file_entry(
            out_dir,
            "ensemble_per_protein.csv",
            f"Per-protein ensemble UQ metrics ({n_rec} proteins).",
            n_rec,
        ),
        _raw_file_entry(
            out_dir,
            "ensemble_summary.json",
            "Ensemble-level UQ summary (aggregates, consensus, members).",
            None,
        ),
    ]
    epi_order = np.argsort(-np.nan_to_num(epi_glob, nan=-np.inf))
    top_epi = set(int(i) for i in epi_order[:3])
    remaining = [int(i) for i in epi_order if int(i) not in top_epi]
    ale_order = sorted(
        remaining, key=lambda i: -float(np.nan_to_num(
            ale_glob[i], nan=-np.inf)))
    top_ale = set(ale_order[:3])
    remaining2 = [i for i in ale_order if i not in top_ale]
    low_order = sorted(
        remaining2, key=lambda i: float(np.nan_to_num(
            total_glob[i], nan=np.inf)))
    low_unc = set(low_order[:3])

    def group_label(index: int) -> str:
        if index in top_epi:
            return "High Epistemic"
        if index in top_ale:
            return "High Aleatoric"
        if index in low_unc:
            return "Low Uncertainty"
        return "Highlighted"

    linked = [i for i in sorted(link_by_idx) if 0 <= i < n_rec]
    group_order = {
        "High Epistemic": 0, "High Aleatoric": 1,
        "Low Uncertainty": 2, "Highlighted": 3,
    }
    linked.sort(key=lambda i: (group_order[group_label(i)], i))
    has_tm = any("tm_mean" in rec for rec in records)
    highlight_rows: List[List[str]] = []
    for idx in linked:
        rec = records[idx]
        row = [
            group_label(idx),
            _protein_cell(rec.get("id", ""), idx, link_by_idx),
            _fmt(rec.get("length"), 0),
            _fmt(_metric_value(rec, "aleatoric_global_unbiased"), 4),
            _fmt(_metric_value(rec, "epistemic_global_unbiased"), 4),
            _fmt(_metric_value(
                rec, "epistemic_fraction_global_unbiased_pct"), 2),
        ]
        if has_tm:
            row.append(_fmt(_metric_value(rec, "tm_mean"), 3))
        else:
            row.append(_fmt(_metric_value(
                rec, "epistemic_local_unbiased"), 4))
        highlight_rows.append(row)
    hl_headers = [
        "Group", "Protein", "L",
        "Global Epistemic — Unbiased (Å²)",
        "Global Aleatoric — Unbiased (Å²)",
        "Global Epistemic Share — Unbiased (%)",
        "TM Mean (SO(3))" if has_tm
        else "Local Epistemic — Unbiased (Å²)",
    ]
    highlight_table = render_summary_table(
        "Curated Highlight Proteins (linked pages)", hl_headers,
        highlight_rows, raw_html=True,
        note=("Balanced selection: top epistemic, top aleatoric, and low "
              "uncertainty proteins; links open the per-protein pages."))
    highlights_section = render_section(
        "highlights", "Highlight Proteins", highlight_table)

    member_headers = [
        "Member", "Seed", "Best Step", "TM Mean (SO(3))",
        "TM Medoid (SO(3))", "Hard lDDT-Cα (mean over K draws)",
        "Bond Err (Å)", "Clash (Å/res)", "Mirror Flip %",
    ]
    member_rows = []
    for member in members:
        member_rows.append([
            html.escape(str(
                member.get("member_dir", member.get("name", "")))),
            str(member.get("seed", "—")),
            str(member.get("step", "—")),
            _fmt(member.get("tm_mean"), 4),
            _fmt(member.get("tm_medoid"), 4),
            _fmt(member.get("lddt_ca_hard_mean"), 4),
            _fmt(member.get("bond_len_err_angstrom"), 4),
            _fmt(member.get("clash_excess_per_res_angstrom"), 4),
            _fmt(member.get("mirror_flip_pct"), 2),
        ])
    member_table = render_summary_table(
        f"Member-by-Member Summary (M={M})", member_headers, member_rows,
        raw_html=True,
        note="Per-member metrics read from each member's summary.json.")
    fig_local = _scatter_figure(
        ale_loc, epi_loc,
        xaxis_title="Local 15 Å Aleatoric — Unbiased (Å²)",
        yaxis_title="Local 15 Å Epistemic — Unbiased (Å²)",
        log_x=True, log_y=True, diagonal=True, marker_label="proteins",
        height=340)
    local_card = render_figure_card(
        fig_local, title="Local (15 Å) Aleatoric vs. Epistemic — Unbiased",
        note=("Per-protein local (15 Å cutoff) aleatoric vs epistemic "
              "variance (Unbiased, Å²), log–log; dashed y=x line marks "
              "equal contributions."))
    uq_headers = [
        "#", "Protein", "Chain", "L",
        "Global Aleatoric — Unbiased (Å²)",
        "Global Epistemic — Unbiased (Å²)",
        "Global Total — Unbiased (Å²)",
        "Global Epistemic Share — Unbiased (%)",
        "Local Aleatoric — Unbiased (Å²)",
        "Local Epistemic — Unbiased (Å²)",
    ]
    uq_rows: List[List[str]] = []
    for i, rec in enumerate(records):
        uq_rows.append([
            str(i),
            _protein_cell(rec.get("id", ""), i, link_by_idx),
            html.escape(str(rec.get("chain", ""))),
            _fmt(rec.get("length"), 0),
            _fmt(_metric_value(rec, "aleatoric_global_unbiased"), 4),
            _fmt(_metric_value(rec, "epistemic_global_unbiased"), 4),
            _fmt(_metric_value(rec, "total_global_unbiased"), 4),
            _fmt(_metric_value(
                rec, "epistemic_fraction_global_unbiased_pct"), 2),
            _fmt(_metric_value(rec, "aleatoric_local_unbiased"), 4),
            _fmt(_metric_value(rec, "epistemic_local_unbiased"), 4),
        ])
    full_block = ""
    if include_full_tables:
        uq_table = render_summary_table(
            f"Full Per-Protein UQ Table ({n_rec} proteins)", uq_headers,
            uq_rows, raw_html=True,
            note=("Global variances are strict-upper-triangle means "
                  "(self-pairs excluded) in Å²; local variances are "
                  "per-residue neighbourhood means in Å²."))
        full_block = (
            '<h3 style="margin-top:18px">Full Per-Protein UQ Table</h3>'
            + uq_table
        )
    raw_card = render_raw_data_card(raw_entries)
    aux_body = member_table + local_card + full_block + raw_card
    label = (
        f"Auxiliary Diagnostics — Member Summary (M={M}), Local "
        f"Uncertainty, Full UQ Table ({n_rec} proteins) & Raw Data Files"
        if include_full_tables else
        f"Auxiliary Diagnostics — Member Summary (M={M}), Local "
        "Uncertainty & Raw Data Files"
    )
    details = render_details(label, aux_body, details_id="auxiliary")

    subtitle = (
        f"M={M} · K={K} · N={N} · sampler={summary.get('sampler', '—')} · "
        f"tau={summary.get('tau', '—')} · eta={summary.get('eta', '—')} · "
        f"steps={summary.get('steps', '—')} · cutoff={cutoff} Å · "
        "active estimator default = Unbiased"
    )
    nav = [
        ("overview", "Overview Tables"),
        ("charts", "Uncertainty Charts"),
        ("highlights", "Highlight Proteins"),
        ("auxiliary", "Auxiliary Diagnostics"),
        ("glossary", "Glossary"),
    ]
    overview_section = render_section(
        "overview", "Overview Tables", overview)
    body_sections = [
        overview_section, charts_section, highlights_section, details,
    ]
    glossary = render_glossary(
        reference_html="\n".join(body_sections)
    )
    sections = [*body_sections, glossary] if glossary else body_sections
    page = render_html_page(
        title, subtitle, kpi_rows, sections,
        plotly_js_src=js_src, nav=nav)
    path = out_dir / "ensemble_report.html"
    path.write_text(page, encoding="utf-8")
    return path


_PREDICTOR_LABELS = {
    "local_epistemic": "Local Epistemic",
    "local_aleatoric": "Local Aleatoric",
    "local_total": "Local Total",
    "ens_rmsf_angstrom": "Ens RMSF",
    "global_epistemic": "Global Epistemic",
    "global_aleatoric": "Global Aleatoric",
    "global_total": "Global Total",
    "local_epistemic_mean": "Local Epistemic Mean",
    "local_aleatoric_mean": "Local Aleatoric Mean",
    "local_total_mean": "Local Total Mean",
}

_ERROR_LABELS = {
    "res_err_lddt_hard": "1 − Hard lDDT-Cα",
    "res_err_ca_angstrom": "Ground-truth Cα error (Å)",
    "prot_err_tm_mean": "1 − TM Mean",
    "prot_err_tm_ens_medoid": "1 − Ens-Medoid TM",
    "prot_err_tm_mirror_inv": "1 − TM Mirror-Inv",
    "prot_err_lddt_hard_mean": "1 − Hard lDDT-Cα",
    "prot_err_rmsd_angstrom": "RMSD (Å)",
}

_RISK_LABELS = {
    "1 - tm_mean": "1 − TM Mean",
    "1 - tm_mirror_inv_mean": "1 − TM Mirror-Inv",
    "1 - lddt_ca_hard_mean": "1 − Hard lDDT-Cα",
    "1 - lddt_ca_hard": "1 − Hard lDDT-Cα",
}

_FLAG_LABELS = {
    "tm_mean < 0.50": "TM Mean < 0.50",
    "tm_mean < 0.70": "TM Mean < 0.70",
    "tm_mirror_inv_mean < 0.50": "TM Mirror-Inv < 0.50",
    "lddt_ca_hard_mean < 0.60": "Hard lDDT-Cα < 0.60",
    "lddt_ca_hard < 0.60": "Hard lDDT-Cα < 0.60",
    "ca_err_angstrom > 4.0": "Cα Error > 4.0 Å",
}

_PAIR_LABELS = {
    "global_epistemic vs 1 - tm_mean":
        "Global Epistemic → 1 − TM Mean",
    "global_epistemic vs 1 - tm_mirror_inv_mean":
        "Global Epistemic → 1 − TM Mirror-Inv",
    "local_epistemic vs 1 - lddt_ca_hard":
        "Local Epistemic → 1 − Hard lDDT-Cα",
}

_NLL_MODEL_LABELS = {
    "single_model_aleatoric":
        "Single-Model Aleatoric (mean over M models)",
    "single_model_aleatoric_model_00":
        "Single-Model Aleatoric (model_00 alone)",
    "ensemble_aleatoric_only":
        "Ensemble Aleatoric Only (μ_ens + V_within, unbiased)",
    "ensemble_total_unbiased":
        "Ensemble Total Unbiased (μ_ens + V_total, unbiased)",
    "ensemble_total_plugin":
        "Ensemble Total Plug-in (μ_ens + V_total, plug-in)",
    "homoscedastic_baseline":
        "Homoscedastic Baseline (5-fold CV train MSE)",
}

_BASELINE_PRED_LABELS = {
    "model_global_within_unbiased":
        "Model Global Within-Unbiased",
    "model_local_within_unbiased_mean":
        "Model Local Within-Unbiased",
    "model_rmsf_mean": "Model RMSF",
    "model_local_within_unbiased":
        "Model Local Within-Unbiased",
    "model_rmsf": "Model RMSF",
}

_ARCHETYPE_DISPLAY = {
    "well_calibrated_confident": "Well-Calibrated Confident",
    "well_calibrated_uncertain": "Well-Calibrated Uncertain",
    "overconfident_failure": "Overconfident Failure",
    "underconfident_conservative": "Underconfident Conservative",
    "high_aleatoric_flexible": "High-Aleatoric Flexible",
    "mirror_flip_case": "Mirror-Flip Case",
    "evenly_spaced": "Evenly Spaced",
}


def archetype_label(archetype: Any) -> str:
    """Return a human-readable label for a diagnostic archetype."""
    key = str(archetype)
    return _ARCHETYPE_DISPLAY.get(key, key.replace("_", " ").title())

_ARCHETYPE_NOTES = {
    "well_calibrated_confident":
        "Low error and low uncertainty; calibration is well-behaved.",
    "well_calibrated_uncertain":
        "High error is correctly signalled by high uncertainty.",
    "overconfident_failure":
        "Low global uncertainty despite large global fold error (low TM "
        "Mean) — inspect closely; local lDDT may still be high.",
    "underconfident_conservative":
        "Low error despite high uncertainty; uncertainty is conservative.",
    "high_aleatoric_flexible":
        "Error is dominated by aleatoric spread across draws.",
    "mirror_flip_case":
        "Mirror-inverted draws dominate; chirality / fold sign issue.",
}

_RANKER_SHORT = {
    "global_epistemic": "Global Epistemic",
    "global_aleatoric": "Global Aleatoric",
    "global_total": "Global Total",
    "local_epistemic": "Local Epistemic",
    "local_aleatoric": "Local Aleatoric",
    "local_total": "Local Total",
    "local_epistemic_mean": "Local Epistemic Mean",
    "ens_rmsf_angstrom": "Ens RMSF",
    "random": "Random",
    "oracle": "Oracle",
}


def _get(mapping: Any, *keys: str, default: Any = None) -> Any:
    cur = mapping
    for key in keys:
        try:
            cur = cur[key]
        except (KeyError, TypeError, IndexError):
            return default
        if cur is None:
            return default
    return cur


def _label(mapping: Mapping[str, str], key: str) -> str:
    return mapping.get(key, key.replace("_", " "))


def _signed(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    return f"{number:+.{digits}f}"


def _ci_text(ci: Any, digits: int = 2) -> str:
    if not isinstance(ci, (list, tuple)) or len(ci) < 2:
        return "—"
    return f"[{_fmt(ci[0], digits)}, {_fmt(ci[1], digits)}]"


def _corr_ci_text(item: Mapping[str, Any] | None, field: str,
                  digits: int = 4) -> str:
    if not item:
        return "—"
    return (
        f"{_fmt(item.get(field), digits)} "
        f"{_ci_text(item.get(f'{field}_ci'), digits)}"
    )


def selective_curve_figure(
    block: Mapping[str, Any],
    series: Sequence[tuple[str, str]],
    *,
    title: str = "",
    yaxis_title: str = "Selective risk",
    height: int = 370,
):
    """Build a risk-coverage figure from stored selective curves."""
    import plotly.graph_objects as go

    fig = go.Figure()
    palette = [
        "#2b6cb0", "#e67e22", "#27ae60", "#8e44ad", "#8b95a3", "#1c2430",
    ]
    for idx, (ranker, label) in enumerate(series):
        item = block.get(ranker)
        if not item:
            continue
        curve = item.get("curve") or {}
        coverage = np.asarray(curve.get("coverage", []), dtype=np.float64)
        risk = np.asarray(curve.get("risk", []), dtype=np.float64)
        keep = np.isfinite(coverage) & np.isfinite(risk)
        coverage, risk = coverage[keep] * 100.0, risk[keep]
        if coverage.size == 0:
            continue
        color = palette[idx % len(palette)]
        dash = "solid"
        width = 2.5
        if ranker == "random":
            color, dash, width = "#8b95a3", "dot", 1.8
        elif ranker == "oracle":
            color, dash, width = "#1c2430", "dash", 1.8
        name = f"{label} (AURC {_fmt(item.get('aurc'), 3)})"
        fig.add_trace(go.Scatter(
            x=coverage, y=risk, mode="lines", name=name,
            line=dict(color=color, width=width, dash=dash),
            hovertemplate=(
                f"{label}<br>Coverage %{{x:.1f}}%"
                "<br>Risk %{y:.4f}<extra></extra>"
            ),
        ))
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        height=height, margin=dict(l=58, r=18, t=65, b=48),
        paper_bgcolor="white",
        xaxis_title="Coverage (%)", yaxis_title=yaxis_title,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def reliability_figure(
    reliability: Mapping[str, Any], *, title: str = "", height: int = 370,
):
    """Build the two-series decile reliability plot with ± SE bars."""
    import plotly.graph_objects as go

    fig = go.Figure()
    series = (
        ("global_epistemic vs 1 - tm_mean",
         "Global Epistemic → 1 − TM Mean", "#2b6cb0"),
        ("local_epistemic vs 1 - lddt_ca_hard",
         "Local Epistemic → 1 − Hard lDDT-Cα", "#c0392b"),
    )
    for key, label, color in series:
        bins = list(reliability.get(key) or [])
        if not bins:
            continue
        x = np.array([item.get("bin", i + 1)
                      for i, item in enumerate(bins)], dtype=np.float64)
        y = np.array([item.get("mean_error", np.nan)
                      for item in bins], dtype=np.float64)
        counts = np.array([item.get("count", 0) for item in bins],
                          dtype=np.float64)
        std = np.array([item.get("std_error", np.nan)
                        for item in bins], dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            se = np.where(counts > 0, std / np.sqrt(counts), np.nan)
        unc = np.array([item.get("mean_uncertainty", np.nan)
                        for item in bins], dtype=np.float64)
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines+markers", name=label,
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
            error_y=dict(
                type="data", array=se, visible=True, color=color,
                thickness=1.2, width=3),
            customdata=unc,
            hovertemplate=(
                f"{label}<br>Bin %{{x}}"
                "<br>Mean uncertainty=%{customdata:.4f}"
                "<br>Mean error=%{y:.4f}<extra></extra>"
            ),
        ))
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        height=height, margin=dict(l=58, r=18, t=65, b=48),
        paper_bgcolor="white",
        xaxis_title="Uncertainty Decile (Bin 1 = lowest uncertainty)",
        yaxis_title="Mean error",
        xaxis=dict(tickmode="linear", dtick=1),
        yaxis=dict(range=[0.0, 1.0]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def protein_error_uncertainty_figure(
    per_protein: Sequence[Mapping[str, Any]],
    examples: Sequence[Mapping[str, Any]],
    *,
    title: str = "",
    height: int = 370,
):
    """Build the protein error-vs-uncertainty scatter with archetype stars."""
    import plotly.graph_objects as go

    x = _value_array(per_protein, "global_epistemic_unbiased")
    tm = _value_array(per_protein, "tm_mean")
    lddt = _value_array(per_protein, "lddt_ca_hard_mean")
    y = 1.0 - tm
    keep = _log_positive_mask(x) & np.isfinite(y) & np.isfinite(lddt)
    ids = [
        str(rec.get("id", "")) for rec in per_protein
    ]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x[keep], y=y[keep], mode="markers", name="proteins",
        text=[ids[i] for i in np.flatnonzero(keep)],
        marker=dict(
            size=7, color=lddt[keep], colorscale="RdYlBu",
            cmin=0.0, cmax=1.0, opacity=0.85, showscale=True,
            colorbar=dict(
                title=dict(text="Hard lDDT-Cα", side="top"),
                thickness=12, len=0.75)),
        hovertemplate=(
            "%{text}<br>Global Epistemic — Unbiased = %{x:.4f} Å²"
            "<br>1 − TM Mean = %{y:.4f}"
            "<br>Hard lDDT-Cα = %{marker.color:.4f}<extra></extra>"
        ),
    ))
    by_index: dict[int, Mapping[str, Any]] = {}
    for rec in per_protein:
        raw = rec.get("index")
        if raw is not None:
            try:
                by_index[int(raw)] = rec
            except (TypeError, ValueError):
                continue
    star_x, star_y, star_text, star_hover = [], [], [], []
    for example in examples:
        raw = example.get("index")
        if raw is None:
            continue
        try:
            rec = by_index.get(int(raw))
        except (TypeError, ValueError):
            rec = None
        if rec is None:
            continue
        gx = _metric_value(rec, "global_epistemic_unbiased")
        gy = 1.0 - _metric_value(rec, "tm_mean")
        if not (np.isfinite(gx) and gx > 0 and np.isfinite(gy)):
            continue
        short_id = Path(str(example.get("id", ""))).stem
        archetype = str(example.get("archetype", ""))
        star_x.append(gx)
        star_y.append(gy)
        star_text.append(short_id)
        star_hover.append(
            f"{short_id} · {archetype_label(archetype)}<br>TM Mean = "
            f"{_fmt(_metric_value(rec, 'tm_mean'), 3)}"
            f"<br>Global Epistemic = {_fmt(gx, 4)} Å²"
        )
    if star_x:
        fig.add_trace(go.Scatter(
            x=star_x, y=star_y, mode="markers+text", name="archetypes",
            text=star_text, textposition="top center",
            textfont=dict(size=9, color="#c0392b"),
            marker=dict(
                size=13, color="#c0392b", symbol="star",
                line=dict(color="white", width=1)),
            hovertext=star_hover, hoverinfo="text",
        ))
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        height=height, margin=dict(l=62, r=70, t=55, b=50),
        paper_bgcolor="white",
        xaxis_title="Global Epistemic — Unbiased (Å², log scale)",
        yaxis_title="1 − TM Mean",
        xaxis=dict(type="log", dtick=1),
        yaxis=dict(range=[0.0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def _ablation_xy(
    ablation: Sequence[Mapping[str, Any]], key: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.array([row.get("M_s", np.nan) for row in ablation],
                 dtype=np.float64)
    mean = np.array([row.get(f"{key}_mean", np.nan)
                     for row in ablation], dtype=np.float64)
    std = np.array([row.get(f"{key}_std", np.nan)
                    for row in ablation], dtype=np.float64)
    return x, mean, std


def corr_vs_m_figure(
    ablation: Sequence[Mapping[str, Any]], *, title: str = "",
    height: int = 350,
):
    """Build Spearman correlation vs ensemble size M with std bars."""
    import plotly.graph_objects as go

    fig = go.Figure()
    series = (
        ("prot_spearman_epistemic_tm_err",
         "Across-protein ρ (global epistemic vs 1 − Ens-Medoid TM)",
         "#2b6cb0"),
        ("prot_spearman_epistemic_lddt_err",
         "Across-protein ρ (global epistemic vs 1 − Hard lDDT-Cα)",
         "#e67e22"),
        ("res_spearman_local_epistemic_vs_lddt_err",
         "Pooled residue ρ (local epistemic vs 1 − Hard lDDT-Cα)",
         "#27ae60"),
    )
    for key, label, color in series:
        x, mean, std = _ablation_xy(ablation, key)
        keep = np.isfinite(x) & np.isfinite(mean)
        if not keep.any():
            continue
        fig.add_trace(go.Scatter(
            x=x[keep], y=mean[keep], mode="lines+markers", name=label,
            line=dict(color=color, width=2),
            marker=dict(size=7, color=color),
            error_y=dict(
                type="data", array=std[keep], visible=True,
                color=color, thickness=1.2, width=3),
            hovertemplate=(
                f"{label}<br>M=%{{x}}<br>ρ=%{{y:.4f}}"
                "<br>std=%{error_y.array:.4f}<extra></extra>"
            ),
        ))
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        height=height, margin=dict(l=55, r=18, t=65, b=48),
        paper_bgcolor="white",
        xaxis_title="Ensemble size M", yaxis_title="Spearman ρ",
        xaxis=dict(dtick=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def accuracy_stability_vs_m_figure(
    ablation: Sequence[Mapping[str, Any]], *, title: str = "",
    height: int = 350,
):
    """Build ensemble-medoid TM and cross-subset CV vs M on twin axes."""
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    x, tm, tm_std = _ablation_xy(ablation, "tm_ens_medoid")
    keep = np.isfinite(x) & np.isfinite(tm)
    if keep.any():
        fig.add_trace(go.Scatter(
            x=x[keep], y=tm[keep], mode="lines+markers",
            name="Ensemble-Medoid TM (SO(3))",
            line=dict(color="#2b6cb0", width=2),
            marker=dict(size=7, color="#2b6cb0"),
            error_y=dict(
                type="data", array=tm_std[keep], visible=True,
                color="#2b6cb0", thickness=1.2, width=3),
            hovertemplate=(
                "Ensemble-Medoid TM<br>M=%{x}<br>TM=%{y:.4f}"
                "<br>std=%{error_y.array:.4f}<extra></extra>"
            ),
        ), secondary_y=False)
    cv = np.array([row.get("epistemic_cross_subset_cv", np.nan)
                   for row in ablation], dtype=np.float64)
    keep_cv = np.isfinite(x) & np.isfinite(cv)
    if keep_cv.any():
        fig.add_trace(go.Scatter(
            x=x[keep_cv], y=cv[keep_cv], mode="lines+markers",
            name="Epistemic Cross-Subset CV",
            line=dict(color="#c0392b", width=2, dash="dot"),
            marker=dict(size=7, color="#c0392b"),
            hovertemplate=(
                "Cross-Subset CV<br>M=%{x}<br>CV=%{y:.4f}"
                "<extra></extra>"
            ),
        ), secondary_y=True)
    fig.update_xaxes(title_text="Ensemble size M", dtick=1)
    fig.update_yaxes(
        title_text="Ensemble-Medoid TM (SO(3))", secondary_y=False)
    fig.update_yaxes(
        title_text="Epistemic Cross-Subset CV", secondary_y=True)
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        height=height, margin=dict(l=58, r=58, t=65, b=48),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def _corr_rows_full(
    pairs: Mapping[str, Any], predictors: Sequence[str],
    errors: Sequence[str], *, n_key: str,
) -> List[List[str]]:
    rows: List[List[str]] = []
    for predictor in predictors:
        for error in errors:
            item = _get(pairs, predictor, error)
            if not item:
                continue
            rows.append([
                _label(_PREDICTOR_LABELS, predictor),
                _label(_ERROR_LABELS, error),
                _corr_ci_text(item, "spearman"),
                _corr_ci_text(item, "pearson"),
                str(item.get(n_key, "—")),
            ])
    return rows


def _within_rows_full(
    within: Mapping[str, Any], predictors: Sequence[str],
    errors: Sequence[str],
) -> List[List[str]]:
    rows: List[List[str]] = []
    for predictor in predictors:
        for error in errors:
            item = _get(within, predictor, error)
            if not item:
                continue
            iqr = item.get("iqr") or [float("nan")] * 2
            rows.append([
                _label(_PREDICTOR_LABELS, predictor),
                _label(_ERROR_LABELS, error),
                _fmt(item.get("median"), 4),
                _fmt(item.get("mean"), 4),
                f"[{_fmt(iqr[0], 4)}, {_fmt(iqr[1], 4)}]",
                _fmt(item.get("fraction_positive"), 3),
                str(item.get("n_proteins", "—")),
            ])
    return rows


def _selective_rows_full(
    block: Mapping[str, Any],
) -> List[List[str]]:
    rows: List[List[str]] = []
    for risk_name, per_ranker in block.items():
        for ranker, item in (per_ranker or {}).items():
            at = item.get("value_at_coverage") or {}
            rows.append([
                _label(_RISK_LABELS, risk_name),
                _label(_RANKER_SHORT, ranker),
                _corr_ci_text(item, "aurc", 4),
                _fmt(item.get("oracle_aurc"), 4),
                _corr_ci_text(item, "e_aurc", 4),
                _fmt(at.get("50%"), 4),
                _fmt(at.get("70%"), 4),
                _fmt(at.get("80%"), 4),
                _fmt(at.get("90%"), 4),
                _fmt(at.get("100%"), 4),
            ])
    return rows


def _auroc_rows_full(block: Mapping[str, Any]) -> List[List[str]]:
    rows: List[List[str]] = []
    for predictor, tasks in block.items():
        for task, item in (tasks or {}).items():
            rows.append([
                _label(_PREDICTOR_LABELS, predictor),
                _label(_FLAG_LABELS, task),
                _fmt(item.get("auroc"), 4),
                _ci_text(item.get("ci"), 4),
                str(item.get("n_pos", "—")),
                str(item.get("n_neg", "—")),
            ])
    return rows


def _auroc_counts(
    block: Mapping[str, Any] | None, flag: str
) -> tuple[str, str]:
    for tasks in (block or {}).values():
        item = _get(tasks, flag)
        if item:
            return (
                str(item.get("n_pos", "—")),
                str(item.get("n_neg", "—")),
            )
    return "—", "—"


def _auroc_ci_text(
    item: Mapping[str, Any] | None, digits: int = 4
) -> str:
    if not item:
        return "—"
    return (
        f"{_fmt(item.get('auroc'), digits)} "
        f"{_ci_text(item.get('ci'), digits)}"
    )


def _within_median_iqr_text(item: Mapping[str, Any] | None) -> str:
    if not item:
        return "—"
    median = _signed(item.get("median"), 3)
    if median == "—":
        return median
    iqr = item.get("iqr")
    if isinstance(iqr, (list, tuple)) and len(iqr) >= 2:
        return f"{median} [{_fmt(iqr[0], 2)}, {_fmt(iqr[1], 2)}]"
    return median


def write_calibration_report(
    out_dir: Path | str,
    *,
    summary: Mapping[str, Any],
    per_protein: Sequence[Mapping[str, Any]],
    links: Mapping[int, str] | None = None,
    title: str = "Calibration Report",
    plotly_js: str = "directory",
    include_full_tables: bool = False,
) -> Path:
    """Write the visual calibration report with headline + auxiliary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    js_src = resolve_plotlyjs(out_dir, plotly_js, depth=0)
    link_by_idx = _link_map(links)
    pooled = summary.get("pooled_residue", {}) or {}
    within = summary.get("within_protein", {}) or {}
    prot_corr = summary.get("protein_corr", {}) or {}
    sel_prot = summary.get("selective_protein", {}) or {}
    sel_res = summary.get("selective_residue", {}) or {}
    auroc_prot = summary.get("auroc_protein", {}) or {}
    auroc_res = summary.get("auroc_residue", {}) or {}
    reliability = summary.get("reliability", {}) or {}
    ablation = list(summary.get("ablation") or [])
    predictors = list(summary.get("predictors") or [])
    res_predictors = list(
        summary.get("residue_predictors") or predictors)
    res_errors = list(summary.get("residue_errors") or [])
    prot_errors = list(summary.get("protein_errors") or [])

    res_lddt = _get(pooled, "local_epistemic", "res_err_lddt_hard") or {}
    res_ca = _get(pooled, "local_epistemic", "res_err_ca_angstrom") or {}
    res_lddt_within = _get(
        within, "local_epistemic", "res_err_lddt_hard") or {}
    prot_tm = _get(prot_corr, "global_epistemic", "prot_err_tm_mean") or {}
    prot_lddt_hint = _get(
        prot_corr, "local_epistemic_mean", "prot_err_lddt_hard_mean") or {}
    tm_sel = _get(sel_prot, "1 - tm_mean") or {}
    tm_core = _get(tm_sel, "global_epistemic") or {}
    tm_80 = _get(tm_core, "value_at_coverage", "80%")
    tm_100 = _get(tm_core, "value_at_coverage", "100%")
    tm_e_aurc = tm_core.get("e_aurc")
    lddt_prot_e = _get(
        sel_prot, "1 - lddt_ca_hard_mean", "global_epistemic", "e_aurc")
    auroc_prot_tm = _get(
        auroc_prot, "global_epistemic", "tm_mean < 0.50", "auroc")
    auroc_prot_lddt = _get(
        auroc_prot, "local_epistemic_mean",
        "lddt_ca_hard_mean < 0.60", "auroc")
    auroc_res_lddt = _get(
        auroc_res, "local_epistemic", "lddt_ca_hard < 0.60", "auroc")
    auroc_res_ca = _get(
        auroc_res, "local_epistemic", "ca_err_angstrom > 4.0", "auroc")
    auroc_res_rmsf = _get(
        auroc_res, "ens_rmsf_angstrom",
        "ca_err_angstrom > 4.0", "auroc")

    kpi_rows = [
        ("Pooled residue ρ (local epistemic vs 1 − Hard lDDT-Cα)",
         _signed(res_lddt.get("spearman"), 3),
         f"95% CI {_ci_text(res_lddt.get('spearman_ci'))} · "
         f"within-chain median {_fmt(res_lddt_within.get('median'), 3)} · "
         f"vs Cα error {_signed(res_ca.get('spearman'), 3)}"),
        ("Across-protein ρ (global epistemic vs 1 − TM Mean)",
         _signed(prot_tm.get("spearman"), 3),
         f"95% CI {_ci_text(prot_tm.get('spearman_ci'))} · "
         f"vs 1 − Hard lDDT-Cα "
         f"{_signed(prot_lddt_hint.get('spearman'), 3)} "
         "(local epistemic mean)"),
        ("Retained TM @ 80% Coverage", _fmt(tm_80, 3),
         f"vs {_fmt(tm_100, 3)} @ 100% · TM E-AURC "
         f"{_fmt(tm_e_aurc, 3)} · 1 − Hard lDDT-Cα E-AURC "
         f"{_fmt(lddt_prot_e, 3)}"),
        ("High-Error AUROC (protein level)", _fmt(auroc_prot_tm, 3),
         f"TM Mean < 0.50 · {_fmt(auroc_prot_lddt, 3)} "
         "Hard lDDT-Cα < 0.60 (local epistemic mean)"),
        ("High-Error AUROC (residue level)", _fmt(auroc_res_lddt, 3),
         f"Hard lDDT-Cα < 0.60 · {_fmt(auroc_res_ca, 3)} "
         f"Cα error > 4 Å (RMSF {_fmt(auroc_res_rmsf, 3)})"),
    ]

    prot_block = tm_sel
    res_block = _get(sel_res, "1 - lddt_ca_hard") or {}
    fig_prot_sel = selective_curve_figure(
        prot_block,
        [("global_epistemic", "Global Epistemic"),
         ("global_aleatoric", "Global Aleatoric"),
         ("global_total", "Global Total"),
         ("random", "Random"), ("oracle", "Oracle")],
        yaxis_title="Selective risk (1 − TM Mean)", height=370)
    fig_res_sel = selective_curve_figure(
        res_block,
        [("local_epistemic", "Local Epistemic"),
         ("local_aleatoric", "Local Aleatoric"),
         ("local_total", "Local Total"),
         ("ens_rmsf_angstrom", "Ens RMSF"),
         ("random", "Random"), ("oracle", "Oracle")],
        yaxis_title="Selective risk (1 − Hard lDDT-Cα)", height=370)
    fig_rel = reliability_figure(reliability, height=370)
    examples = list(summary.get("examples") or [])
    fig_unc = protein_error_uncertainty_figure(
        per_protein, examples, height=370)
    section1 = render_section(
        "calibration", "Calibration & Selective Prediction",
        _fig_grid([
            (fig_prot_sel, "Protein Selective Prediction (Risk–Coverage)",
             "Risk–coverage curves for 1 − TM Mean (lower is better). "
             "Proteins are ranked by global epistemic/aleatoric/total "
             "uncertainty; random and oracle curves are shown; legend "
             "reports AURC, the mean selective risk."),
            (fig_res_sel, "Residue Selective Prediction (Risk–Coverage)",
             "Risk–coverage curves for 1 − Hard lDDT-Cα (lower is better). "
             "Residues are ranked by local epistemic/aleatoric/total "
             "uncertainty or Ens RMSF; random and oracle curves are shown."),
            (fig_rel, "Binned Error vs. Uncertainty (Deciles) — "
             "Mean Error ± SE",
             "Equal-count uncertainty deciles: mean error ± standard "
             "error for global epistemic → 1 − TM Mean and local "
             "epistemic → 1 − Hard lDDT-Cα. Error bars are SE = SD/√n. "
             "This evaluates error–uncertainty stratification/ranking, not "
             "scale-matched probabilistic calibration against y = x."),
            (fig_unc, "Protein Error vs. Uncertainty — Diagnostic "
             "Archetypes",
             "Per-protein 1 − TM Mean vs global epistemic variance "
             "(Unbiased, Å², log x); marker color is mean Hard lDDT-Cα "
             "over M×K draws; stars/labels mark the six diagnostic "
             "archetypes."),
        ]))

    residue_corr_rows = []
    for predictor in ("local_epistemic", "local_aleatoric",
                      "local_total", "ens_rmsf_angstrom"):
        for error in ("res_err_lddt_hard", "res_err_ca_angstrom"):
            p_item = _get(pooled, predictor, error) or {}
            w_item = _get(within, predictor, error) or {}
            residue_corr_rows.append([
                _label(_PREDICTOR_LABELS, predictor),
                _label(_ERROR_LABELS, error),
                _corr_ci_text(p_item, "spearman"),
                _corr_ci_text(p_item, "pearson"),
                _within_median_iqr_text(w_item),
                _fmt(w_item.get("fraction_positive"), 3),
            ])
    residue_corr_table = render_summary_table(
        "Residue Correlation Summary (Pooled vs. Within-Chain)",
        ["Predictor", "Target Error", "Pooled residue ρ [95% CI]",
         "Pooled Pearson r [95% CI]", "Within-chain median ρ [IQR]",
         "Fraction of chains with ρ > 0"],
        residue_corr_rows, raw_html=True,
        note=("Pooled correlations concatenate all residues across "
              "chains; protein-clustered percentile bootstrap 95% CIs "
              "resample whole chains. Within-chain ρ is computed across "
              "the residues of each chain, then summarised by median "
              "with IQR and fraction > 0. All targets are error "
              "variables: 1 − Hard lDDT-Cα or Cα error."))

    protein_corr_rows = []
    for predictor in ("global_epistemic", "global_aleatoric",
                      "global_total", "local_epistemic_mean"):
        tm_item = _get(prot_corr, predictor, "prot_err_tm_mean") or {}
        lddt_item = _get(
            prot_corr, predictor, "prot_err_lddt_hard_mean") or {}
        protein_corr_rows.append([
            _label(_PREDICTOR_LABELS, predictor),
            _corr_ci_text(tm_item, "spearman"),
            _fmt(tm_item.get("pearson"), 4),
            _corr_ci_text(lddt_item, "spearman"),
            _fmt(lddt_item.get("pearson"), 4),
        ])
    protein_corr_table = render_summary_table(
        "Across-Protein Correlation Summary (Balanced Targets)",
        ["Predictor", "1 − TM Mean: ρ [95% CI]",
         "1 − TM Mean: Pearson r",
         "1 − Hard lDDT-Cα: ρ [95% CI]",
         "1 − Hard lDDT-Cα: Pearson r"],
        protein_corr_rows, raw_html=True,
        note=("One scalar per chain; correlations are across chains "
              "(between-protein), not within a chain."))

    tm_sel_rows = []
    for ranker, label in (
        ("global_epistemic", "Global Epistemic"),
        ("global_aleatoric", "Global Aleatoric"),
        ("global_total", "Global Total"),
        ("random", "Random"), ("oracle", "Oracle"),
    ):
        item = tm_sel.get(ranker) or {}
        at = item.get("value_at_coverage") or {}
        auroc_value = _get(
            auroc_prot, ranker, "tm_mean < 0.50", "auroc")
        tm_sel_rows.append([
            label,
            _fmt(item.get("aurc"), 4),
            _fmt(item.get("e_aurc"), 4),
            _fmt(at.get("50%"), 4),
            _fmt(at.get("80%"), 4),
            _fmt(at.get("100%"), 4),
            _fmt(auroc_value, 4),
        ])
    tm_auroc_pos, tm_auroc_neg = _auroc_counts(
        auroc_prot, "tm_mean < 0.50")
    tm_sel_table = render_summary_table(
        "Selective Prediction & AUROC — TM (protein level)",
        ["Ranked by", "AURC (mean selective risk)",
         "E-AURC (AURC − oracle)", "Retained TM @ 50%",
         "Retained TM @ 80%", "Retained TM @ 100%",
         "AUROC (TM Mean < 0.50)"],
        tm_sel_rows, raw_html=True,
        note=("Lower AURC/E-AURC is better; retained TM = 1 − selective "
              "risk at the listed coverage; AUROC >=0.5 means ranking "
              "high-error proteins above low-error ones. AUROC counts "
              f"(n pos / n neg): TM Mean < 0.50 = {tm_auroc_pos} / "
              f"{tm_auroc_neg}."))

    res_sel_rows = []
    for ranker, label in (
        ("local_epistemic", "Local Epistemic"),
        ("local_aleatoric", "Local Aleatoric"),
        ("local_total", "Local Total"),
        ("ens_rmsf_angstrom", "Ens RMSF"),
        ("random", "Random"),
        ("oracle", "Oracle"),
    ):
        item = res_block.get(ranker) or {}
        auroc_lddt = _get(
            auroc_res, ranker, "lddt_ca_hard < 0.60", "auroc")
        auroc_ca = _get(
            auroc_res, ranker, "ca_err_angstrom > 4.0", "auroc")
        res_sel_rows.append([
            label,
            _fmt(item.get("aurc"), 4),
            _fmt(item.get("e_aurc"), 4),
            _fmt(auroc_lddt, 4),
            _fmt(auroc_ca, 4),
        ])
    res_lddt_pos, res_lddt_neg = _auroc_counts(
        auroc_res, "lddt_ca_hard < 0.60")
    res_ca_pos, res_ca_neg = _auroc_counts(
        auroc_res, "ca_err_angstrom > 4.0")
    res_sel_table = render_summary_table(
        "Selective Prediction & AUROC — Residue 1 − Hard lDDT-Cα",
        ["Ranked by", "AURC (mean selective risk)",
         "E-AURC (AURC − oracle)", "AUROC (Hard lDDT-Cα < 0.60)",
         "AUROC (Cα error > 4 Å)"],
        res_sel_rows, raw_html=True,
        note=("Lower AURC/E-AURC is better; AUROC 0.5 = chance, 1.0 = "
              "perfect ranking of high-error residues; CIs use a "
              "protein-clustered bootstrap. AUROC counts (n pos / "
              f"n neg): Hard lDDT-Cα < 0.60 = {res_lddt_pos} / "
              f"{res_lddt_neg}; Cα error > 4 Å = {res_ca_pos} / "
              f"{res_ca_neg}."))

    section2 = render_section(
        "metrics", "Headline Calibration Metrics",
        residue_corr_table + protein_corr_table
        + tm_sel_table + res_sel_table)

    nll_block = summary.get("pairwise_nll") or {}
    nll_regions = nll_block.get("regions") or {}
    sm_baseline = summary.get("single_model_baseline") or {}
    bl_aggregate = sm_baseline.get("aggregate") or {}
    bl_model0 = sm_baseline.get("model_00") or {}
    nll_order = (
        "single_model_aleatoric",
        "single_model_aleatoric_model_00",
        "ensemble_aleatoric_only",
        "ensemble_total_unbiased",
        "ensemble_total_plugin",
        "homoscedastic_baseline",
    )
    nll_rows: List[List[str]] = []
    for region_name in ("global", "local"):
        block = nll_regions.get(region_name) or {}
        for model_name in nll_order:
            item = block.get(model_name)
            if not item:
                continue
            nll_rows.append([
                region_name.capitalize(),
                _NLL_MODEL_LABELS.get(model_name, model_name),
                f"{_fmt(item.get('nll'), 4)} "
                f"{_ci_text(item.get('nll_ci'), 4)}",
                _fmt(item.get("median_nll"), 4),
                _fmt(item.get("rms_z"), 3),
                _fmt(item.get("pi95_coverage"), 3),
                _fmt(item.get("cal_nll"), 4),
                _mean_std_text(
                    item.get("alpha_mean"), item.get("alpha_std"), 3),
            ])
    nll_table = render_summary_table(
        "Pairwise-Distance Gaussian NLL — Global (i < j) & Local "
        "(true d < 15 Å)",
        ["Region", "Variance model",
         "Mean NLL (nats) [95% CI]", "Median NLL", "RMS z",
         "95% PI coverage", "CV-calibrated NLL",
         "alpha (mean ± std)"],
        nll_rows, raw_html=True,
        note=("Gaussian NLL of true Cα–Cα pairwise distances under "
              "N(μ_ij, σ²_ij + ε) with ε = 0.01 Å²; lower NLL is "
              "better; RMS z ≈ 1 and 95% PI coverage ≈ 0.95 indicate a "
              "scale-calibrated predictive variance. CIs are "
              "protein-clustered bootstrap 95% intervals; CV-calibrated "
              "NLL and alpha come from 5-fold protein-level "
              "cross-validation fitting one global variance multiplier."))
    floor_keys = [
        f"{float(f):g}" for f in (nll_block.get("floors") or [])
    ]
    floor_model_order = (
        "single_model_aleatoric",
        "ensemble_aleatoric_only",
        "ensemble_total_unbiased",
        "ensemble_total_plugin",
        "homoscedastic_baseline",
    )
    floor_rows: List[List[str]] = []
    for region_name in ("global", "local"):
        block = nll_regions.get(region_name) or {}
        sensitivity = block.get("floor_sensitivity") or {}
        for model_name in floor_model_order:
            row = [
                region_name.capitalize(),
                _NLL_MODEL_LABELS.get(model_name, model_name),
            ]
            for key in floor_keys:
                row.append(_fmt(
                    (sensitivity.get(key) or {}).get(model_name), 4))
            floor_rows.append(row)
    floor_table = render_summary_table(
        "Variance-Floor Sensitivity — Mean Gaussian NLL (nats)",
        ["Region", "Variance model",
         *[f"ε = {key} Å²" for key in floor_keys]],
        floor_rows, raw_html=True,
        note=("Protein-averaged mean NLL at each variance floor ε "
              "(0.0001 / 0.01 / 0.1 Å²); the floor guards against zero "
              "predicted variance (e.g. ODE / tau = 0)."))
    baseline_metric_specs = (
        ("spearman_vs_tm_err",
         "Across-protein ρ vs 1 − TM Mean", 3),
        ("spearman_vs_lddt_err",
         "Across-protein ρ vs 1 − Hard lDDT-Cα", 3),
        ("aurc_tm", "Protein AURC (risk 1 − TM Mean)", 3),
        ("e_aurc_tm", "Protein E-AURC (risk 1 − TM Mean)", 3),
        ("retained_tm_80", "Retained TM @ 80%", 3),
        ("auroc_tm50", "AUROC (TM Mean < 0.50)", 3),
        ("auroc_lddt60", "AUROC (Hard lDDT-Cα < 0.60)", 3),
    )
    bl_protein_rows: List[List[str]] = []
    for predictor in (sm_baseline.get("predictors") or []):
        agg_item = (
            (bl_aggregate.get("proteins") or {}).get(predictor) or {})
        m0_item = (
            ((bl_model0.get("proteins") or {}).get(predictor)) or {})
        for key, label, digits in baseline_metric_specs:
            stats = agg_item.get(key) or {}
            bl_protein_rows.append([
                _BASELINE_PRED_LABELS.get(predictor, predictor),
                label,
                _mean_std_text(
                    stats.get("mean"), stats.get("std"), digits),
                _fmt(m0_item.get(key), digits),
            ])
    bl_protein_table = render_summary_table(
        "Single-Model Spread Baseline (Baseline 1) — "
        "Protein-Level Ranking",
        ["Predictor", "Metric", "Mean ± std across M models",
         "model_00 alone"],
        bl_protein_rows, raw_html=True,
        note=("Each model's own un-decomposed spread signal "
              "(within-model distance variance / local variance / RMSF) "
              "is evaluated independently on that model's own errors, "
              "then summarised as mean ± std across M plus model_00 "
              "alone. Lower AURC/E-AURC is better; higher ρ and AUROC "
              "are better."))
    bl_res_specs = (
        ("spearman_lddt",
         "Pooled residue ρ vs 1 − Hard lDDT-Cα", 3),
        ("within_chain_median_rho", "Within-chain median ρ", 3),
        ("within_chain_fraction_positive",
         "Within-chain fraction ρ > 0", 3),
        ("auroc_lddt60",
         "AUROC (residue Hard lDDT-Cα < 0.60)", 3),
    )
    bl_res_rows: List[List[str]] = []
    for predictor in (sm_baseline.get("residue_predictors") or []):
        agg_item = (
            (bl_aggregate.get("residues") or {}).get(predictor) or {})
        m0_item = (
            ((bl_model0.get("residues") or {}).get(predictor)) or {})
        for key, label, digits in bl_res_specs:
            stats = agg_item.get(key) or {}
            bl_res_rows.append([
                _BASELINE_PRED_LABELS.get(predictor, predictor),
                label,
                _mean_std_text(
                    stats.get("mean"), stats.get("std"), digits),
                _fmt(m0_item.get(key), digits),
            ])
    bl_res_table = render_summary_table(
        "Single-Model Spread Baseline (Baseline 1) — Residue-Level "
        "Ranking",
        ["Predictor", "Metric", "Mean ± std across M models",
         "model_00 alone"],
        bl_res_rows, raw_html=True,
        note=("Residue-level Baseline 1 signals are each model's own "
              "local within-model variance and RMSF, paired with that "
              "model's own per-residue hard lDDT error."))
    sm_nll_rows: List[List[str]] = []
    for region_name, agg_key in (
        ("global", "nll_global"), ("local", "nll_local")
    ):
        agg_item = bl_aggregate.get(agg_key) or {}
        m0_item = bl_model0.get(agg_key) or {}
        for key, label, digits in (
            ("nll", f"{region_name.capitalize()} NLL (nats)", 4),
            ("rms_z", f"{region_name.capitalize()} RMS z", 3),
            ("pi95_coverage",
             f"{region_name.capitalize()} 95% PI coverage", 3),
        ):
            stats = agg_item.get(key) or {}
            sm_nll_rows.append([
                label,
                _mean_std_text(
                    stats.get("mean"), stats.get("std"), digits),
                _fmt(m0_item.get(key), digits),
            ])
    sm_nll_table = render_summary_table(
        "Single-Model NLL & PI Coverage (Baseline 1)",
        ["Metric", "Mean ± std across M models", "model_00 alone"],
        sm_nll_rows, raw_html=True,
        note=("Global/Local Gaussian NLL, RMS z and 95% PI coverage of "
              "each single model's own aleatoric variance at "
              "ε = 0.01 Å²; the ensemble comparison rows appear in the "
              "NLL table above."))
    section_nll = render_section(
        "nll",
        "Probabilistic Calibration (NLL) & Single-Model Baseline",
        nll_table + floor_table
        + _grid([bl_protein_table, bl_res_table + sm_nll_table]))

    fig_m_corr = corr_vs_m_figure(ablation, height=350)
    fig_m_acc = accuracy_stability_vs_m_figure(ablation, height=350)
    m_rows = []
    for row in ablation:
        epi_mean = row.get("mean_global_epistemic_unbiased")
        cv = row.get("epistemic_cross_subset_cv")
        m_rows.append([
            str(row.get("M_s", "—")),
            str(row.get("n_subsets", "—")),
            _mean_std_text(row.get("tm_ens_medoid_mean"),
                           row.get("tm_ens_medoid_std"), 4),
            _mean_std_text(row.get("prot_spearman_epistemic_tm_err_mean"),
                           row.get("prot_spearman_epistemic_tm_err_std"), 4),
            _mean_std_text(
                row.get("res_spearman_local_epistemic_vs_lddt_err_mean"),
                row.get("res_spearman_local_epistemic_vs_lddt_err_std"), 4),
            _mean_std_text(row.get("prot_e_aurc_tm_mean"),
                           row.get("prot_e_aurc_tm_std"), 4),
            f"{_fmt(epi_mean, 4)} (CV {_fmt(cv, 3)})",
        ])
    m_table = render_summary_table(
        "Ensemble Size (M) Scaling Summary",
        ["M", "Subsets", "Ens-Medoid TM",
         "Across-protein ρ (global epistemic vs 1 − Ens-Medoid TM)",
         "Pooled residue ρ (local epistemic vs 1 − Hard lDDT-Cα)",
         "Across-protein E-AURC (global epistemic vs 1 − Ens-Medoid TM)",
         "Global Epistemic Mean (Å²) & CV"],
        m_rows, raw_html=True,
        note=("Each row averages unique random member subsets of size M; "
              "Ens-Medoid TM error is 1 − TM of the pairwise-TM "
              "consensus medoid, distinct from the single-member TM Mean "
              "above."))
    section3 = render_section(
        "m-scaling", "Ensemble Size (M) Scaling",
        _fig_grid([
            (fig_m_corr, "Correlation vs. Ensemble Size M",
             "Spearman correlations vs ensemble size M (mean ± std across "
             "random member subsets) for protein/residue epistemic "
             "uncertainty against 1 − TM and 1 − Hard lDDT-Cα errors."),
            (fig_m_acc, "Accuracy & Estimator Stability vs. M",
             "Ensemble-medoid TM (SO(3); left axis, mean ± std) and "
             "epistemic cross-subset CV (right axis) vs ensemble size M."),
        ]) + m_table)

    case_rows = []
    for example in examples:
        archetype = str(example.get("archetype", ""))
        protein_id = str(example.get("id", ""))
        href = example.get("href")
        name_html = (
            f'<a href="{html.escape(str(href))}">'
            f"{html.escape(protein_id)}</a>"
            if href else html.escape(protein_id)
        )
        case_rows.append([
            html.escape(archetype_label(archetype)),
            name_html,
            _fmt(example.get("length"), 0),
            _fmt(example.get("tm_mean"), 3),
            _fmt(example.get("lddt_ca_hard_mean"), 4),
            f"{_fmt(example.get('global_epistemic_unbiased'), 3)} / "
            f"{_fmt(example.get('global_aleatoric_unbiased'), 3)}",
            f"{_fmt(example.get('within_spearman_epistemic_lddt'), 3)} / "
            f"{_fmt(example.get('within_spearman_epistemic_ca'), 3)}",
            html.escape(_ARCHETYPE_NOTES.get(
                archetype, "Representative diagnostic protein.")),
        ])
    case_table = render_summary_table(
        "Diagnostic Case Studies",
        ["Archetype", "Protein", "L", "TM Mean (SO(3))",
         "Hard lDDT-Cα (M×K mean)", "Global Epi / Ale — Unbiased (Å²)",
         "Within-chain ρ (local epistemic vs 1 − Hard lDDT-Cα / Cα error)",
         "Takeaway"],
        case_rows, raw_html=True,
        note=("Examples link to individual diagnostic pages; the six "
              "archetypes cover the balanced success/failure spectrum. "
              "Each within-chain value is Spearman ρ(local epistemic "
              "variance, target error): first 1 − Hard lDDT-Cα, second "
              "Cα error, computed across residues of each chain."))
    section4 = render_section(
        "cases", "Diagnostic Case Studies", case_table)

    secondary_rows: List[List[str]] = []
    for predictor in predictors:
        mirror_item = _get(
            prot_corr, predictor, "prot_err_tm_mirror_inv") or {}
        rmsd_item = _get(
            prot_corr, predictor, "prot_err_rmsd_angstrom") or {}
        ens_item = _get(
            prot_corr, predictor, "prot_err_tm_ens_medoid") or {}
        sel_item = _get(
            sel_prot, "1 - lddt_ca_hard_mean", predictor) or {}
        secondary_rows.append([
            _label(_PREDICTOR_LABELS, predictor),
            _corr_ci_text(mirror_item, "spearman"),
            _corr_ci_text(rmsd_item, "spearman"),
            _corr_ci_text(ens_item, "spearman"),
            _corr_ci_text(sel_item, "aurc", 4),
            _corr_ci_text(sel_item, "e_aurc", 4),
            _fmt(_get(sel_item, "value_at_coverage", "80%"), 4),
        ])
    secondary_table = render_summary_table(
        "Secondary Error Targets",
        ["Predictor", "1 − TM Mirror-Inv: ρ [95% CI]",
         "RMSD (Å): ρ [95% CI]", "1 − Ens-Medoid TM: ρ [95% CI]",
         "1 − Hard lDDT-Cα: AURC [95% CI]", "E-AURC [95% CI]",
         "Retained @ 80%"],
        secondary_rows, raw_html=True,
        note=("Across-protein Spearman correlations for the secondary "
              "error targets, plus protein-level selective prediction "
              "for 1 − Hard lDDT-Cα (AURC / excess AURC / retained value "
              "at 80% coverage); missing values are shown as —."))

    additional_auroc_rows: List[List[str]] = []
    for predictor in auroc_prot:
        tm70 = _get(auroc_prot, predictor, "tm_mean < 0.70") or {}
        lddt60 = _get(
            auroc_prot, predictor, "lddt_ca_hard_mean < 0.60") or {}
        additional_auroc_rows.append([
            _label(_PREDICTOR_LABELS, predictor),
            _auroc_ci_text(tm70, 4),
            _auroc_ci_text(lddt60, 4),
        ])
    tm70_pos, tm70_neg = _auroc_counts(auroc_prot, "tm_mean < 0.70")
    lddt60_pos, lddt60_neg = _auroc_counts(
        auroc_prot, "lddt_ca_hard_mean < 0.60")
    additional_auroc_table = render_summary_table(
        "Additional AUROC Thresholds",
        ["Predictor", "AUROC (TM Mean < 0.70) [95% CI]",
         "AUROC (Hard lDDT-Cα < 0.60) [95% CI]"],
        additional_auroc_rows, raw_html=True,
        note=("Protein-level AUROC for two additional high-error "
              f"thresholds. Counts (n pos / n neg): TM Mean < 0.70 = "
              f"{tm70_pos} / {tm70_neg}; Hard lDDT-Cα < 0.60 = "
              f"{lddt60_pos} / {lddt60_neg}."))

    raw_entries = [
        _raw_file_entry(
            out_dir,
            "calibration_per_protein.csv",
            f"Per-protein calibration metrics "
            f"({len(per_protein)} proteins).",
            len(per_protein),
        ),
        _raw_file_entry(
            out_dir,
            "calibration_summary.json",
            "Full calibration summary (correlations, selective "
            "prediction, AUROC, reliability, ablation).",
            None,
        ),
        _raw_file_entry(
            out_dir,
            "m_ablation.csv",
            "Ensemble-size (M) ablation results.",
            len(ablation),
        ),
    ]
    raw_card = render_raw_data_card(raw_entries)
    full_block = ""
    if include_full_tables:
        pp_headers = [
            "#", "Protein", "Chain", "Length", "TM Mean (SO(3))",
            "TM Mirror-Inv (O(3))", "Hard lDDT-Cα (M×K mean)",
            "Mean RMSD over M×K draws (Å)",
            "Global Epistemic — Unbiased (Å²)",
            "Global Aleatoric — Unbiased (Å²)",
            "Global Epistemic Share — Unbiased (%)",
            "Within-chain ρ (local epistemic vs 1 − Hard lDDT-Cα)",
            "Mirror Flip Rate (%)",
        ]
        pp_rows: List[List[str]] = []
        for i, rec in enumerate(per_protein):
            pp_rows.append([
                str(i),
                _protein_cell(rec.get("id", ""), i, link_by_idx),
                html.escape(str(rec.get("chain", ""))),
                _fmt(rec.get("length"), 0),
                _fmt(_metric_value(rec, "tm_mean"), 3),
                _fmt(_metric_value(rec, "tm_mirror_inv_mean"), 3),
                _fmt(_metric_value(rec, "lddt_ca_hard_mean"), 4),
                _fmt(_metric_value(rec, "rmsd_angstrom"), 3),
                _fmt(_metric_value(rec, "global_epistemic_unbiased"), 4),
                _fmt(_metric_value(rec, "global_aleatoric_unbiased"), 4),
                _fmt(_metric_value(
                    rec, "epistemic_fraction_global_unbiased_pct"), 2),
                _fmt(_metric_value(
                    rec, "within_spearman_epistemic_lddt"), 3),
                _fmt(_metric_value(rec, "prot_mirror_flip_rate_pct"), 2),
            ])
        pp_table = render_summary_table(
            f"Full Per-Protein Calibration Table "
            f"({len(per_protein)} proteins)",
            pp_headers, pp_rows, raw_html=True)
        full_block = (
            '<h3 style="margin-top:18px">Full Per-Protein Calibration '
            'Table</h3>' + pp_table
        )
    aux_body = (
        secondary_table + additional_auroc_table + full_block + raw_card
    )
    label = (
        "Auxiliary Diagnostics — Secondary Error Targets, Additional "
        "AUROC Thresholds, Full Per-Protein Calibration Table "
        f"({len(per_protein)} proteins) & Raw Data Files"
        if include_full_tables else
        "Auxiliary Diagnostics — Secondary Error Targets, Additional "
        "AUROC Thresholds & Raw Data Files"
    )
    details = render_details(label, aux_body, details_id="auxiliary")

    subtitle = (
        f"M={summary.get('M', '—')} · K={summary.get('K', '—')} · "
        f"N={summary.get('N', '—')} · estimator="
        f"{summary.get('estimator', 'unbiased')} · "
        f"cutoff={summary.get('cutoff', '—')} Å · "
        f"n_boot={summary.get('n_boot', '—')}"
    )
    nav = [
        ("calibration", "Calibration & Selective Prediction"),
        ("metrics", "Headline Calibration Metrics"),
        ("nll",
         "Probabilistic Calibration (NLL) & Single-Model Baseline"),
        ("m-scaling", "Ensemble Size (M) Scaling"),
        ("cases", "Diagnostic Case Studies"),
        ("auxiliary", "Auxiliary Diagnostics"),
        ("glossary", "Glossary"),
    ]
    body_sections = [
        section1, section2, section_nll, section3, section4, details,
    ]
    glossary = render_glossary(
        reference_html="\n".join(body_sections)
    )
    sections = [*body_sections, glossary] if glossary else body_sections
    page = render_html_page(
        title, subtitle, kpi_rows, sections,
        plotly_js_src=js_src, nav=nav)
    path = out_dir / "calibration_report.html"
    path.write_text(page, encoding="utf-8")
    return path


def calibration_3d_figure(
    per_residue: Mapping[str, Any], *, title: str = "",
    label: str = "Unbiased",
):
    """Build the 1x2 3D true-error vs predicted-epistemic comparison."""
    from plotly.subplots import make_subplots

    indices = np.asarray(per_residue["indices"])
    xyz = np.asarray(per_residue["xyz"], dtype=np.float64)
    err_lddt = np.asarray(
        per_residue["error_lddt"], dtype=np.float64)
    local_epi = np.asarray(
        per_residue["local_epistemic"], dtype=np.float64)
    valid = np.isfinite(xyz).all(axis=-1)
    fig = make_subplots(
        rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            "Ground-truth 1 − Hard lDDT-Cα (per residue, M×K mean)",
            f"Predicted Local Epistemic — {label} (Å²)",
        ),
        horizontal_spacing=0.03,
    )
    true_coords = per_residue.get("true_coords")
    if true_coords is not None:
        true_arr = np.asarray(true_coords, dtype=np.float64)
        if true_arr.shape == xyz.shape and np.isfinite(true_arr).all():
            aligned_true = _align_structures_to_reference(
                true_arr[None], xyz)[0]
            for col in (1, 2):
                _add_ground_truth_ghost(
                    fig, aligned_true, col,
                    name="Ground truth ghost" if col == 1 else "",
                    showlegend=False)
    error_vals = np.where(valid, err_lddt, 0.0)
    error_sizes = _scaled_marker_sizes(
        error_vals, 1.0, base=5.0, span=16.0)
    _add_chain(
        fig, xyz, valid, 1, name="ground-truth lDDT error",
        color="#555555", width=2.5, values=error_vals,
        value_sizes=error_sizes, colorscale="RdYlBu_r",
        value_range=(0.0, 1.0),
        cbar_title="1 − Hard lDDT-Cα (ground-truth mean)", cbar_x=0.23,
        cbar_y=-0.08, cbar_len=0.36, show_legend=False)
    epi_vals = np.where(valid, local_epi, 0.0)
    epi_top = max(_finite_max(local_epi), 1e-3)
    epi_sizes = _scaled_marker_sizes(
        epi_vals, epi_top, base=5.0, span=16.0)
    _add_chain(
        fig, xyz, valid, 2, name="epistemic", color="#555555",
        width=2.5, values=epi_vals, value_sizes=epi_sizes,
        colorscale="Magma", value_range=(0.0, epi_top),
        cbar_title=f"Local Epistemic Var — {label} (Å²)", cbar_x=0.77,
        cbar_y=-0.08, cbar_len=0.36, show_legend=False)
    fig.update_scenes(
        xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
        aspectmode="data", camera=dict(eye=dict(x=1.0, y=1.0, z=1.0)))
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=520, margin=dict(l=10, r=10, t=65, b=95),
        paper_bgcolor="white",
    )
    return fig


def calibration_track_figure(
    per_residue: Mapping[str, Any], *, title: str = "",
    label: str = "Unbiased",
):
    """Build a synchronized 2-row 1D residue track with twin top axes."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    indices = np.asarray(per_residue["indices"])
    err_lddt = np.asarray(
        per_residue["error_lddt"], dtype=np.float64)
    err_ca = np.asarray(per_residue["error_ca"], dtype=np.float64)
    local_epi = np.asarray(
        per_residue["local_epistemic"], dtype=np.float64)
    local_ale = np.asarray(
        per_residue["local_aleatoric"], dtype=np.float64)
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        specs=[[{"secondary_y": True}], [{}]],
    )
    fig.add_trace(go.Scatter(
        x=indices, y=err_lddt, mode="lines+markers",
        name="1 − Hard lDDT-Cα",
        line=dict(color="#c0392b", width=1.8),
        marker=dict(size=4, color="#c0392b"),
        hovertemplate=(
            "Residue %{x}<br>1 − Hard lDDT-Cα = %{y:.4f}"
            "<extra></extra>"
        ),
    ), row=1, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(
        x=indices, y=err_ca, mode="lines+markers",
        name="Ground-truth Cα Error (Å, M×K mean)",
        line=dict(color="#e67e22", width=1.8, dash="dot"),
        marker=dict(size=4, color="#e67e22"),
        hovertemplate=(
            "Residue %{x}<br>Ground-truth Cα error = %{y:.3f} Å"
            "<extra></extra>"
        ),
    ), row=1, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(
        x=indices, y=local_epi, mode="lines+markers",
        name=f"Local Epistemic — {label} (Å²)",
        line=dict(color="#2b6cb0", width=1.8),
        marker=dict(size=4, color="#2b6cb0"),
        hovertemplate=(
            "Residue %{x}<br>Local Epistemic = %{y:.4f} Å²"
            "<extra></extra>"
        ),
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=indices, y=local_ale, mode="lines+markers",
        name=f"Local Aleatoric — {label} (Å²)",
        line=dict(color="#27ae60", width=1.8),
        marker=dict(size=4, color="#27ae60"),
        hovertemplate=(
            "Residue %{x}<br>Local Aleatoric = %{y:.4f} Å²"
            "<extra></extra>"
        ),
    ), row=2, col=1)
    fig.update_yaxes(
        title_text="1 − Hard lDDT-Cα", range=[0.0, 1.0],
        row=1, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="Ground-truth Cα error (Å)", row=1, col=1,
        secondary_y=True)
    fig.update_yaxes(
        title_text="Variance (Å²)", row=2, col=1)
    fig.update_xaxes(
        title_text="Residue Position (0-indexed)", row=2, col=1)
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=480, margin=dict(l=58, r=62, t=65, b=48),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def calibration_scatter_figure(
    per_residue: Mapping[str, Any], *, title: str = "",
    label: str = "Unbiased", rho_lddt: float | None = None,
    pearson_lddt: float | None = None, height: int = 380,
):
    """Build the per-residue epistemic vs true-error scatter."""
    import plotly.graph_objects as go

    indices = np.asarray(per_residue["indices"])
    err_lddt = np.asarray(
        per_residue["error_lddt"], dtype=np.float64)
    err_ca = np.asarray(per_residue["error_ca"], dtype=np.float64)
    local_epi = np.asarray(
        per_residue["local_epistemic"], dtype=np.float64)
    keep = np.isfinite(local_epi) & np.isfinite(err_lddt)
    fig = go.Figure(go.Scatter(
        x=local_epi[keep], y=err_lddt[keep], mode="markers",
        marker=dict(size=6, color="#2b6cb0", opacity=0.8),
        customdata=np.stack(
            [indices[keep], err_ca[keep]], axis=1) if keep.any()
        else np.zeros((0, 2)),
        hovertemplate=(
            "Residue Position %{customdata[0]}<br>"
            f"Local Epistemic — {label} (Å²) = %{{x:.4f}}<br>"
            "1 − Hard lDDT-Cα (M×K mean) = %{y:.4f}<br>"
            "Ground-truth Cα error (Å) = %{customdata[1]:.3f}"
            "<extra></extra>"
        ),
    ))
    annotation = ""
    if rho_lddt is not None and np.isfinite(rho_lddt):
        annotation = f"Spearman ρ = {_fmt(rho_lddt, 3)}"
        if pearson_lddt is not None and np.isfinite(pearson_lddt):
            annotation += f" · Pearson r = {_fmt(pearson_lddt, 3)}"
    if annotation:
        fig.add_annotation(
            text=annotation, xref="paper", yref="paper",
            x=0.02, y=0.98, xanchor="left", yanchor="top",
            showarrow=False, font=dict(size=11),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#ccc", borderwidth=1,
        )
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        height=height, margin=dict(l=58, r=18, t=48, b=48),
        paper_bgcolor="white",
        xaxis_title=f"Local Epistemic — {label} (Å²)",
        yaxis_title="1 − Hard lDDT-Cα",
    )
    return fig


_CALIBRATION_TABLE_ORDER = (
    ("Archetype", "archetype", None),
    ("Protein ID", "id", None),
    ("Chain", "chain", None),
    ("Valid Length", "length", None),
    ("TM Mean (SO(3))", "tm_mean", 4),
    ("TM Ens-Medoid (SO(3))", "tm_ens_medoid", 4),
    ("TM Mirror-Inv (O(3))", "tm_mirror_inv_mean", 4),
    ("Hard lDDT-Cα (mean over M×K draws)", "lddt_ca_hard_mean", 4),
    ("Smooth lDDT-Cα (mean over member medoids)",
     "lddt_ca_smooth_medoid", 4),
    ("Mean RMSD over M×K draws (Å)", "rmsd_angstrom", 3),
    ("Mirror Flip Rate (%)", "prot_mirror_flip_rate_pct", 2),
    ("Global Aleatoric — Unbiased (Å²)",
     "global_aleatoric_unbiased", 4),
    ("Global Aleatoric — Plug-in (Å²)", "global_aleatoric_plugin", 4),
    ("Global Epistemic — Unbiased (Å²)",
     "global_epistemic_unbiased", 4),
    ("Global Epistemic — Plug-in (Å²)", "global_epistemic_plugin", 4),
    ("Global Total — Unbiased (Å²)", "global_total_unbiased", 4),
    ("Global Total — Plug-in (Å²)", "global_total_plugin", 4),
    ("Local Aleatoric — Unbiased (Å²)", "local_aleatoric_unbiased", 4),
    ("Local Aleatoric — Plug-in (Å²)", "local_aleatoric_plugin", 4),
    ("Local Epistemic — Unbiased (Å²)", "local_epistemic_unbiased", 4),
    ("Local Epistemic — Plug-in (Å²)", "local_epistemic_plugin", 4),
    ("Local Total — Unbiased (Å²)", "local_total_unbiased", 4),
    ("Local Total — Plug-in (Å²)", "local_total_plugin", 4),
    ("Global Epistemic Share — Unbiased (%)",
     "epistemic_fraction_global_unbiased_pct", 2),
    ("Within-chain Spearman ρ (local epistemic vs 1 − Hard lDDT-Cα)",
     "within_spearman_epistemic_lddt", 4),
    ("Within-chain Pearson r (local epistemic vs 1 − Hard lDDT-Cα)",
     "within_pearson_epistemic_lddt", 4),
    ("Within-chain Spearman ρ (local epistemic vs Cα error)",
     "within_spearman_epistemic_ca", 4),
    ("Within-chain Pearson r (local epistemic vs Cα error)",
     "within_pearson_epistemic_ca", 4),
)


_CALIBRATION_HEADLINE_KEYS = frozenset({
    "archetype",
    "id",
    "chain",
    "length",
    "tm_mean",
    "tm_ens_medoid",
    "tm_mirror_inv_mean",
    "lddt_ca_hard_mean",
    "global_epistemic_unbiased",
    "global_aleatoric_unbiased",
    "epistemic_fraction_global_unbiased_pct",
    "prot_mirror_flip_rate_pct",
    "within_spearman_epistemic_lddt",
    "within_spearman_epistemic_ca",
})


def _calibration_rows(
    protein: Mapping[str, Any],
    *,
    exclude_keys: frozenset[str] = frozenset(),
) -> List[tuple[str, str]]:
    rows: List[tuple[str, str]] = []
    for label, key, digits in _CALIBRATION_TABLE_ORDER:
        if key in exclude_keys:
            continue
        if key not in protein or protein[key] is None:
            continue
        value = protein[key]
        if digits is None:
            if key == "length":
                try:
                    text = str(int(float(value)))
                except (TypeError, ValueError):
                    text = str(value)
            else:
                text = str(value)
        else:
            text = _fmt(value, digits)
        rows.append((label, text))
    return rows


def write_calibration_protein_html(
    path: Path | str,
    *,
    protein: Mapping[str, Any],
    per_residue: Mapping[str, Any],
    title: str = "Calibration example",
    subtitle: str | None = None,
    plotly_js: str = "directory",
    js_dir=None,
    js_depth: int = 0,
    back_link=None,
    glossary_href: str = "../calibration_report.html#glossary",
) -> Path:
    """Write a diagnostic calibration page with split cards + auxiliary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    estimator_raw = str(protein.get("estimator", "unbiased")).lower()
    label = _ESTIMATOR_LABEL.get(estimator_raw, "Unbiased")
    archetype = str(protein.get("archetype", ""))
    archetype_display = archetype_label(archetype)
    diagnosis = _ARCHETYPE_NOTES.get(
        archetype, "Representative diagnostic protein.")
    rho = protein.get("within_spearman_epistemic_lddt")
    pearson = protein.get("within_pearson_epistemic_lddt")
    identity = _protein_identity(
        protein.get("id", ""), protein.get("chain", "?"),
        protein.get("length", 0))
    display_title = title or identity

    headline_rows = [
        ["Archetype & Diagnosis",
         f"{archetype_display} — {diagnosis}"],
        ["Protein / Chain / L", identity],
        ["TM Mean / Ens-Medoid / Mirror-Inv",
         f"{_fmt(protein.get('tm_mean'), 3)} / "
         f"{_fmt(protein.get('tm_ens_medoid'), 3)} / "
         f"{_fmt(protein.get('tm_mirror_inv_mean'), 3)}"],
        ["Hard lDDT-Cα (mean over M×K draws)",
         _fmt(protein.get("lddt_ca_hard_mean"), 4)],
        ["Global Epistemic — Unbiased (Å²)",
         _fmt(protein.get("global_epistemic_unbiased"), 4)],
        ["Global Aleatoric — Unbiased (Å²)",
         _fmt(protein.get("global_aleatoric_unbiased"), 4)],
        ["Global Epistemic Share — Unbiased (%)",
         _fmt(protein.get("epistemic_fraction_global_unbiased_pct"), 2)],
        ["Mirror Flip Rate (%)",
         _fmt(protein.get("prot_mirror_flip_rate_pct"), 2)],
        ["Within-chain ρ (local epistemic vs 1 − Hard lDDT-Cα)",
         _fmt(protein.get("within_spearman_epistemic_lddt"), 3)],
        ["Within-chain ρ (local epistemic vs Cα error)",
         _fmt(protein.get("within_spearman_epistemic_ca"), 3)],
    ]
    headline = render_summary_table(
        "Headline Diagnostic Summary", ["Metric", "Value"],
        headline_rows, raw_html=True,
        note=("Unbiased variances are finite-K bias-corrected; within-"
              "chain correlations are Spearman ρ across the residues of "
              "this chain. Pooled and across-protein values are labelled "
              "explicitly."))

    fig_3d = calibration_3d_figure(per_residue, label=label)
    fig_track = calibration_track_figure(per_residue, label=label)
    fig_scatter = calibration_scatter_figure(
        per_residue, label=label,
        rho_lddt=None if rho is None else float(rho),
        pearson_lddt=None if pearson is None else float(pearson))
    cards = [
        render_figure_card(
            fig_3d, title="3D Error vs. Uncertainty Comparison",
            note=("Same consensus ensemble-medoid geometry in both "
                  "panels: left colored by ground-truth "
                  "1 − Hard lDDT-Cα averaged over all M×K draws per "
                  "residue; right by predicted local epistemic variance "
                  "(between-model, unbiased, Å²). Ground truth is the "
                  "solid light-gray ghost aligned onto the ensemble "
                  "medoid. Colors are ensemble-mean residuals, not the "
                  "medoid's own lDDT.")),
    ]
    if per_residue.get("member_medoids") is not None:
        fig_structure = ensemble_structure_figure(
            per_residue["member_medoids"],
            per_residue.get("all_draws"),
            medoid_index=per_residue.get("ens_medoid_index"),
            residue_indices=per_residue.get("indices"),
            true_coords=per_residue.get("true_coords"))
        cards.append(render_figure_card(
            fig_structure,
            title="Ensemble Structure Spread — Model Medoids & All Draws",
            note=("Left: M per-model medoid structures aligned onto the "
                  "pairwise-TM consensus medoid; right: all M×K draws "
                  "aligned onto the same consensus medoid. Residue Index "
                  "shows the consensus medoid solid with an N→C sequence "
                  "gradient and all other structures as translucent "
                  "N→C-colored ghosts; Plain colors each member/draw by "
                  "source model. Ground truth is the solid light-gray "
                  "ghost.")))
    cards.extend([
        render_figure_card(
            fig_track, title="Synchronized 2-Row 1D Residue Track",
            note=("Top: ground-truth 1 − Hard lDDT-Cα (left axis) and "
                  "ground-truth Cα error in Å (right axis), both "
                  "averaged over all M×K draws per residue. Bottom: "
                  "predicted local epistemic and aleatoric variance in "
                  f"Å² ({label} estimator).")),
        render_figure_card(
            fig_scatter, title="Per-Residue Calibration Scatter",
            note=("Per-residue local epistemic variance (Å², "
                  f"{label} estimator) vs ground-truth "
                  "1 − Hard lDDT-Cα (mean over M×K draws); annotation "
                  "reports within-chain residue-level Spearman ρ and "
                  "Pearson r.")),
    ])
    full_rows = _calibration_rows(
        protein, exclude_keys=_CALIBRATION_HEADLINE_KEYS)
    full_table = render_summary_table(
        "Additional Metrics (not shown above)",
        ["Metric", "Value"], full_rows, raw_html=True,
        note=("Metrics already displayed in the Headline Diagnostic "
              "Summary are omitted. Extra metrics such as Smooth lDDT-Cα, "
              "Plug-in variance components, local variances, and "
              "within-chain Pearson correlations are included here."))
    details = render_details(
        f"Auxiliary Diagnostics — Additional Metrics "
        f"({len(full_rows)} not shown above)",
        full_table, details_id="auxiliary")

    context = subtitle
    if not context or context == display_title:
        context = f"Archetype: {archetype_display} · Diagnostic example"
    js_root = Path(js_dir) if js_dir is not None else path.parent
    js_src = resolve_plotlyjs(js_root, plotly_js, depth=js_depth)
    page = render_html_page(
        display_title, context, [], [headline, *cards, details],
        plotly_js_src=js_src, back_link=back_link,
        nav=[("auxiliary", "Auxiliary Diagnostics"),
             (glossary_href, "Glossary")],
    )
    path.write_text(page, encoding="utf-8")
    return path
