"""Versioned offline v2_astra_r3 rescorer for Stage 4 frozen prediction artifacts.

Preserves all original *_summary.json files untouched and applies identical Astra Round 3 fixes:
1. Strict lab_panel_state partition check (within-list uniqueness + union == visible_lab_eids).
2. Genuine whole-response JSON validity (strict_whole_raw_json_rate) alongside legacy raw_valid_json_rate.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import eval_stage4_suite as ev


def _load_and_reparse(path: str) -> List[Dict[str, Any]]:
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in rows:
        raw = r.get("raw_pred")
        if raw is not None:
            pj, is_raw = ev.parse_json_two_layers(str(raw))
            r["pred_json"] = pj
            r["is_raw_json"] = is_raw
            r["is_strict_whole_raw_json"] = ev.is_strict_whole_raw_json(str(raw))
        else:
            r["is_strict_whole_raw_json"] = bool(r.get("is_raw_json"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--mimic-preds", required=True)
    ap.add_argument("--lab-state-preds", default="")
    ap.add_argument("--synth-preds", default="")
    ap.add_argument("--json-fmt-preds", default="")
    ap.add_argument("--orig-summary", default="")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    mimic_rows = _load_and_reparse(args.mimic_preds)
    if args.lab_state_preds and Path(args.lab_state_preds).exists():
        ls_override = [r for r in _load_and_reparse(args.lab_state_preds) if r.get("domain") == "lab_panel_state"]
        mimic_rows = [r for r in mimic_rows if r.get("domain") != "lab_panel_state"] + ls_override

    summary: Dict[str, Any] = {
        "name": args.name,
        "scoring_version": "v2_astra_r3",
        "source_artifacts": {
            "mimic_preds": args.mimic_preds,
            "lab_state_preds": args.lab_state_preds or None,
            "synth_preds": args.synth_preds or None,
            "json_fmt_preds": args.json_fmt_preds or None,
            "orig_summary": args.orig_summary or None,
        },
        "mimic_lab": ev.score_lab_items([r for r in mimic_rows if r.get("domain") == "lab"]),
        "mimic_lab_panel_state": ev.score_lab_state_items([r for r in mimic_rows if r.get("domain") == "lab_panel_state"]),
        "mimic_microbiology": ev.score_micro_items([r for r in mimic_rows if r.get("domain") == "microbiology"]),
        "mimic_medication": ev.score_med_items([r for r in mimic_rows if r.get("domain") == "medication"]),
        "synthetic_holdout": ev.score_synth_items(_load_and_reparse(args.synth_preds)) if args.synth_preds and Path(args.synth_preds).exists() else {},
        "json_format_preservation": ev.score_json_format_items(_load_and_reparse(args.json_fmt_preds)) if args.json_fmt_preds and Path(args.json_fmt_preds).exists() else {},
        "cmb_clin": {},
    }

    if args.orig_summary and Path(args.orig_summary).exists():
        orig = json.loads(Path(args.orig_summary).read_text(encoding="utf-8"))
        summary["cmb_clin"] = orig.get("cmb_clin", {})

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
