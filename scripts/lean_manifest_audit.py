#!/usr/bin/env python3
r'''Аудит Lean-ядра по manifest JSON (lake exe tev_export).

Читает lean/build/lean_manifest.json + canonical_rationals.json, проверяет:
  A. axiom gate          -- sorry / custom axioms / nonstandard
  B. dependency DAG      -- циклы, уровни, сравнение с текстовым DAG
  C. fraction provenance -- sources дробей <-> текст статьи
  D. theorem coverage    -- \leancite{} <-> short_name, uncited physics

Существующие скрипты (run_audit.py, dag_compiler.py) не трогает.
'''

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Путь к файлам
# ---------------------------------------------------------------------------

def resolve_path(rel_candidates: list[str]) -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    roots = [Path.cwd(), repo_root, repo_root.parent]
    for base in roots:
        for c in rel_candidates:
            p = (base / c).resolve()
            if p.exists():
                return p
    raise FileNotFoundError("Файл не найден. Проверены пути:\n  " + "\n  ".join(
        str(base / c) for base in roots for c in rel_candidates))


# ---------------------------------------------------------------------------
# Блок A: axiom gate
# ---------------------------------------------------------------------------

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN_AXIOMS = {"sorryAx", "<nonstandard>"}


def audit_axioms(manifest: dict) -> dict:
    decls = manifest["declarations"]
    sorry_by_module = defaultdict(list)
    nonstd_by_module = defaultdict(list)
    allowed_usage = defaultdict(int)
    total_with_axioms = 0

    for d in decls:
        axioms = set(d.get("axioms", []))
        if not axioms:
            continue
        total_with_axioms += 1
        mod = d["module"]
        if d.get("has_sorry"):
            sorry_by_module[mod].append(d["name"])
        for a in axioms:
            if a in FORBIDDEN_AXIOMS:
                nonstd_by_module[mod].append(f"{d['name']}:{a}")
            elif a in ALLOWED_AXIOMS:
                allowed_usage[a] += 1

    fatal = bool(sorry_by_module) or bool(nonstd_by_module)
    return {
        "fatal": fatal,
        "sorry_modules": dict(sorry_by_module),
        "nonstandard_modules": dict(nonstd_by_module),
        "allowed_usage": dict(allowed_usage),
        "declarations_with_axioms": total_with_axioms,
        "custom_axioms": manifest.get("custom_axioms", []),
        "extra_nonstandard": manifest.get("extra_nonstandard_axioms", []),
    }


# ---------------------------------------------------------------------------
# Блок B: DAG из manifest (tev_deps)
# ---------------------------------------------------------------------------

def build_manifest_dag(manifest: dict) -> dict:
    decls = manifest["declarations"]
    nodes = [d["name"] for d in decls]
    node_set = set(nodes)
    edges = []          # (parent, child)
    adj = defaultdict(list)
    rev = defaultdict(list)

    for d in decls:
        deps = [x for x in d.get("tev_deps", []) if x in node_set and x != d["name"]]
        for dep in deps:
            # Ребро: dep -> d["name"] (зависимость предшествует зависимой)
            edges.append((dep, d["name"]))
            adj[dep].append(d["name"])
            rev[d["name"]].append(dep)

    # Топологическая сортировка (Kahn) + уровни
    indeg = defaultdict(int)
    for u, v in edges:
        indeg[v] += 1
    queue = [n for n in nodes if indeg[n] == 0]
    order = []
    level = {}
    while queue:
        u = queue.pop(0)
        order.append(u)
        level[u] = max([level.get(v, -1) for v in rev[u]] + [-1]) + 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    cycle = len(order) != len(nodes)
    return {
        "nodes": len(nodes),
        "edges": len(edges),
        "edge_set": set(edges),
        "cycle_detected": cycle,
        "topological_order": order,
        "levels": level,
        "roots": [n for n in nodes if indeg[n] == 0],
        "leaves": [n for n in nodes if not adj[n]],
    }


def compare_dags(lean_dag: dict, text_dag_path: Path) -> dict:
    """Статус текстового DAG + сводка.

    Узлы имеют разную природу (формула LaTeX vs декларация Lean), поэтому
    прямое сравнение рёбер не имеет смысла — семантическое покрытие проверяется
    блоком D через \\leancite{}.
    """
    try:
        text_data = json.loads(text_dag_path.read_text(encoding="utf-8"))
        text_edges = [(e["from"], e["to"]) for e in text_data.get("edges", [])]
        text_nodes = text_data.get("nodes", [])
    except (FileNotFoundError, json.JSONDecodeError):
        return {"status": "no_text_dag", "note": "текстовый DAG не найден"}

    return {
        "text_status": "acyclic" if text_data.get("acyclic") else "CYCLE",
        "text_nodes": len(text_nodes),
        "text_edges": len(text_edges),
        "lean_nodes": lean_dag["nodes"],
        "lean_edges": lean_dag["edges"],
    }


# ---------------------------------------------------------------------------
# Блок C: fraction provenance
# ---------------------------------------------------------------------------

def audit_fractions(manifest: dict, rats_data: dict, tex_path: Path) -> dict:
    decls = manifest["declarations"]
    # mapping: declaration name -> set of fractions it contains
    frac_sources = defaultdict(set)
    for d in decls:
        pass  # fractions are already grouped in rats_data by "frac"

    canon_fracs = {r["frac"]: r for r in rats_data["rationals"]}
    sources_map = {r["frac"]: set(r.get("sources", [])) for r in rats_data["rationals"]}

    # Дроби из текста
    tex_text = tex_path.read_text(encoding="utf-8")
    tex_fracs = set()
    for line in tex_text.splitlines():
        clean = re.sub(r"(?<!\\)%.*", "", line)
        for a, b in re.findall(r"\\d?frac\{(-?\d+)\}\{(\d+)\}", clean):
            ia, ib = abs(int(a)), int(b)
            if ib > 1:
                g = __import__("math").gcd(ia, ib)
                tex_fracs.add(f"{ia // g}/{ib // g}")

    # Проверка sources: все ли имена существуют в manifest?
    decl_names = {d["name"] for d in decls}
    broken_sources = {}
    for frac, srcs in sources_map.items():
        missing = srcs - decl_names
        if missing:
            broken_sources[frac] = sorted(missing)

    # Обратная проверка: дроби в тексте, которых нет в Lean JSON
    text_only = sorted(tex_fracs - set(canon_fracs.keys()))
    # Дроби в Lean, которых нет в тексте (внутренние)
    lean_only = sorted(set(canon_fracs.keys()) - tex_fracs)

    return {
        "canonical_count": len(canon_fracs),
        "tex_fraction_count": len(tex_fracs),
        "broken_sources": broken_sources,
        "text_only": text_only[:20],
        "lean_only": lean_only[:20],
        "coverage_text_of_canonical": round(len(set(canon_fracs) & tex_fracs) / max(len(canon_fracs), 1), 3),
    }


# ---------------------------------------------------------------------------
# Вспомогательный фильтр: компиляторный/технический мусор (не физика)
# ---------------------------------------------------------------------------

COMPILER_EXACT = {
    "inj", "injEq", "ctorIdx", "ofNat_ctorIdx", "congr_simp",
    "ext", "ext_iff", "rec", "recOn", "casesOn", "noConfusion",
    "noConfusionType", "below", "binductionOn", "brecOn", "sizeOf_spec",
}

TECH_HELPER_EXACT = {
    "all_true_mem", "c2_fderiv_differentiable", "compField_c2",
    "clm_add_apply", "clm_smulRight_apply", "coordDeriv_zero",
    "cos_two_pi_div_three", "sin_two_pi_div_three", "cos_four_pi_div_three",
    "sin_four_pi_div_three", "sin_integral_zero_pi", "cos_mul_sin_integral_zero_pi",
    "p2_mul_sin_integral_zero_pi", "spectralTraceNat_eq_of_le",
    "one_sub_cos_le_half_sq", "pi_lt_324", "sin_ge_sub_cube_nonneg",
    "testJets_zero_mem", "toLp_zero", "dot3_hasDerivAt", "sq_hasDerivAt",
    "torusMode_d2_theta1", "torusMode_d2_theta2", "inner_basis",
    "waveCovectorCLM_apply", "waveCovectorCLM_basis", "ζ_add_conj",
    "born_postulate_reproduces_quantum_module", "g2_two_loop_gauge_splitting",
    "lorentzBoostCLM_b0", "lorentzBoostCLM_b1", "lorentzGamma_sq_mul",
    "lorentz_beta_sq_lt_one", "fderiv_mul_sub_apply",
}

TECH_HELPER_PREFIXES = (
    "mk.", "b2_", "e0_", "e1_", "e2_", "integral_", "sum_fin_",
    "lanczos_row_", "rpow_sub_left_", "divergence_", "partial1_",
    "space_", "hasDerivAt_", "spectralTraceNat_",
)

TECH_HELPER_SUFFIXES = (
    "_val", ".ext", ".ext_iff", ".inj", ".injEq", ".ctorIdx",
    "_pos_si", "_aux",
)


def is_plumbing_theorem(full_name: str, short_name: str) -> bool:
    if full_name.startswith("TevMaster.MasterDagConsistency."):
        return True
    if short_name in COMPILER_EXACT or short_name in TECH_HELPER_EXACT:
        return True
    if short_name.startswith(TECH_HELPER_PREFIXES):
        return True
    if short_name.endswith(TECH_HELPER_SUFFIXES):
        return True
    parts = full_name.split(".")
    if len(parts) >= 5 and parts[-2][0].isupper():
        return True
    return False


# ---------------------------------------------------------------------------
# Блок D: theorem coverage
# ---------------------------------------------------------------------------

def audit_theorem_coverage(manifest: dict, tex_path: Path) -> dict:
    decls = manifest["declarations"]
    public_thms = [d for d in decls if d["kind"] == "theorem" and d["visibility"] == "public"]
    all_short = {d["short_name"] for d in decls}
    thm_short = {d["short_name"] for d in public_thms}

    tex_text = tex_path.read_text(encoding="utf-8")
    cited = set(re.findall(r"\\leancite\{([^}]+)\}", tex_text))

    stale_in_tex = sorted(cited - all_short)
    uncited_public = sorted(thm_short - cited)

    # Группировка по модулям (физически значимые vs plumbing)
    uncited_physics = defaultdict(list)
    uncited_plumbing_cnt = 0
    for d in public_thms:
        sn, fn = d["short_name"], d["name"]
        if sn not in cited:
            if is_plumbing_theorem(fn, sn):
                uncited_plumbing_cnt += 1
            else:
                uncited_physics[d["module"]].append(sn)

    return {
        "public_theorems": len(public_thms),
        "cited_in_tex": len(cited & thm_short),
        "stale_in_tex": stale_in_tex,
        "uncited_public": len(uncited_public),
        "uncited_physics_count": sum(len(v) for v in uncited_physics.values()),
        "uncited_plumbing_filtered": uncited_plumbing_cnt,
        "uncited_by_module": dict(uncited_physics),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Аудит Lean-ядра по manifest JSON")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--rationals", default=None)
    parser.add_argument("--tex", default=None)
    parser.add_argument("--text-dag", default=None)
    args = parser.parse_args()

    manifest_path = Path(args.manifest) if args.manifest else resolve_path(
        ["lean/build/lean_manifest.json", "build/lean_manifest.json"])
    rationals_path = Path(args.rationals) if args.rationals else resolve_path(
        ["lean/build/canonical_rationals.json", "build/canonical_rationals.json"])
    tex_path = Path(args.tex) if args.tex else resolve_path(
        ["dist/book_tree_latest.tex", "book_tree_latest.tex"])

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rats_data = json.loads(rationals_path.read_text(encoding="utf-8"))

    print(f"Manifest : {manifest_path.resolve()}")
    print(f"Rationals: {rationals_path.resolve()}")
    print(f"TeX      : {tex_path.resolve()}\n")

    # A. axiom gate
    ax = audit_axioms(manifest)
    print("=== A. AXIOM GATE ===")
    print(f"  declarations with axioms: {ax['declarations_with_axioms']}")
    print(f"  allowed (propext/choice/Quot.sound): {ax['allowed_usage']}")
    print(f"  sorry modules: {ax['sorry_modules'] or 'none'}")
    print(f"  nonstandard: {ax['nonstandard_modules'] or 'none'}")
    print(f"  custom_axioms: {len(ax['custom_axioms'])}, extra_nonstandard: {len(ax['extra_nonstandard'])}")
    print(f"  STATUS: {'FATAL' if ax['fatal'] else 'OK'}\n")

    # B. DAG
    print("=== B. DEPENDENCY DAG (manifest) ===")
    dag = build_manifest_dag(manifest)
    print(f"  nodes: {dag['nodes']} | edges: {dag['edges']} | cycle: {dag['cycle_detected']}")
    print(f"  roots: {len(dag['roots'])} | leaves: {len(dag['leaves'])}")
    if dag["cycle_detected"]:
        print("  STATUS: FATAL (цикл)\n")
    else:
        text_dag = Path(args.text_dag) if args.text_dag else resolve_path(
            ["data_report/book_tree_latest.dag.json", "data/canonical_dag.json"])
        cmp = compare_dags(dag, text_dag)
        print(f"  сравнение с текстовым DAG: {cmp}")
        print("  STATUS: OK\n")

    # C. fractions
    print("=== C. FRACTION PROVENANCE ===")
    frac = audit_fractions(manifest, rats_data, tex_path)
    print(f"  canonical fractions in Lean: {frac['canonical_count']}")
    print(f"  fractions in TeX text: {frac['tex_fraction_count']}")
    print(f"  coverage (text of canonical): {frac['coverage_text_of_canonical']}")
    print(f"  broken sources: {frac['broken_sources'] or 'none'}")
    print(f"  only in text: {frac['text_only']}")
    print(f"  only in Lean: {frac['lean_only']}")
    print()

    # D. theorem coverage
    print("=== D. THEOREM COVERAGE ===")
    cov = audit_theorem_coverage(manifest, tex_path)
    print(f"  public theorems: {cov['public_theorems']}")
    print(f"  cited in TeX: {cov['cited_in_tex']} | stale: {cov['stale_in_tex']}")
    print(f"  uncited public: {cov['uncited_public']} (из них plumbing-отфильтровано: {cov['uncited_plumbing_filtered']})")
    print(f"  физически значимых вне \\leancite: {cov['uncited_physics_count']}")
    for mod, names in sorted(cov["uncited_by_module"].items()):
        print(f"    [{mod}] ({len(names)}): {', '.join(names[:8])}")
    print()

    # Сохраняем машинный отчёт (для CI и дальнейшей обработки)
    report = {
        "schema": "lean_manifest_audit",
        "axiom_gate": ax,
        "dependency_dag": {
            "nodes": dag["nodes"],
            "edges": dag["edges"],
            "cycle_detected": dag["cycle_detected"],
            "roots": len(dag["roots"]),
            "leaves": len(dag["leaves"]),
            "text_dag_comparison": cmp,
        },
        "fraction_provenance": frac,
        "theorem_coverage": cov,
        "has_fatal": bool(
            ax["fatal"] or dag["cycle_detected"] or frac["broken_sources"] or cov["stale_in_tex"]),
    }
    out_dir = Path("data_report")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "lean_manifest_audit.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nОтчёт сохранён: {out_path.resolve()}")

    has_err = bool(
        ax["fatal"] or dag["cycle_detected"] or frac["broken_sources"] or cov["stale_in_tex"])
    return 1 if has_err else 0


if __name__ == "__main__":
    sys.exit(main())
