#!/usr/bin/env python3
import argparse
import json
import re
import sys
from collections import defaultdict
from math import gcd
from pathlib import Path


def resolve_path(rel_candidates: list[str]) -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    roots = [Path.cwd(), repo_root, repo_root.parent]
    checked = []
    for base in roots:
        for c in rel_candidates:
            p = (base / c).resolve()
            checked.append(str(p))
            if p.exists():
                return p
    raise FileNotFoundError("Файл не найден. Проверены пути:\n  " + "\n  ".join(checked))


# Компиляторные и служебные имена Lean, которые не нужно выносить в leanbox
COMPILER_EXACT = {
    "inj", "injEq", "ctorIdx", "ofNat_ctorIdx", "congr_simp",
    "ext", "ext_iff", "rec", "recOn", "casesOn", "noConfusion",
    "noConfusionType", "below", "binductionOn", "brecOn", "sizeOf_spec",
}

TECH_HELPER_EXACT = {
    "all_true_mem", "ball_volume_integral", "sphere_surface_integral",
    "c2_fderiv_differentiable", "compField_c2", "clm_add_apply",
    "clm_smulRight_apply", "coordDeriv_zero", "complex_normSq_exp_I_mul_real",
    "complex_normSq_ofReal", "cos_two_pi_div_three", "sin_two_pi_div_three",
    "cos_four_pi_div_three", "sin_four_pi_div_three",
    "sin_integral_zero_pi", "cos_mul_sin_integral_zero_pi",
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
    # Вендоренный порт openai/math (Apache-2.0, tev/L09_Port): сторонний код,
    # цитируется в статье одной ссылкой на мост (`mainclaim`), а не поимённо
    # по внутренним леммам. См. tev/L09_Port/README-ATTRIBUTION.md.
    if full_name.startswith("OAI."):
        return True
    if short_name in COMPILER_EXACT or short_name in TECH_HELPER_EXACT:
        return True
    if short_name.startswith(TECH_HELPER_PREFIXES):
        return True
    if short_name.endswith(TECH_HELPER_SUFFIXES):
        return True
    # Проекции полей внутренних структур: ...StructureName.fieldName (не корень модуля)
    parts = full_name.split(".")
    if len(parts) >= 5 and parts[-2][0].isupper():
        # Если предпоследний сегмент не совпадает с последним сегментом модуля, это проекция структуры
        return True
    return False


def strip_tex_comments(line: str) -> str:
    # Удаляем комментарий %, не трогая экранированный \%
    m = re.search(r"(?<!\\)%", line)
    return line[: m.start()] if m else line


TEV_EX_TAG_RE = re.compile(
    r"@tev:ex(?P<next>-next)?(?::(?P<payload>[0-9,\s/]+))?(?![-\w])"
)


def parse_tev_ex_tags(line: str):
    """Разбирает метки `@tev:ex` / `@tev:ex-next`.

    Возвращает `(all_now, fracs_now, all_next, fracs_next)`:
    - без полезной нагрузки метка относится ко всей строке (легаси);
    - с нагрузкой `@tev:ex: 119/36, 31/16` освобождаются только указанные
      дроби (в нормализованном абсолютном виде). `-next` переносит метку на
      следующую строку.
    """
    all_now = all_next = False
    now: set[str] = set()
    nxt: set[str] = set()
    for m in TEV_EX_TAG_RE.finditer(line):
        payload = (m.group("payload") or "").strip()
        fracs: set[str] = set()
        for tok in re.split(r"[,\s]+", payload):
            mm = re.fullmatch(r"(\d+)/(\d+)", tok)
            if mm:
                a, b = int(mm.group(1)), int(mm.group(2))
                if b > 0:
                    g = gcd(a, b)
                    if b // g > 1:
                        fracs.add(f"{a // g}/{b // g}")
        if m.group("next"):
            if payload:
                nxt |= fracs
            else:
                all_next = True
        else:
            if payload:
                now |= fracs
            else:
                all_now = True
    return all_now, now, all_next, nxt


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-Trust sync & audit between Lean 4 and LaTeX")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--rationals", default=None)
    parser.add_argument("--tex", default=None)
    args = parser.parse_args()

    manifest_path = Path(args.manifest) if args.manifest else resolve_path([
        "lean/build/lean_manifest.json",
        "build/lean_manifest.json",
    ])
    rationals_path = Path(args.rationals) if args.rationals else resolve_path([
        "lean/build/canonical_rationals.json",
        "build/canonical_rationals.json",
    ])
    tex_path = Path(args.tex) if args.tex else resolve_path([
        "dist/book_tree_latest.tex",
        "book_tree_latest.tex",
    ])

    print(f"Manifest : {manifest_path.resolve()}")
    print(f"Rationals: {rationals_path.resolve()}")
    print(f"TeX      : {tex_path.resolve()}\n")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rats_data = json.loads(rationals_path.read_text(encoding="utf-8"))
    tex_raw = tex_path.read_text(encoding="utf-8")
    tex_lines = tex_raw.splitlines()

    # ------------------------------------------------------------------
    # 1. Статус Lean-ядра
    # ------------------------------------------------------------------
    modules = {d["module"] for d in manifest["declarations"]}
    has_dim_si = any("DimensionalSI" in m for m in modules)
    sorry_cnt = manifest.get("sorry_theorems_count", 0)
    custom_ax = manifest.get("custom_axioms", [])
    extra_ax = manifest.get("extra_nonstandard_axioms", [])

    print(f"Модулей tev.*: {len(modules)} | DimensionalSI включён: {has_dim_si}")
    print(f"Sorry: {sorry_cnt} | Custom axioms: {len(custom_ax)} | Extra non-ZFC: {len(extra_ax)}")

    # ------------------------------------------------------------------
    # 2. Аудит дробей (с поддержкой тега % @tev:ex для формул КЭД)
    # ------------------------------------------------------------------
    canon_abs = {r["abs_frac"] for r in rats_data["rationals"]}
    # Тривиальные малые целые/половинные дроби при желании можно не требовать, но в ядре они уже есть
    tev_fracs = set()
    ex_fracs = set()
    in_bib = False
    prev_all = False
    prev_fracs: set[str] = set()

    for raw_line in tex_lines:
        if r"\begin{thebibliography}" in raw_line:
            in_bib = True
        if in_bib:
            continue

        all_now, fracs_now, all_next, fracs_next = parse_tev_ex_tags(raw_line)

        clean = strip_tex_comments(raw_line)
        # Пропускаем URL/DOI и метаданные путей
        if any(tok in clean for tok in (r"\href{", r"\url{", r"\leanpath{", r"\nolinkurl{")):
            continue

        for a, b in re.findall(r"\\d?frac\{(-?\d+)\}\{(\d+)\}", clean):
            ia, ib = abs(int(a)), int(b)
            if ib > 1:
                g = gcd(ia, ib)
                if ib // g > 1:
                    fr = f"{ia // g}/{ib // g}"
                    if all_now or fr in fracs_now or prev_all or fr in prev_fracs:
                        ex_fracs.add(fr)
                    else:
                        tev_fracs.add(fr)

        prev_all, prev_fracs = all_next, fracs_next

    missing_tev_fracs = sorted(tev_fracs - canon_abs)
    untagged_ex = sorted(ex_fracs - canon_abs)
    print(f"Дробей ТЭВ в TeX: {len(tev_fracs)} | Не найдены в Lean JSON ({len(missing_tev_fracs)}): {missing_tev_fracs}")
    if ex_fracs:
        print(f"Внешних бенчмарков (% @tev:ex): {sorted(ex_fracs)} (не в ядре: {untagged_ex})")

    # ------------------------------------------------------------------
    # 3. Сверка \leancite{...} и lean_manifest.json
    # ------------------------------------------------------------------
    all_decl_short = {d["short_name"] for d in manifest["declarations"]}
    cited = set(re.findall(r"\\leancite\{([^}]+)\}", tex_raw))
    stale_in_tex = sorted(cited - all_decl_short)

    uncited_physics = defaultdict(list)
    uncited_plumbing_cnt = 0

    for d in manifest["declarations"]:
        if d["kind"] != "theorem" or d["visibility"] != "public":
            continue
        sn = d["short_name"]
        fn = d["name"]
        if sn in cited:
            continue
        if is_plumbing_theorem(fn, sn):
            uncited_plumbing_cnt += 1
        else:
            uncited_physics[d["module"]].append(sn)

    total_uncited_phys = sum(len(v) for v in uncited_physics.values())
    print(f"В TeX процитировано (\\leancite): {len(cited)}")
    print(f"Несуществующие/устаревшие имена в TeX ({len(stale_in_tex)}): {stale_in_tex}")
    print(f"Отфильтровано служебных/проекционных лемм: {uncited_plumbing_cnt}")
    print(f"Содержательных теорем вне leanbox ({total_uncited_phys}):")
    for mod in sorted(uncited_physics):
        print(f"  [{mod}] ({len(uncited_physics[mod])}): {', '.join(uncited_physics[mod])}")

    # ------------------------------------------------------------------
    # 4. Стиль (запрещённые слова и {,} в числах) + Библиография
    # ------------------------------------------------------------------
    strog_hits = []
    comma_dec_hits = []
    for idx, raw_line in enumerate(tex_lines, start=1):
        clean = strip_tex_comments(raw_line)
        for m in re.finditer(r"\b[А-Яа-яЁё]*строг[А-Яа-яЁё]*\b", clean, flags=re.IGNORECASE):
            strog_hits.append((idx, m.group(0)))
        for m in re.finditer(r"\d\{,\}\d", clean):
            comma_dec_hits.append((idx, m.group(0)))

    cited_bib = set()
    for grp in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", tex_raw):
        for k in grp.split(","):
            k = k.strip()
            if k:
                cited_bib.add(k)
    defined_bib = set(re.findall(r"\\bibitem\{([^}]+)\}", tex_raw))

    missing_bib = sorted(cited_bib - defined_bib)
    unused_bib = sorted(defined_bib - cited_bib)

    print(f"\nГигиена стиля:")
    print(f"  Словоформы 'строг*' ({len(strog_hits)}): {strog_hits[:10]}")
    print(f"  Десятичные '{{,}}' ({len(comma_dec_hits)}): {comma_dec_hits[:10]}")
    print(f"  Библиография: \\cite={len(cited_bib)}, \\bibitem={len(defined_bib)} | "
          f"битые={missing_bib} | неиспользованные={unused_bib}")

    # Критические ошибки, блокирующие аудит
    has_err = (
        sorry_cnt > 0
        or len(custom_ax) > 0
        or len(extra_ax) > 0
        or len(stale_in_tex) > 0
        or len(missing_tev_fracs) > 0
        or len(strog_hits) > 0
        or len(comma_dec_hits) > 0
        or len(missing_bib) > 0
    )
    return 1 if has_err else 0


if __name__ == "__main__":
    sys.exit(main())
