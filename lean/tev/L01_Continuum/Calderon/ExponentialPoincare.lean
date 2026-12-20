import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.DivergenceKorn

/-!
# Экспоненциальное неравенство Пуанкаре

Для гладкого финитного поля `φ : X → V` и `c > 0` доказывается взвешенное
неравенство Пуанкаре

`∫ y, exp (-2 c y₀) ‖φ y‖² ≤ c⁻² ∫ y, exp (-2 c y₀) ‖∂₀φ y‖²`.

Доказательство повторяет приём из `PoincareFriedrichs.lean`: к полю
`w y = (exp (-2 c y₀) ‖φ y‖²) e₀` применяется `integral_div_eq_zero`
(интегрирование по частям). Получается `2 c A = 2 B`, где
`A = ∫ exp ‖φ‖²`, `B = ∫ exp ⟪φ, ∂₀φ⟫`, а `C = ∫ exp ‖∂₀φ‖²`.
Неравенство Коши–Буняковского для интеграла даёт `B² ≤ A C`, откуда
`c² A ≤ C`, то есть `A ≤ c⁻² C`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.setOption false
set_option maxHeartbeats 1000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology

private lemma coordVector_apply_self (i : Fin 3) : coordVector i i = 1 := by
  simp [coordVector]

private lemma coordVector_apply_of_ne {i j : Fin 3} (h : j ≠ i) : coordVector i j = 0 := by
  simp [coordVector, h]

/-- Направленная производная веса `y ↦ exp (-2 c y₀)` по `e₀`. -/
private lemma fderiv_exp_weight_apply (c : ℝ) (x : X) :
    fderiv ℝ (fun y : X => Real.exp (-2 * c * y 0)) x (coordVector 0)
      = -2 * c * Real.exp (-2 * c * x 0) := by
  have hproj : HasFDerivAt (fun y : X => y 0)
      (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0) x :=
    (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0).hasFDerivAt
  have hL : HasFDerivAt (fun y : X => -2 * c * y 0)
      ((-2 * c) • (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0)) x :=
    hproj.const_mul (-2 * c)
  have hρ : HasFDerivAt (fun y : X => Real.exp (-2 * c * y 0))
      (Real.exp (-2 * c * x 0) •
        ((-2 * c) • (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0))) x := hL.exp
  rw [hρ.fderiv]
  simp only [smul_apply, smul_eq_mul, PiLp.proj_apply, coordVector_apply_self, mul_one]
  ring

/-- Направленная производная `‖φ‖²` по `e₀` равна `2 ⟪φ, ∂₀φ⟫`. -/
private lemma fderiv_norm_sq_apply_coord (φ : X → V) (hφ : ContDiff ℝ (⊤ : ℕ∞) φ) (x : X) :
    fderiv ℝ (fun y => ‖φ y‖ ^ 2) x (coordVector 0)
      = 2 * inner ℝ (φ x) (coordDeriv φ 0 x) := by
  have hd : HasFDerivAt φ (fderiv ℝ φ x) x :=
    ((hφ.differentiable (by simp)).differentiableAt).hasFDerivAt
  have h := hd.norm_sq
  rw [h.fderiv]
  simp only [smul_apply, ContinuousLinearMap.comp_apply, innerSL_apply_apply, coordDeriv]
  ring

/-- Векторное экспоненциальное неравенство Пуанкаре для гладкого финитного
поля: `∫ exp (-2 c y₀) ‖φ‖² ≤ c⁻² ∫ exp (-2 c y₀) ‖∂₀φ‖²` при `c > 0`. -/
theorem exponential_poincare_halfspace
    (φ : X → V) (c : ℝ) (hc : 0 < c)
    (hφ : ContDiff ℝ (⊤ : ℕ∞) φ) (hφc : HasCompactSupport φ) :
    ∫ y, Real.exp (-2 * c * y 0) * ‖φ y‖ ^ 2 ≤
      (1 / c ^ 2) * ∫ y, Real.exp (-2 * c * y 0) * ‖coordDeriv φ 0 y‖ ^ 2 := by
  classical
  set ρ : X → ℝ := fun y => Real.exp (-2 * c * y 0) with hρdef
  set ψ : X → V := coordDeriv φ 0 with hψdef
  set A : ℝ := ∫ y, ρ y * ‖φ y‖ ^ 2 with hAdef
  set B : ℝ := ∫ y, ρ y * inner ℝ (φ y) (ψ y) with hBdef
  set C : ℝ := ∫ y, ρ y * ‖ψ y‖ ^ 2 with hCdef
  have hρ_cont : ContDiff ℝ (⊤ : ℕ∞) ρ := by
    rw [hρdef]
    exact ContDiff.exp (contDiff_const.mul
      (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0).contDiff)
  have hρ_nonneg : ∀ y, 0 ≤ ρ y := fun y => by
    rw [hρdef]; exact Real.exp_nonneg _
  have hρ_cont_c : Continuous ρ := hρ_cont.continuous
  have hψ_cont : ContDiff ℝ (⊤ : ℕ∞) ψ := by
    rw [hψdef]
    exact (hφ.fderiv_right (m := (⊤ : ℕ∞)) le_rfl).clm_apply contDiff_const
  have hψ_supp : Function.support ψ ⊆ tsupport φ := by
    intro y hy
    by_contra hmem
    apply hy
    rw [hψdef]
    exact coordDeriv_eq_zero_of_not_mem_tsupport hmem 0
  -- поле `w`
  set w : X → X := fun y => (ρ y * ‖φ y‖ ^ 2) • coordVector 0 with hwdef
  have hw_cont : ContDiff ℝ (⊤ : ℕ∞) w := by
    rw [hwdef]
    exact (hρ_cont.mul (hφ.norm_sq ℝ)).smul contDiff_const
  have hw_cs : HasCompactSupport w := by
    apply hφc.mono
    intro y hy
    simp only [Function.mem_support, ne_eq] at hy ⊢
    rw [hwdef] at hy
    intro hφ0
    apply hy
    simp [hφ0]
  have h0 := integral_div_eq_zero w hw_cont hw_cs
  -- поточечное вычисление дивергенции `w`
  have hpoint : ∀ x : X,
      (∑ i : Fin 3, fderiv ℝ (fun y => w y i) x (coordVector i))
        = (-2 * c) * (ρ x * ‖φ x‖ ^ 2) + 2 * (ρ x * inner ℝ (φ x) (ψ x)) := by
    intro x
    have hzero : ∀ i : Fin 3, i ≠ 0 →
        fderiv ℝ (fun y => w y i) x (coordVector i) = 0 := by
      intro i hi
      have hfun : (fun y => w y i) = fun _ => (0 : ℝ) := by
        funext y
        rw [hwdef]
        simp only [PiLp.smul_apply, smul_eq_mul]
        rw [coordVector_apply_of_ne hi, mul_zero]
      rw [hfun]
      simp
    have hsingle : (∑ i : Fin 3, fderiv ℝ (fun y => w y i) x (coordVector i))
        = fderiv ℝ (fun y => w y 0) x (coordVector 0) := by
      apply Finset.sum_eq_single 0
      · intro i _ hi
        exact hzero i hi
      · intro h
        exact absurd (Finset.mem_univ 0) h
    rw [hsingle]
    have hfun0 : (fun y => w y 0) = fun y => ρ y * ‖φ y‖ ^ 2 := by
      funext y
      rw [hwdef]
      simp only [PiLp.smul_apply, smul_eq_mul]
      rw [coordVector_apply_self, mul_one]
    rw [hfun0]
    have hρ_diff : DifferentiableAt ℝ ρ x := (hρ_cont.differentiable (by simp)).differentiableAt
    have hn_diff : DifferentiableAt ℝ (fun y => ‖φ y‖ ^ 2) x :=
      ((hφ.norm_sq ℝ).differentiable (by simp)).differentiableAt
    rw [fderiv_fun_mul hρ_diff hn_diff]
    simp only [add_apply, smul_apply, smul_eq_mul]
    rw [hρdef, hψdef, fderiv_exp_weight_apply c x, fderiv_norm_sq_apply_coord φ hφ x]
    ring
  -- интегрируемость слагаемых
  have hA_int : Integrable (fun y => ρ y * ‖φ y‖ ^ 2) := by
    apply Continuous.integrable_of_hasCompactSupport
    · exact hρ_cont_c.mul (hφ.continuous.norm.pow 2)
    · apply hφc.mono
      intro y hy
      simp only [Function.mem_support, ne_eq] at hy ⊢
      intro h0
      apply hy
      simp [h0]
  have hB_int : Integrable (fun y => ρ y * inner ℝ (φ y) (ψ y)) := by
    apply Continuous.integrable_of_hasCompactSupport
    · exact hρ_cont_c.mul (hφ.continuous.inner hψ_cont.continuous)
    · apply hφc.mono'
      intro y hy
      by_contra hmem
      apply hy
      rw [hψdef]
      simp [image_eq_zero_of_notMem_tsupport hmem, coordDeriv_eq_zero_of_not_mem_tsupport hmem 0]
  have hC_int : Integrable (fun y => ρ y * ‖ψ y‖ ^ 2) := by
    apply Continuous.integrable_of_hasCompactSupport
    · exact hρ_cont_c.mul (hψ_cont.continuous.norm.pow 2)
    · apply hφc.mono'
      intro y hy
      apply hψ_supp
      intro h0
      apply hy
      simp [h0]
  -- интегрирование поточечного тождества
  have h1 : ∫ x, ((-2 * c) * (ρ x * ‖φ x‖ ^ 2) + 2 * (ρ x * inner ℝ (φ x) (ψ x))) = 0 := by
    rw [← h0, funext hpoint]
  have h2 : ∫ x, ((-2 * c) * (ρ x * ‖φ x‖ ^ 2) + 2 * (ρ x * inner ℝ (φ x) (ψ x)))
      = (-2 * c) * A + 2 * B := by
    rw [integral_add (hA_int.const_mul _) (hB_int.const_mul _)]
    rw [integral_const_mul, integral_const_mul]
  have hcA : c * A = B := by linarith [h1, h2]
  -- неотрицательность
  have hA_nonneg : 0 ≤ A := by
    rw [hAdef]
    exact integral_nonneg fun y => mul_nonneg (hρ_nonneg y) (sq_nonneg _)
  have hC_nonneg : 0 ≤ C := by
    rw [hCdef]
    exact integral_nonneg fun y => mul_nonneg (hρ_nonneg y) (sq_nonneg _)
  have hB_nonneg : 0 ≤ B := by
    rw [← hcA]
    exact mul_nonneg hc.le hA_nonneg
  -- неравенство Коши–Буняковского в интегральной форме
  have hB_sq : B ^ 2 ≤ A * C := by
    set f : X → ℝ := fun y => Real.sqrt (ρ y) * ‖φ y‖ with hfdef
    set g : X → ℝ := fun y => Real.sqrt (ρ y) * ‖ψ y‖ with hgdef
    have hf_cont : Continuous f := by
      rw [hfdef]
      exact (Real.continuous_sqrt.comp hρ_cont_c).mul hφ.continuous.norm
    have hg_cont : Continuous g := by
      rw [hgdef]
      exact (Real.continuous_sqrt.comp hρ_cont_c).mul hψ_cont.continuous.norm
    have hf_cs : HasCompactSupport f := by
      apply hφc.mono
      intro y hy
      simp only [Function.mem_support, ne_eq] at hy ⊢
      rw [hfdef] at hy
      intro h0
      apply hy
      simp [h0]
    have hg_cs : HasCompactSupport g := by
      apply hφc.mono'
      intro y hy
      apply hψ_supp
      rw [hgdef] at hy
      intro h0
      apply hy
      simp [h0]
    have hf_mem : MemLp f 2 volume := hf_cont.memLp_of_hasCompactSupport hf_cs
    have hg_mem : MemLp g 2 volume := hg_cont.memLp_of_hasCompactSupport hg_cs
    have hpq : (2 : ℝ).HolderConjugate 2 :=
      Real.holderConjugate_iff.mpr ⟨by norm_num, by norm_num⟩
    have hf_nn : 0 ≤ᵐ[volume] f :=
      Eventually.of_forall fun y => mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)
    have hg_nn : 0 ≤ᵐ[volume] g :=
      Eventually.of_forall fun y => mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)
    have hholder := integral_mul_le_Lp_mul_Lq_of_nonneg hpq hf_nn hg_nn hf_mem hg_mem
    simp only [Real.rpow_two] at hholder
    have hf2 : ∫ y, f y ^ 2 = A := by
      rw [hAdef]
      apply integral_congr_ae
      filter_upwards with y
      rw [hfdef]
      simp only
      rw [mul_pow, Real.sq_sqrt (hρ_nonneg y)]
    have hg2 : ∫ y, g y ^ 2 = C := by
      rw [hCdef]
      apply integral_congr_ae
      filter_upwards with y
      rw [hgdef]
      simp only
      rw [mul_pow, Real.sq_sqrt (hρ_nonneg y)]
    have hfg : ∫ y, f y * g y = ∫ y, ρ y * (‖φ y‖ * ‖ψ y‖) := by
      apply integral_congr_ae
      filter_upwards with y
      rw [hfdef, hgdef]
      simp only
      rw [mul_mul_mul_comm, Real.mul_self_sqrt (hρ_nonneg y)]
    have hI_int : Integrable (fun y => ρ y * (‖φ y‖ * ‖ψ y‖)) := by
      apply Continuous.integrable_of_hasCompactSupport
      · exact hρ_cont_c.mul (hφ.continuous.norm.mul hψ_cont.continuous.norm)
      · apply hφc.mono'
        intro y hy
        by_contra hmem
        apply hy
        rw [hψdef]
        simp [image_eq_zero_of_notMem_tsupport hmem, coordDeriv_eq_zero_of_not_mem_tsupport hmem 0]
    have hB_le : B ≤ ∫ y, ρ y * (‖φ y‖ * ‖ψ y‖) := by
      rw [hBdef]
      apply integral_mono_ae hB_int hI_int
      filter_upwards with y
      exact mul_le_mul_of_nonneg_left (real_inner_le_norm _ _) (hρ_nonneg y)
    have hB_le_sqrt : B ≤ Real.sqrt A * Real.sqrt C := by
      have h1 : A ^ (1 / 2 : ℝ) = Real.sqrt A := by rw [← Real.sqrt_eq_rpow]
      have h2 : C ^ (1 / 2 : ℝ) = Real.sqrt C := by rw [← Real.sqrt_eq_rpow]
      calc B ≤ ∫ y, ρ y * (‖φ y‖ * ‖ψ y‖) := hB_le
        _ = ∫ y, f y * g y := hfg.symm
        _ ≤ (∫ a, f a ^ 2) ^ (1 / 2 : ℝ) * (∫ a, g a ^ 2) ^ (1 / 2 : ℝ) := hholder
        _ = Real.sqrt A * Real.sqrt C := by simp only [hf2, hg2, h1, h2]
    calc B ^ 2 ≤ (Real.sqrt A * Real.sqrt C) ^ 2 := pow_le_pow_left₀ hB_nonneg hB_le_sqrt 2
      _ = A * C := by rw [mul_pow, Real.sq_sqrt hA_nonneg, Real.sq_sqrt hC_nonneg]
  -- основная арифметика
  have hmain : A ≤ (1 / c ^ 2) * C := by
    by_cases hA0 : A = 0
    · rw [hA0]
      exact mul_nonneg (by positivity) hC_nonneg
    · have hApos : 0 < A := lt_of_le_of_ne hA_nonneg (Ne.symm hA0)
      have hc2A : c ^ 2 * A ≤ C := by
        have hmul : A * (c ^ 2 * A) ≤ A * C := by nlinarith [hB_sq, hcA]
        exact (mul_le_mul_iff_right₀ hApos).mp hmul
      have hc2pos : 0 < c ^ 2 := by positivity
      rw [show (1 / c ^ 2) * C = C / c ^ 2 by ring]
      exact (le_div_iff₀ hc2pos).mpr (by rw [mul_comm]; exact hc2A)
  have hAeq : A = ∫ y, Real.exp (-2 * c * y 0) * ‖φ y‖ ^ 2 := by rw [hAdef, hρdef]
  have hCeq : C = ∫ y, Real.exp (-2 * c * y 0) * ‖coordDeriv φ 0 y‖ ^ 2 := by
    rw [hCdef, hψdef, hρdef]
  simpa only [hAeq, hCeq] using hmain

end

end Tev.L01.Continuum.Calderon
