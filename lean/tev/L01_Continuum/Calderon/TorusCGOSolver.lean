import Mathlib
import tev.L01_Continuum.Calderon.TorusCGOInvertibility

/-!
# Фаза C.4e: CGO-градиент и возмущённая задача Гельмгольца на торе

Продолжение `TorusCGOInvertibility`. Здесь построены:

* `cgoGradFun`, `cgoGradLin`, `cgoGradOp` — умножение на градиентный множитель
  `I k_i / p`, где `p = cgoSymbol τ`, и оценка нормы `cgoGradOp_norm_le : ‖·‖ ≤ 4`;
* `cgo_perturbed_helmholtz_exists_unique` — существование и единственность решения
  уравнения `r + T (Q r) = T rhs` при `‖Q‖ ≤ M` и `τ ≥ max 1 (2 M + 1)`, где
  `T = cgoInverseOp τ`, вместе с оценками `‖r‖ ≤ (2/τ) ‖rhs‖` и
  `‖cgoGradOp i (rhs - Q r)‖ ≤ 8 ‖rhs‖`.

Возмущённый оператор `1 + T ∘ Q` обратим, потому что `‖T ∘ Q‖ ≤ M / τ < 1`:
отображение `Φ r = T rhs - T (Q r)` является сжатием, и работает теорема
Банаха о неподвижной точке.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open scoped BigOperators ENNReal

-- ============================================================================
-- Градиентный множитель `I k_i / p`
-- ============================================================================

/-- Оценка градиентного множителя: `‖I k_i / p‖ ≤ 4`. -/
theorem norm_cgoGradSymbol_le (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (n : Z3) :
    ‖(Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n‖ ≤ 4 := by
  have hp : 0 < ‖cgoSymbol τ n‖ :=
    lt_of_lt_of_le (by linarith : (0 : ℝ) < τ) (cgoSymbol_norm_ge_tau τ hτ n)
  have hk : ‖Complex.I * (kVec n i : ℂ)‖ = |kVec n i| := by
    rw [norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs]
  have hki : |kVec n i| ≤ Real.sqrt (∑ j, kVec n j ^ 2) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt (by
      exact Finset.single_le_sum (fun j _ => sq_nonneg (kVec n j)) (Finset.mem_univ i))
  rw [norm_div, hk]
  calc |kVec n i| / ‖cgoSymbol τ n‖
      ≤ Real.sqrt (∑ j, kVec n j ^ 2) / ‖cgoSymbol τ n‖ := by gcongr
    _ ≤ (4 * ‖cgoSymbol τ n‖) / ‖cgoSymbol τ n‖ := by
        gcongr
        exact kVec_norm_le_four_cgoSymbol τ hτ n
    _ = 4 := mul_div_cancel_right₀ 4 (ne_of_gt hp)

/-- Умножение на градиентный множитель: `(cgoGradFun τ i f) n = (I k_i / p) f n`. -/
def cgoGradFun (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (f : H) : H :=
  ⟨fun n => (Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n * f n, by
    apply memℓp_two_of_summable
    have hf : Summable fun n => ‖f n‖ ^ 2 := summable_norm_sq_of_memℓp (lp.memℓp f)
    refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_)
      (hf.mul_left ((4 : ℝ) ^ 2))
    have hc : ‖(Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n‖ ≤ 4 :=
      norm_cgoGradSymbol_le τ hτ i n
    calc ‖(Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n * f n‖ ^ 2
        = ‖(Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n‖ ^ 2 * ‖f n‖ ^ 2 := by
          rw [norm_mul, mul_pow]
      _ ≤ 4 ^ 2 * ‖f n‖ ^ 2 := by gcongr
  ⟩

/-- Умножение на градиентный множитель как линейное отображение `H → H`. -/
def cgoGradLin (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) : H →ₗ[ℂ] H where
  toFun := cgoGradFun τ hτ i
  map_add' f g := by
    apply lp.ext
    funext n
    change (Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n * (f n + g n) =
      (Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n * f n +
        (Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n * g n
    ring
  map_smul' c f := by
    apply lp.ext
    funext n
    change (Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n * (c * f n) =
      c * ((Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n * f n)
    ring

/-- Оценка нормы умножения на градиентный множитель: не больше `4`. -/
theorem cgoGradFun_norm_le (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (f : H) :
    ‖cgoGradFun τ hτ i f‖ ≤ 4 * ‖f‖ := by
  have hp : 0 < ((2 : ℝ≥0∞)).toReal := by norm_num
  have h2 : ((2 : ℝ≥0∞)).toReal = 2 := by norm_num
  refine lp.norm_le_of_forall_sum_le (p := 2) (E := fun _ : Z3 => ℂ) (C := 4 * ‖f‖)
    hp (by positivity) ?_
  intro s
  simp only [h2, Real.rpow_two]
  calc ∑ n ∈ s, ‖(Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n * f n‖ ^ 2
      ≤ ∑ n ∈ s, (4 : ℝ) ^ 2 * ‖f n‖ ^ 2 := by
        refine Finset.sum_le_sum fun n _ => ?_
        have hc : ‖(Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n‖ ≤ 4 :=
          norm_cgoGradSymbol_le τ hτ i n
        calc ‖(Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n * f n‖ ^ 2
            = ‖(Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n‖ ^ 2 * ‖f n‖ ^ 2 := by
              rw [norm_mul, mul_pow]
          _ ≤ 4 ^ 2 * ‖f n‖ ^ 2 := by gcongr
    _ = 4 ^ 2 * ∑ n ∈ s, ‖f n‖ ^ 2 := by rw [Finset.mul_sum]
    _ ≤ 4 ^ 2 * ‖f‖ ^ 2 := by
        gcongr
        have h := lp.sum_rpow_le_norm_rpow hp f s
        simpa [h2, Real.rpow_two] using h
    _ = (4 * ‖f‖) ^ 2 := by ring

/-- Непрерывное линейное отображение «умножение на градиентный множитель». -/
def cgoGradOp (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) : H →L[ℂ] H :=
  (cgoGradLin τ hτ i).mkContinuous 4 fun f => cgoGradFun_norm_le τ hτ i f

/-- Действие `cgoGradOp` покомпонентно. -/
theorem cgoGradOp_apply (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (f : H) (n : Z3) :
    cgoGradOp τ hτ i f n = (Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n * f n := rfl

/-- Оценка нормы градиентного оператора: `‖cgoGradOp τ i f‖ ≤ 4 ‖f‖`. -/
theorem cgoGradOp_norm_le (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (f : H) :
    ‖cgoGradOp τ hτ i f‖ ≤ 4 * ‖f‖ :=
  cgoGradFun_norm_le τ hτ i f

-- ============================================================================
-- Возмущённая задача Гельмгольца
-- ============================================================================

/-- Существование и единственность решения уравнения `r + T (Q r) = T rhs`
при `‖Q‖ ≤ M` и `τ ≥ max 1 (2 M + 1)`, с оценками решения и его CGO-градиента. -/
theorem cgo_perturbed_helmholtz_exists_unique
    (Q : H →L[ℂ] H) (M τ : ℝ) (hM : 0 ≤ M) (hQ : ‖Q‖ ≤ M)
    (hτ : max 1 (2 * M + 1) ≤ τ) (rhs : H) :
    ∃! r : H, r + cgoInverseOp τ (le_trans (le_max_left _ _) hτ) (Q r)
        = cgoInverseOp τ (le_trans (le_max_left _ _) hτ) rhs ∧
      ‖r‖ ≤ (2 / τ) * ‖rhs‖ ∧
      ∀ i : Fin 3, ‖cgoGradOp τ (le_trans (le_max_left _ _) hτ) i (rhs - Q r)‖ ≤ 8 * ‖rhs‖ := by
  have hτ1 : 1 ≤ τ := le_trans (le_max_left _ _) hτ
  have hτ0 : 0 < τ := by linarith
  have h2M : 2 * M + 1 ≤ τ := le_trans (le_max_right _ _) hτ
  have hMτ_nonneg : 0 ≤ M / τ := div_nonneg hM (by linarith)
  have hMτ_lt_one : M / τ < 1 := by
    rw [div_lt_iff₀ hτ0]
    nlinarith
  have hMτ_le_half : M / τ ≤ 1 / 2 := by
    rw [div_le_iff₀ hτ0]
    nlinarith
  -- Сжатие `Φ r = T rhs - T (Q r)` с константой `M / τ`.
  have hlip : LipschitzWith ⟨M / τ, hMτ_nonneg⟩
      (fun r : H => cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q r)) := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    have hQxy : Q (x - y) = Q x - Q y := map_sub Q x y
    have hTsub : cgoInverseOp τ hτ1 (Q x - Q y) =
        cgoInverseOp τ hτ1 (Q x) - cgoInverseOp τ hτ1 (Q y) := map_sub _ _ _
    have hsub : (cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q x)) -
        (cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q y))
        = -(cgoInverseOp τ hτ1 (Q (x - y))) := by
      calc (cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q x)) -
            (cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q y))
          = cgoInverseOp τ hτ1 (Q y) - cgoInverseOp τ hτ1 (Q x) := sub_sub_sub_cancel_left _ _ _
        _ = -(cgoInverseOp τ hτ1 (Q x) - cgoInverseOp τ hτ1 (Q y)) := (neg_sub _ _).symm
        _ = -(cgoInverseOp τ hτ1 (Q x - Q y)) := by rw [hTsub]
        _ = -(cgoInverseOp τ hτ1 (Q (x - y))) := by rw [hQxy]
    calc dist (cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q x))
          (cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q y))
        = ‖(cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q x)) -
            (cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q y))‖ := dist_eq_norm _ _
      _ = ‖cgoInverseOp τ hτ1 (Q (x - y))‖ := by rw [hsub, norm_neg]
      _ ≤ τ⁻¹ * ‖Q (x - y)‖ := cgoInverseOp_norm_le τ hτ1 (Q (x - y))
      _ ≤ τ⁻¹ * (M * ‖x - y‖) := by
          gcongr
          calc ‖Q (x - y)‖ ≤ ‖Q‖ * ‖x - y‖ := Q.le_opNorm _
            _ ≤ M * ‖x - y‖ := mul_le_mul_of_nonneg_right hQ (norm_nonneg _)
      _ = ((⟨M / τ, hMτ_nonneg⟩ : NNReal) : ℝ) * dist x y := by
          rw [dist_eq_norm]
          change τ⁻¹ * (M * ‖x - y‖) = (M / τ) * ‖x - y‖
          ring
  have hK_lt : (⟨M / τ, hMτ_nonneg⟩ : NNReal) < 1 := by
    refine NNReal.coe_lt_coe.mp ?_
    change (M / τ : ℝ) < (1 : ℝ)
    exact hMτ_lt_one
  have hct : ContractingWith ⟨M / τ, hMτ_nonneg⟩
      (fun r : H => cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q r)) :=
    ⟨hK_lt, hlip⟩
  obtain ⟨r, hrfix, -⟩ := hct.exists_fixedPoint (0 : H) (edist_ne_top _ _)
  have hfix : cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q r) = r := by
    have h := hrfix.eq
    change cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q r) = r at h
    exact h
  have hr_eq : r = cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q r) := hfix.symm
  have heq : r + cgoInverseOp τ hτ1 (Q r) = cgoInverseOp τ hτ1 rhs :=
    eq_sub_iff_add_eq.mp hr_eq
  have hnorm : ‖r‖ ≤ (2 / τ) * ‖rhs‖ := by
    have h1 : ‖r‖ ≤ τ⁻¹ * ‖rhs‖ + (M / τ) * ‖r‖ := by
      calc ‖r‖ = ‖cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q r)‖ := congrArg norm hr_eq
        _ ≤ ‖cgoInverseOp τ hτ1 rhs‖ + ‖cgoInverseOp τ hτ1 (Q r)‖ := norm_sub_le _ _
        _ ≤ τ⁻¹ * ‖rhs‖ + τ⁻¹ * ‖Q r‖ := by
            gcongr
            · exact cgoInverseOp_norm_le τ hτ1 rhs
            · exact cgoInverseOp_norm_le τ hτ1 (Q r)
        _ ≤ τ⁻¹ * ‖rhs‖ + τ⁻¹ * (M * ‖r‖) := by
            gcongr
            calc ‖Q r‖ ≤ ‖Q‖ * ‖r‖ := Q.le_opNorm r
              _ ≤ M * ‖r‖ := mul_le_mul_of_nonneg_right hQ (norm_nonneg _)
        _ = τ⁻¹ * ‖rhs‖ + (M / τ) * ‖r‖ := by ring
    have hbase : (1 - M / τ) * ‖r‖ ≤ τ⁻¹ * ‖rhs‖ := by linarith
    have hhalf : (1 / 2 : ℝ) ≤ 1 - M / τ := by linarith
    have h2 : (1 / 2 : ℝ) * ‖r‖ ≤ τ⁻¹ * ‖rhs‖ := by
      calc (1 / 2 : ℝ) * ‖r‖ ≤ (1 - M / τ) * ‖r‖ := by gcongr
        _ ≤ τ⁻¹ * ‖rhs‖ := hbase
    have h3 : ‖r‖ ≤ 2 * (τ⁻¹ * ‖rhs‖) := by linarith
    calc ‖r‖ ≤ 2 * (τ⁻¹ * ‖rhs‖) := h3
      _ = (2 / τ) * ‖rhs‖ := by rw [inv_eq_one_div]; ring
  have hgrad : ∀ i : Fin 3,
      ‖cgoGradOp τ hτ1 i (rhs - Q r)‖ ≤ 8 * ‖rhs‖ := by
    intro i
    have hQr : ‖Q r‖ ≤ M * ‖r‖ :=
      (Q.le_opNorm r).trans (mul_le_mul_of_nonneg_right hQ (norm_nonneg _))
    have hMtr : M * ((2 / τ) * ‖rhs‖) ≤ ‖rhs‖ := by
      have hle : M * (2 / τ) ≤ 1 := by
        have h2 : 2 * M / τ ≤ 1 := by
          rw [div_le_iff₀ hτ0]
          nlinarith
        calc M * (2 / τ) = 2 * M / τ := by ring
          _ ≤ 1 := h2
      calc M * ((2 / τ) * ‖rhs‖) = (M * (2 / τ)) * ‖rhs‖ := by ring
        _ ≤ 1 * ‖rhs‖ := mul_le_mul_of_nonneg_right hle (norm_nonneg _)
        _ = ‖rhs‖ := one_mul _
    calc ‖cgoGradOp τ hτ1 i (rhs - Q r)‖ ≤ 4 * ‖rhs - Q r‖ := cgoGradOp_norm_le τ hτ1 i _
      _ ≤ 4 * (‖rhs‖ + ‖Q r‖) := by gcongr; exact norm_sub_le _ _
      _ ≤ 4 * (‖rhs‖ + M * ‖r‖) := by gcongr
      _ ≤ 4 * (‖rhs‖ + M * ((2 / τ) * ‖rhs‖)) := by gcongr
      _ ≤ 8 * ‖rhs‖ := by nlinarith [hMtr, norm_nonneg rhs]
  refine ⟨r, ⟨heq, hnorm, hgrad⟩, fun r' hr' => ?_⟩
  have hfix' : Function.IsFixedPt
      (fun r : H => cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q r)) r' := by
    show cgoInverseOp τ hτ1 rhs - cgoInverseOp τ hτ1 (Q r') = r'
    exact (eq_sub_iff_add_eq.mpr hr'.1).symm
  exact hct.fixedPoint_unique' hfix' hrfix

end

end Tev.L01.Continuum.Calderon
