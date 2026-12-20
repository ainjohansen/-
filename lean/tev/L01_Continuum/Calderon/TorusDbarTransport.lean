import Mathlib
import tev.L01_Continuum.Calderon.TorusCGOInvertibility
import tev.L01_Continuum.Calderon.TorusFourierBridge

/-!
# Фаза C.4d-1: обращение оператора переноса `∂₀ + i ∂₁` на торе

Антипериодическая решётка `Z3` из `TorusCGOInvertibility.lean` даёт равномерно
отделённый от нуля символ оператора Коши — Римана `∂₀ + i ∂₁`:

`d(n) = i (k₀(n) + i k₁(n)) = -n₁ + i (n₀ + 1/2)`,

поскольку `|2 n₀ + 1| ≥ 1` для целого `n₀`. Поэтому обратный оператор строится
почленно на весовом пространстве `WeightedSummable` из `TorusFourierBridge.lean`.

Построены:

* `dbarSymbol` и оценки `dbarSymbol_norm_ge_half`, `dbarSymbol_ne_zero`,
  `dbarSymbol_inv_norm_le_two`;
* `dbarInverseCoeff` и устойчивость весового пространства
  `weightedSummable_dbarInverse`;
* поточечное уравнение переноса `dbar_evalCGOSeries_eq` и его CGO-форма
  `zeta_grad_evalCGOSeries_eq`;
* экспоненциальный интегрирующий множитель: `transport_exp_multiplier_eq` и
  нормированная версия `transport_exp_multiplier_scaled`.

Никаких `sorry` и пользовательских аксиом: всё выводится из Mathlib и ядра.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.haveILetI false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set
open Tev.L01.ElasticityBoundary
open scoped BigOperators ENNReal

-- ============================================================================
-- Символ оператора Коши — Римана `∂₀ + i ∂₁` на решётке `Z3`
-- ============================================================================

/-- Символ оператора Коши — Римана `∂₀ + i ∂₁` на решётке `Z3`:
`d(n) = i (k₀ + i k₁) = -n₁ + i (n₀ + 1/2)`. -/
def dbarSymbol (n : Z3) : ℂ :=
  Complex.I * ((kVec n 0 : ℂ) + Complex.I * (kVec n 1 : ℂ))

/-- Вещественная часть символа: `Re d(n) = -k₁(n)`. -/
theorem dbarSymbol_re (n : Z3) : (dbarSymbol n).re = - kVec n 1 := by
  simp [dbarSymbol]

/-- Мнимая часть символа: `Im d(n) = k₀(n) = n₀ + 1/2`. -/
theorem dbarSymbol_im (n : Z3) : (dbarSymbol n).im = kVec n 0 := by
  simp [dbarSymbol]

/-- Модуль символа не меньше `1/2` для всех `n : Z3`. -/
theorem dbarSymbol_norm_ge_half (n : Z3) : (1 / 2 : ℝ) ≤ ‖dbarSymbol n‖ := by
  have him : |(dbarSymbol n).im| ≤ ‖dbarSymbol n‖ := Complex.abs_im_le_norm _
  have hval : |(dbarSymbol n).im| = |((2 * n.1 + 1 : ℤ) : ℝ)| / 2 := by
    rw [dbarSymbol_im, kVec_zero]
    have hcast : (n.1 : ℝ) + 1 / 2 = ((2 * n.1 + 1 : ℤ) : ℝ) / 2 := by
      push_cast
      ring
    rw [hcast, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  have hone : (1 : ℝ) ≤ |((2 * n.1 + 1 : ℤ) : ℝ)| := one_le_abs_two_mul_add_one n
  linarith

/-- Символ не обращается в нуль ни в одной точке решётки. -/
theorem dbarSymbol_ne_zero (n : Z3) : dbarSymbol n ≠ 0 := by
  intro h
  have hge := dbarSymbol_norm_ge_half n
  rw [h, norm_zero] at hge
  linarith

/-- Модуль обратного символа не больше двух. -/
theorem dbarSymbol_inv_norm_le_two (n : Z3) : ‖(dbarSymbol n)⁻¹‖ ≤ 2 := by
  rw [norm_inv]
  have h0 : (0 : ℝ) < ‖dbarSymbol n‖ :=
    lt_of_lt_of_le (by norm_num) (dbarSymbol_norm_ge_half n)
  calc ‖dbarSymbol n‖⁻¹ ≤ (1 / 2 : ℝ)⁻¹ :=
        (inv_le_inv₀ h0 (by norm_num)).mpr (dbarSymbol_norm_ge_half n)
    _ = 2 := by norm_num

-- ============================================================================
-- Обратный оператор на весовом пространстве
-- ============================================================================

/-- Коэффициенты обратного оператора: деление на символ. -/
def dbarInverseCoeff (c : Z3 → ℂ) (n : Z3) : ℂ := (dbarSymbol n)⁻¹ * c n

/-- Умножение на константу сохраняет весовое пространство. -/
theorem weightedSummable_const_mul {c : Z3 → ℂ} (hc : WeightedSummable c) (a : ℂ) :
    WeightedSummable fun n => a * c n := by
  unfold WeightedSummable at hc ⊢
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) (hc.mul_left ‖a‖)
  have h : (1 + kSq n) ^ 2 * ‖a * c n‖ = ‖a‖ * ((1 + kSq n) ^ 2 * ‖c n‖) := by
    rw [norm_mul]
    ring
  exact le_of_eq h

/-- Деление на символ сохраняет весовое пространство. -/
theorem weightedSummable_dbarInverse {c : Z3 → ℂ} (hc : WeightedSummable c) :
    WeightedSummable (dbarInverseCoeff c) := by
  unfold WeightedSummable at hc ⊢
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) (hc.mul_left 2)
  calc (1 + kSq n) ^ 2 * ‖dbarInverseCoeff c n‖
      = (1 + kSq n) ^ 2 * (‖(dbarSymbol n)⁻¹‖ * ‖c n‖) := by
        rw [dbarInverseCoeff, norm_mul]
    _ ≤ (1 + kSq n) ^ 2 * (2 * ‖c n‖) := by
        gcongr
        exact dbarSymbol_inv_norm_le_two n
    _ = 2 * ((1 + kSq n) ^ 2 * ‖c n‖) := by ring

-- ============================================================================
-- Поточечное уравнение переноса
-- ============================================================================

/-- Слагаемые с одной координатой символа суммируемы. -/
theorem summable_dbar_term {c : Z3 → ℂ} (hc : WeightedSummable c) (i : Fin 3) (x : X) :
    Summable fun n => c n * cgoWave n x * Complex.I * (kVec n i : ℂ) := by
  refine Summable.of_norm_bounded (summable_norm_dWave hc) fun n => ?_
  rw [norm_mul, norm_mul, norm_mul, norm_cgoWave, mul_one, Complex.norm_I, mul_one,
    Complex.norm_real, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left
    ((abs_kVec_le_one_add_kSq n i).trans (by linarith [one_le_one_add_kSq n]))
    (norm_nonneg _)

/-- Уравнение переноса: `(∂₀ + i ∂₁) ψ = f`, где `ψ = ∑ d(n)⁻¹ f(n) exp (i k·x)`. -/
theorem dbar_evalCGOSeries_eq {c : Z3 → ℂ} (hc : WeightedSummable c) (x : X) :
    fderiv ℝ (evalCGOSeries (dbarInverseCoeff c)) x (coordVector 0)
        + Complex.I * fderiv ℝ (evalCGOSeries (dbarInverseCoeff c)) x (coordVector 1)
      = evalCGOSeries c x := by
  have hd : WeightedSummable (dbarInverseCoeff c) := weightedSummable_dbarInverse hc
  have h0 := partialC_evalCGOSeries hd 0 x
  have h1 := partialC_evalCGOSeries hd 1 x
  simp only [partialC] at h0 h1
  have s0 : Summable fun n =>
      dbarInverseCoeff c n * cgoWave n x * Complex.I * (kVec n 0 : ℂ) :=
    summable_dbar_term hd 0 x
  have s1 : Summable fun n =>
      dbarInverseCoeff c n * cgoWave n x * Complex.I * (kVec n 1 : ℂ) :=
    summable_dbar_term hd 1 x
  rw [h0, h1]
  rw [← tsum_mul_left]
  rw [← Summable.tsum_add s0 (s1.mul_left Complex.I)]
  rw [evalCGOSeries]
  refine tsum_congr fun n => ?_
  have hD : dbarSymbol n ≠ 0 := dbarSymbol_ne_zero n
  have hsym : dbarSymbol n
      = Complex.I * ((kVec n 0 : ℂ) + Complex.I * (kVec n 1 : ℂ)) := rfl
  simp only [dbarInverseCoeff]
  calc (dbarSymbol n)⁻¹ * c n * cgoWave n x * Complex.I * (kVec n 0 : ℂ)
        + Complex.I * ((dbarSymbol n)⁻¹ * c n * cgoWave n x * Complex.I * (kVec n 1 : ℂ))
      = ((dbarSymbol n)⁻¹ * dbarSymbol n) * (c n * cgoWave n x) := by
        rw [hsym]
        ring
    _ = c n * cgoWave n x := by rw [inv_mul_cancel₀ hD, one_mul]

/-- CGO-форма уравнения переноса: `∑ ζⱼ ∂ⱼ ψ = τ f`. -/
theorem zeta_grad_evalCGOSeries_eq {c : Z3 → ℂ} (hc : WeightedSummable c) (τ : ℝ) (x : X) :
    ∑ j : Fin 3, zetaCGO τ j * partialC j (evalCGOSeries (dbarInverseCoeff c)) x
      = (τ : ℂ) * evalCGOSeries c x := by
  have hd : WeightedSummable (dbarInverseCoeff c) := weightedSummable_dbarInverse hc
  have h1 : ∀ j : Fin 3,
      zetaCGO τ j * partialC j (evalCGOSeries (dbarInverseCoeff c)) x
        = ∑' n, zetaCGO τ j *
            (dbarInverseCoeff c n * cgoWave n x * Complex.I * (kVec n j : ℂ)) := by
    intro j
    rw [partialC_evalCGOSeries hd j x, tsum_mul_left]
  simp only [h1]
  rw [← Summable.tsum_finsetSum
    (fun j _ => (summable_dbar_term hd j x).mul_left (zetaCGO τ j))]
  rw [evalCGOSeries, ← tsum_mul_left]
  refine tsum_congr fun n => ?_
  have hD : dbarSymbol n ≠ 0 := dbarSymbol_ne_zero n
  have hsym : dbarSymbol n
      = Complex.I * ((kVec n 0 : ℂ) + Complex.I * (kVec n 1 : ℂ)) := rfl
  have hsum : ∑ j : Fin 3, zetaCGO τ j * (kVec n j : ℂ)
      = (τ : ℂ) * ((kVec n 0 : ℂ) + Complex.I * (kVec n 1 : ℂ)) := by
    rw [Fin.sum_univ_three]
    simp only [zetaCGO_zero, zetaCGO_one, zetaCGO_two, zero_mul, add_zero]
    ring
  calc ∑ j : Fin 3,
        zetaCGO τ j * (dbarInverseCoeff c n * cgoWave n x * Complex.I * (kVec n j : ℂ))
      = dbarInverseCoeff c n * cgoWave n x * Complex.I *
          ∑ j : Fin 3, zetaCGO τ j * (kVec n j : ℂ) := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
    _ = dbarInverseCoeff c n * cgoWave n x * Complex.I *
          ((τ : ℂ) * ((kVec n 0 : ℂ) + Complex.I * (kVec n 1 : ℂ))) := by rw [hsum]
    _ = (τ : ℂ) * (c n * cgoWave n x) := by
        rw [dbarInverseCoeff]
        calc (dbarSymbol n)⁻¹ * c n * cgoWave n x * Complex.I *
              ((τ : ℂ) * ((kVec n 0 : ℂ) + Complex.I * (kVec n 1 : ℂ)))
            = (τ : ℂ) * (c n * cgoWave n x) *
                ((dbarSymbol n)⁻¹ *
                  (Complex.I * ((kVec n 0 : ℂ) + Complex.I * (kVec n 1 : ℂ)))) := by ring
          _ = (τ : ℂ) * (c n * cgoWave n x) * ((dbarSymbol n)⁻¹ * dbarSymbol n) := by
              rw [← hsym]
          _ = (τ : ℂ) * (c n * cgoWave n x) := by
              rw [inv_mul_cancel₀ hD, mul_one]

-- ============================================================================
-- Экспоненциальный интегрирующий множитель
-- ============================================================================

/-- Цепное правило для экспоненты: `∂ⱼ exp ψ = exp ψ · ∂ⱼ ψ`. -/
theorem partialC_exp {c : Z3 → ℂ} (hc : WeightedSummable c) (j : Fin 3) (x : X) :
    partialC j (fun y => Complex.exp (evalCGOSeries (dbarInverseCoeff c) y)) x
      = Complex.exp (evalCGOSeries (dbarInverseCoeff c) x) *
          partialC j (evalCGOSeries (dbarInverseCoeff c)) x := by
  have hd : WeightedSummable (dbarInverseCoeff c) := weightedSummable_dbarInverse hc
  have h := (evalCGOSeries_hasFDerivAt hd x).cexp
  rw [partialC, h.fderiv, partialC, fderiv_evalCGOSeries hd x]
  simp only [smul_apply, smul_eq_mul]

/-- Экспоненциальный множитель удовлетворяет уравнению
`∑ ζⱼ ∂ⱼ (exp ψ) = (τ f) · exp ψ`. -/
theorem transport_exp_multiplier_eq {c : Z3 → ℂ} (hc : WeightedSummable c) (τ : ℝ) (x : X) :
    ∑ j : Fin 3, zetaCGO τ j *
        partialC j (fun y => Complex.exp (evalCGOSeries (dbarInverseCoeff c) y)) x
      = ((τ : ℂ) * evalCGOSeries c x) *
          Complex.exp (evalCGOSeries (dbarInverseCoeff c) x) := by
  have h1 : ∀ j : Fin 3,
      zetaCGO τ j *
          partialC j (fun y => Complex.exp (evalCGOSeries (dbarInverseCoeff c) y)) x
        = Complex.exp (evalCGOSeries (dbarInverseCoeff c) x) *
            (zetaCGO τ j * partialC j (evalCGOSeries (dbarInverseCoeff c)) x) := by
    intro j
    rw [partialC_exp hc j x]
    ring
  simp only [h1]
  rw [← Finset.mul_sum, zeta_grad_evalCGOSeries_eq hc τ x]
  ring

/-- Нормированная версия: при `τ ≠ 0` и `c ↦ τ⁻¹ c` множитель даёт ровно `f · exp ψ`. -/
theorem transport_exp_multiplier_scaled {c : Z3 → ℂ} (hc : WeightedSummable c) {τ : ℝ}
    (hτ : τ ≠ 0) (x : X) :
    ∑ j : Fin 3, zetaCGO τ j *
        partialC j
          (fun y => Complex.exp (evalCGOSeries (dbarInverseCoeff (fun n => (τ : ℂ)⁻¹ * c n)) y))
          x
      = evalCGOSeries c x *
          Complex.exp (evalCGOSeries (dbarInverseCoeff (fun n => (τ : ℂ)⁻¹ * c n)) x) := by
  have hc' : WeightedSummable fun n => (τ : ℂ)⁻¹ * c n := weightedSummable_const_mul hc _
  have hτc : (τ : ℂ) ≠ 0 := by exact_mod_cast hτ
  have h := transport_exp_multiplier_eq hc' τ x
  have heval : evalCGOSeries (fun n => (τ : ℂ)⁻¹ * c n) x
      = (τ : ℂ)⁻¹ * evalCGOSeries c x := by
    rw [evalCGOSeries, evalCGOSeries, ← tsum_mul_left]
    exact tsum_congr fun n => by ring
  rw [h, heval, ← mul_assoc, mul_inv_cancel₀ hτc, one_mul]

end

end Tev.L01.Continuum.Calderon
