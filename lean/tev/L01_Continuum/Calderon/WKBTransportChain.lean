import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.TorusCGOInvertibility
import tev.L01_Continuum.Calderon.TorusFourierBridge
import tev.L01_Continuum.Calderon.TorusDbarTransport
import tev.L01_Continuum.Calderon.TorusWeightedL1CGO
import tev.L01_Continuum.Calderon.TorusWeightedL1DriftCGO
import tev.L01_Continuum.Calderon.LamePotentialSystem

/-!
# Фаза C.4j: трёхшаговая WKB-цепочка амплитуд и оценки остатка

Поверх CGO-решателя с дрейфом `TorusWeightedL1DriftCGO.lean` строится
амплитудная цепочка

`W = a₀ + a₁ + a₂`,  `a₀ = T_ζ f`,  `a₁ = -K a₀`,  `a₂ = -K a₁`,

где `K = driftK` — сжимающее отображение переноса с константой `1/2`.
Для неё доказаны:

* аддитивность `K` (`driftK_add`, `driftK_neg`) и точное тождество разложения
  `(1 + K) W = a₀ + K a₂` (`wkbLead_add_driftK`);
* оценки `‖a₀‖ ≤ τ⁻¹ ‖f‖`, `‖a₁‖ ≤ 2⁻¹ ‖a₀‖`, `‖a₂‖ ≤ 2⁻¹ ‖a₁‖`,
  `‖a₂‖ ≤ 4⁻¹ τ⁻¹ ‖f‖` (`norm_wkbAmp0_le`, `norm_wkbAmp1_le`,
  `norm_wkbAmp2_le`, `norm_wkbAmp2_le_tau`);
* остаток `R₃`, решающий `R₃ + K R₃ = -K a₂`, с оценкой
  `‖R₃‖ ≤ 4⁻¹ τ⁻¹ ‖f‖` и поточечной `L∞`-оценкой (`wkbRem_spec`,
  `norm_wkbRem_le`, `norm_wkbRem_pointwise`, `norm_wkbRem_le_tau`);
* веса третьей степени `wPer3`, `wAnti3`, их мультипликативность,
  `summable_kSq_mul_of_wAnti3` (умножение на `|k|²` уводит вес 3 в вес 1) и
  `summable_weight_ikMul_of_wAnti3`, `summable_weight_cgoSymbol_mul_of_wAnti3`
  (производная и умножение на `p_ζ` для коэффициентов веса 3 снова в `WA1`);
* неоднородный матричный перенос `dbar_weighted_matrix4_transport_inhom`
  и покоординатное тождество `dbar_weighted_matrix4_inhom_coeff`;
* условная τ-бухгалтерия `wkb3_remainder_bound`: умножение на `p_ζ`
  не ограничено на `WA1`, поэтому WKB-порядок `τ⁻³` второй амплитуды
  зафиксирован явной гипотезой `hAmp2`; градиентная часть доказана из
  весовой суммируемости `p_ζ · R̂` (`summable_weight_ikMul_of_cgoSymbol_mul`,
  `norm_partialC_eval_le_gradWeight`). Гипотеза `hAmp2` неустранима:
  `hAmp2_not_derivable` опровергает её на допустимых данных
  (`counterexample_hypotheses`, `wkbAmp2_counterexample`). Неограниченность `p_ζ` на `WA1`
  доказана, а не только заявлена: `not_exists_bound_cgoSymbol_mul`
  (символ неограничен: `exists_cgoSymbol_norm_gt`), и множитель `(I kᵢ)/p_ζ`
  не убывает по `τ` (`exists_cgoDivGradMul_ge_half`);
* невозможность порядка `τ⁻³` в фиксированном малоконтрастном режиме
  (`not_tau_cube_fixed`, `wkbAmp2_fixed_contrast_family`): при
  `A = (1/64) δ₀`, `dA = M₀ = 0` и `f` на частоте `(0, -2T, 0)` вторая
  амплитуда имеет порядок `τ⁻¹`; доказанная максимальная оценка остатка
  остаётся `τ⁻¹` (`norm_wkbRem_le_tau`);
* `C^N`-машинерия для весового ряда: `linCPow`, явная формула итерированных
  производных плоской волны (`iteratedFDeriv_cgoWave_eq`), оценки
  `norm_iteratedFDeriv_cgoWave_le`, `norm_iteratedFDeriv_const_mul_cgoWave_le`
  и общий критерий `contDiff_evalCGOSeries_of_deriv_summable`.

Никаких `sorry` и пользовательских аксиом: всё выводится из Mathlib и ядра.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.haveILetI false
-- Лимит heartbeat (и linter.flexible) нужен всему файлу, поэтому задан на уровне
-- файла, а не на отдельном объявлении.
set_option linter.style.setOption false
set_option maxHeartbeats 16000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set
open Tev.L01.ElasticityBoundary
open scoped BigOperators ENNReal

variable {A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ}
variable {dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ}
variable {M₀ : Fin 4 → Fin 4 → Z3 → ℂ}
variable {hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖}
variable {hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖}
variable {hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖}

/-- Алгебраическое ядро цепочки: для аддитивного нечётного `K` и
`a₁ = -K a₀`, `a₂ = -K a₁` выполнено `(1 + K)(a₀ + a₁ + a₂) = a₀ + K a₂`. -/
theorem chain_identity_general {E : Type*} [AddCommGroup E] (K : E → E)
    (hadd : ∀ x y : E, K (x + y) = K x + K y) (hneg : ∀ x : E, K (-x) = -K x)
    (a₀ : E) :
    a₀ + (-K a₀) + (-K (-K a₀)) + K (a₀ + (-K a₀) + (-K (-K a₀)))
      = a₀ + K (-K (-K a₀)) := by
  have h1 : K (a₀ + (-K a₀) + (-K (-K a₀)))
      = K a₀ + K (-K a₀) + K (-K (-K a₀)) := by
    rw [hadd, hadd]
  rw [h1, hneg, hneg]
  abel

-- ============================================================================
-- Шаг 1: аддитивность оператора переноса
-- ============================================================================

/-- Оператор переноса аддитивен. -/
theorem driftK_add (τ : ℝ) (hτ : 1 ≤ τ) (x y : WA4) :
    driftK A dA M₀ hA hdA hM₀ τ hτ (x + y)
      = driftK A dA M₀ hA hdA hM₀ τ hτ x + driftK A dA M₀ hA hdA hM₀ τ hτ y := by
  have h := driftK_sub A hA dA hdA M₀ hM₀ τ hτ (x + y) y
  rw [add_sub_cancel_right] at h
  exact eq_add_of_sub_eq h

/-- Оператор переноса нечётный. -/
theorem driftK_neg (τ : ℝ) (hτ : 1 ≤ τ) (x : WA4) :
    driftK A dA M₀ hA hdA hM₀ τ hτ (-x) = -driftK A dA M₀ hA hdA hM₀ τ hτ x := by
  have h0 : driftK A dA M₀ hA hdA hM₀ τ hτ 0 = 0 :=
    driftK_zero A hA dA hdA M₀ hM₀ τ hτ
  have h := driftK_sub A hA dA hdA M₀ hM₀ τ hτ 0 x
  rw [zero_sub, h0] at h
  simpa using h.symm

-- ============================================================================
-- Шаг 2: три амплитуды WKB-цепочки
-- ============================================================================

/-- Нулевая амплитуда WKB-цепочки: `a₀ = T_ζ f`. -/
def wkbAmp0 (τ : ℝ) (hτ : 1 ≤ τ) (f : WA4) : WA4 := TW τ hτ f

/-- Первая амплитуда: `a₁ = -K a₀`. -/
def wkbAmp1 (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ) (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) (f : WA4) : WA4 :=
  - driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp0 τ hτ f)

/-- Вторая амплитуда: `a₂ = -K a₁`. -/
def wkbAmp2 (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ) (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) (f : WA4) : WA4 :=
  - driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f)

/-- Ведущая часть WKB-разложения: `W = a₀ + a₁ + a₂`. -/
def wkbLead (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ) (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) (f : WA4) : WA4 :=
  wkbAmp0 τ hτ f + wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f
    + wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f

/-- **Точное разложение цепочки**: `(1 + K) W = a₀ + K a₂`. -/
theorem wkbLead_add_driftK (τ : ℝ) (hτ : 1 ≤ τ) (f : WA4) :
    wkbLead A dA M₀ hA hdA hM₀ τ hτ f
        + driftK A dA M₀ hA hdA hM₀ τ hτ (wkbLead A dA M₀ hA hdA hM₀ τ hτ f)
      = wkbAmp0 τ hτ f
        + driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f) := by
  have hid := chain_identity_general (driftK A dA M₀ hA hdA hM₀ τ hτ)
    (driftK_add (A := A) (dA := dA) (M₀ := M₀) (hA := hA) (hdA := hdA)
      (hM₀ := hM₀) τ hτ)
    (driftK_neg (A := A) (dA := dA) (M₀ := M₀) (hA := hA) (hdA := hdA)
      (hM₀ := hM₀) τ hτ)
    (wkbAmp0 τ hτ f)
  exact hid

-- ============================================================================
-- Шаг 3: оценки амплитуд
-- ============================================================================

/-- Оценка нулевой амплитуды: `‖a₀‖ ≤ τ⁻¹ ‖f‖`. -/
theorem norm_wkbAmp0_le (τ : ℝ) (hτ : 1 ≤ τ) (f : WA4) :
    ‖wkbAmp0 τ hτ f‖ ≤ τ⁻¹ * ‖f‖ :=
  norm_TW_le τ hτ f

/-- Оценка первой амплитуды: `‖a₁‖ ≤ 2⁻¹ ‖a₀‖`. -/
theorem norm_wkbAmp1_le (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (f : WA4) :
    ‖wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f‖ ≤ 2⁻¹ * ‖wkbAmp0 τ hτ f‖ := by
  have hL := lipschitz_driftK A hA dA hdA M₀ hM₀ τ hτ hAsmall hτbig
  have h0 : driftK A dA M₀ hA hdA hM₀ τ hτ 0 = 0 :=
    driftK_zero A hA dA hdA M₀ hM₀ τ hτ
  have h := hL.dist_le_mul (wkbAmp0 τ hτ f) 0
  rw [h0, dist_eq_norm, dist_eq_norm, sub_zero, sub_zero] at h
  rw [wkbAmp1, norm_neg]
  calc ‖driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp0 τ hτ f)‖
      ≤ (⟨1 / 2, by norm_num⟩ : NNReal) * ‖wkbAmp0 τ hτ f‖ := h
    _ = 2⁻¹ * ‖wkbAmp0 τ hτ f‖ := by norm_num

/-- Оценка второй амплитуды: `‖a₂‖ ≤ 2⁻¹ ‖a₁‖`. -/
theorem norm_wkbAmp2_le (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (f : WA4) :
    ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖
      ≤ 2⁻¹ * ‖wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f‖ := by
  have hL := lipschitz_driftK A hA dA hdA M₀ hM₀ τ hτ hAsmall hτbig
  have h0 : driftK A dA M₀ hA hdA hM₀ τ hτ 0 = 0 :=
    driftK_zero A hA dA hdA M₀ hM₀ τ hτ
  have h := hL.dist_le_mul (wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f) 0
  rw [h0, dist_eq_norm, dist_eq_norm, sub_zero, sub_zero] at h
  rw [wkbAmp2, norm_neg]
  calc ‖driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f)‖
      ≤ (⟨1 / 2, by norm_num⟩ : NNReal) * ‖wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f‖ := h
    _ = 2⁻¹ * ‖wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f‖ := by norm_num

-- ============================================================================
-- Шаг 4: остаток цепочки
-- ============================================================================

/-- Остаток цепочки: единственное решение `R₃ + K R₃ = -K a₂`. -/
def wkbRem (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ) (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (f : WA4) : WA4 :=
  Classical.choose (exists_unique_add_eq_of_lipschitz_half
    (driftK A dA M₀ hA hdA hM₀ τ hτ)
    (lipschitz_driftK A hA dA hdA M₀ hM₀ τ hτ hAsmall hτbig)
    (- driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f)))

/-- Спецификация остатка: `R₃ + K R₃ = -K a₂`. -/
theorem wkbRem_spec (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (f : WA4) :
    wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f
        + driftK A dA M₀ hA hdA hM₀ τ hτ
            (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f)
      = -driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f) :=
  (Classical.choose_spec (exists_unique_add_eq_of_lipschitz_half
    (driftK A dA M₀ hA hdA hM₀ τ hτ)
    (lipschitz_driftK A hA dA hdA M₀ hM₀ τ hτ hAsmall hτbig)
    (- driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f)))).1

/-- Оценка остатка: `‖R₃‖ ≤ ‖a₂‖ ≤ 2⁻² ‖a₀‖`. -/
theorem norm_wkbRem_le (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (f : WA4) :
    ‖wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f‖
      ≤ ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ := by
  have hL := lipschitz_driftK A hA dA hdA M₀ hM₀ τ hτ hAsmall hτbig
  have h0 : driftK A dA M₀ hA hdA hM₀ τ hτ 0 = 0 :=
    driftK_zero A hA dA hdA M₀ hM₀ τ hτ
  have h := norm_le_two_norm_of_add_eq
    (driftK A dA M₀ hA hdA hM₀ τ hτ) hL h0
    (wkbRem_spec (A := A) (dA := dA) (M₀ := M₀) (hA := hA) (hdA := hdA) (hM₀ := hM₀)
      τ hτ hAsmall hτbig f)
  calc ‖wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f‖
      ≤ 2 * ‖-driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f)‖ := h
    _ = 2 * ‖driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f)‖ := by
        rw [norm_neg]
    _ ≤ 2 * (2⁻¹ * ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖) := by
        have h2 := hL.dist_le_mul (wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f) 0
        rw [h0, dist_eq_norm, dist_eq_norm, sub_zero, sub_zero] at h2
        have h2' : ‖driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f)‖
            ≤ 2⁻¹ * ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ := by
          calc _ ≤ (⟨1 / 2, by norm_num⟩ : NNReal)
                * ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ := h2
            _ = 2⁻¹ * ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ := by norm_num
        linarith
    _ = ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ := by ring

/-- Поточечная оценка остатка: `‖R₃ k x‖ ≤ ‖a₂‖`. -/
theorem norm_wkbRem_pointwise (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (f : WA4) (k : Fin 4) (x : X) :
    ‖evalCGOSeries (coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k)) x‖
      ≤ ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ := by
  have hW : WeightedSummable (coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k)) :=
    weightedSummable_of_wAnti (summable_weight_coeff _)
  calc ‖evalCGOSeries (coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k)) x‖
      ≤ ∑' n, ‖coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖ :=
        norm_evalCGOSeries_le (summable_coeff _) x
    _ ≤ ‖wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k‖ := tsum_norm_coeff_le _
    _ ≤ ‖wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f‖ := norm_le_pi_norm _ k
    _ ≤ ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ := norm_wkbRem_le τ hτ hAsmall hτbig f

/-- **Разложение точного CGO-решения**: `W + R₃` удовлетворяет точному
уравнению `(1 + K) (W + R₃) = T_ζ f`. -/
theorem wkbLead_add_wkbRem (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (f : WA4) :
    (wkbLead A dA M₀ hA hdA hM₀ τ hτ f
        + wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f)
      + driftK A dA M₀ hA hdA hM₀ τ hτ
          (wkbLead A dA M₀ hA hdA hM₀ τ hτ f
            + wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f)
      = TW τ hτ f := by
  rw [driftK_add]
  rw [show wkbLead A dA M₀ hA hdA hM₀ τ hτ f
        + wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f
        + (driftK A dA M₀ hA hdA hM₀ τ hτ (wkbLead A dA M₀ hA hdA hM₀ τ hτ f)
          + driftK A dA M₀ hA hdA hM₀ τ hτ (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f))
      = (wkbLead A dA M₀ hA hdA hM₀ τ hτ f
          + driftK A dA M₀ hA hdA hM₀ τ hτ (wkbLead A dA M₀ hA hdA hM₀ τ hτ f))
        + (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f
          + driftK A dA M₀ hA hdA hM₀ τ hτ (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f))
      from by abel]
  rw [wkbLead_add_driftK, wkbRem_spec]
  abel

/-- **Итоговая оценка остатка цепочки**: `‖R₃‖ ≤ 2⁻² τ⁻¹ ‖f‖`. -/
theorem norm_wkbRem_le_tau (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (f : WA4) :
    ‖wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f‖ ≤ (1 / 4) * τ⁻¹ * ‖f‖ := by
  calc ‖wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f‖
      ≤ ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ := norm_wkbRem_le τ hτ hAsmall hτbig f
    _ ≤ 2⁻¹ * ‖wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f‖ :=
        norm_wkbAmp2_le τ hτ hAsmall hτbig f
    _ ≤ 2⁻¹ * (2⁻¹ * ‖wkbAmp0 τ hτ f‖) := by
        gcongr
        exact norm_wkbAmp1_le τ hτ hAsmall hτbig f
    _ ≤ 2⁻¹ * (2⁻¹ * (τ⁻¹ * ‖f‖)) := by
        gcongr
        exact norm_wkbAmp0_le τ hτ f
    _ = (1 / 4) * τ⁻¹ * ‖f‖ := by ring

-- ============================================================================
-- Шаг 5: вес третьей степени `8 (1 + |k|²)³` под `C³`-данные
-- ============================================================================

/-- Периодический вес третьей степени `8 (1 + ‖p‖²)³`. -/
def wPer3 (p : Z3) : ℝ := 8 * (1 + ∑ i, pVec p i ^ 2) ^ 3

/-- Антипериодический вес третьей степени `8 (1 + |k|²)³`. -/
def wAnti3 (n : Z3) : ℝ := 8 * (1 + kSq n) ^ 3

/-- Вес третьей степени положителен. -/
theorem wAnti3_pos (n : Z3) : 0 < wAnti3 n := by
  unfold wAnti3
  have h : (0 : ℝ) ≤ kSq n := kSq_nonneg n
  have h1 : (0 : ℝ) < 1 + kSq n := by linarith
  have h2 : (0 : ℝ) < (1 + kSq n) ^ 3 := pow_pos h1 3
  linarith

/-- Периодический вес третьей степени положителен. -/
theorem wPer3_pos (p : Z3) : 0 < wPer3 p := by
  unfold wPer3
  have h : (0 : ℝ) ≤ ∑ i, pVec p i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have h1 : (0 : ℝ) < 1 + ∑ i, pVec p i ^ 2 := by linarith
  have h2 : (0 : ℝ) < (1 + ∑ i, pVec p i ^ 2) ^ 3 := pow_pos h1 3
  linarith

/-- **Мультипликативность веса третьей степени**:
`wAnti3 (p + n) ≤ wPer3 p * wAnti3 n`. -/
theorem wAnti3_add_le_wPer3_mul_wAnti3 (p n : Z3) :
    wAnti3 (p.1 + n.1, p.2.1 + n.2.1, p.2.2 + n.2.2) ≤ wPer3 p * wAnti3 n := by
  have hA : (0 : ℝ) ≤ ∑ i, pVec p i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hB : (0 : ℝ) ≤ kSq n := kSq_nonneg n
  have hS : kSq (p.1 + n.1, p.2.1 + n.2.1, p.2.2 + n.2.2)
      = ∑ i, (pVec p i + kVec n i) ^ 2 := by
    unfold kSq
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← pVec_add_kVec p n i]
  have hle : ∑ i, (pVec p i + kVec n i) ^ 2 ≤ 2 * (∑ i, pVec p i ^ 2) + 2 * kSq n := by
    have hk : ∑ i : Fin 3, kVec n i ^ 2 = kSq n := rfl
    calc ∑ i, (pVec p i + kVec n i) ^ 2
        ≤ ∑ i, (2 * pVec p i ^ 2 + 2 * kVec n i ^ 2) := by
          refine Finset.sum_le_sum fun i _ => ?_
          nlinarith [sq_nonneg (pVec p i - kVec n i)]
      _ = 2 * (∑ i, pVec p i ^ 2) + 2 * kSq n := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hk]
  calc wAnti3 (p.1 + n.1, p.2.1 + n.2.1, p.2.2 + n.2.2)
      = 8 * (1 + ∑ i, (pVec p i + kVec n i) ^ 2) ^ 3 := by rw [wAnti3, hS]
    _ ≤ 8 * (2 * (1 + ∑ i, pVec p i ^ 2) * (1 + kSq n)) ^ 3 := by
        gcongr
        have h2 : 1 + (2 * (∑ i, pVec p i ^ 2) + 2 * kSq n)
            ≤ 2 * (1 + ∑ i, pVec p i ^ 2) * (1 + kSq n) := by
          nlinarith [mul_nonneg hA hB]
        linarith
    _ = wPer3 p * wAnti3 n := by
        rw [wPer3, wAnti3]
        ring

/-- Вес `wAnti` не превосходит вес третьей степени. -/
theorem wAnti_le_wAnti3 (n : Z3) : wAnti n ≤ wAnti3 n := by
  unfold wAnti wAnti3
  have h : (0 : ℝ) ≤ 1 + kSq n := by linarith [kSq_nonneg n]
  have h2 : (0 : ℝ) ≤ 1 + 2 * kSq n := by linarith [kSq_nonneg n]
  have h3 : (0 : ℝ) ≤ (1 + kSq n) ^ 2 := sq_nonneg _
  have heq : 4 * (1 + kSq n) ^ 2 + 4 * ((1 + kSq n) ^ 2 * (1 + 2 * kSq n))
      = 8 * (1 + kSq n) ^ 3 := by ring
  nlinarith [mul_nonneg h3 h2]

/-- Суммируемость с весом третьей степени влечёт весовую суммируемость `WA1`. -/
theorem summable_wAnti_of_wAnti3 {c : Z3 → ℂ}
    (hc : Summable fun n => wAnti3 n * ‖c n‖) :
    Summable fun n => wAnti n * ‖c n‖ :=
  Summable.of_nonneg_of_le (fun n => mul_nonneg (wAnti_nonneg n) (norm_nonneg _))
    (fun n => mul_le_mul_of_nonneg_right (wAnti_le_wAnti3 n) (norm_nonneg _)) hc

/-- Умножение на `|k|²` переводит пространство веса 3 в весовое пространство `WA1`. -/
theorem summable_kSq_mul_of_wAnti3 {c : Z3 → ℂ}
    (hc : Summable fun n => wAnti3 n * ‖c n‖) :
    Summable fun n => wAnti n * ‖kSq n * c n‖ := by
  have hksq : ∀ n : Z3, (0 : ℝ) ≤ kSq n := fun n => kSq_nonneg n
  refine Summable.of_nonneg_of_le (fun n => mul_nonneg (wAnti_nonneg n) (norm_nonneg _))
    (fun n => ?_) hc
  have h1 : (0 : ℝ) ≤ 1 + kSq n := by linarith [hksq n]
  have h2 : wAnti n * kSq n ≤ wAnti3 n := by
    unfold wAnti wAnti3
    nlinarith [hksq n, h1, sq_nonneg (1 + kSq n)]
  calc wAnti n * ‖kSq n * c n‖
      = (wAnti n * kSq n) * ‖c n‖ := by
        rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (hksq n)]
        ring
    _ ≤ wAnti3 n * ‖c n‖ := by
        exact mul_le_mul_of_nonneg_right h2 (norm_nonneg _)

/-- Умножение на `I kᵢ` переводит пространство веса 3 в весовое пространство
`WA1`: производная коэффициентов третьего веса весово суммируема. -/
theorem summable_weight_ikMul_of_wAnti3 {c : Z3 → ℂ}
    (hc : Summable fun n => wAnti3 n * ‖c n‖) (i : Fin 3) :
    (Summable fun n => wAnti n * ‖Complex.I * (kVec n i : ℂ) * c n‖) ∧
      (∑' n, wAnti n * ‖Complex.I * (kVec n i : ℂ) * c n‖
        ≤ (1 / 2) * ∑' n, wAnti3 n * ‖c n‖) := by
  have hpoint : ∀ n, wAnti n * ‖Complex.I * (kVec n i : ℂ) * c n‖
      ≤ (1 / 2) * (wAnti3 n * ‖c n‖) := by
    intro n
    rw [norm_mul, norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs]
    calc wAnti n * (|kVec n i| * ‖c n‖)
        ≤ wAnti n * ((1 + kSq n) * ‖c n‖) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_right (abs_kVec_le_one_add_kSq n i) (norm_nonneg _))
            (wAnti_nonneg n)
      _ = (1 / 2) * (wAnti3 n * ‖c n‖) := by
          rw [wAnti, wAnti3]
          ring
  have hmain : Summable fun n => wAnti n * ‖Complex.I * (kVec n i : ℂ) * c n‖ :=
    Summable.of_nonneg_of_le (fun n => mul_nonneg (wAnti_nonneg n) (norm_nonneg _)) hpoint
      (hc.mul_left (1 / 2))
  refine ⟨hmain, ?_⟩
  calc ∑' n, wAnti n * ‖Complex.I * (kVec n i : ℂ) * c n‖
      ≤ ∑' n, (1 / 2) * (wAnti3 n * ‖c n‖) :=
        hmain.tsum_le_tsum hpoint (hc.mul_left (1 / 2))
    _ = (1 / 2) * ∑' n, wAnti3 n * ‖c n‖ := tsum_mul_left

/-- Весовая суммируемость третьей степени влечёт весовую суммируемость
`p_ζ · c`: символ растёт не быстрее `(1 + 4τ) (1 + |k|²)`. -/
theorem summable_weight_cgoSymbol_mul_of_wAnti3 {c : Z3 → ℂ} (τ : ℝ) (hτ : 0 ≤ τ)
    (hc : Summable fun n => wAnti3 n * ‖c n‖) :
    (Summable fun n => wAnti n * ‖cgoSymbol τ n * c n‖) ∧
      (∑' n, wAnti n * ‖cgoSymbol τ n * c n‖
        ≤ ((1 + 4 * τ) / 2) * ∑' n, wAnti3 n * ‖c n‖) := by
  have hpoint : ∀ n, wAnti n * ‖cgoSymbol τ n * c n‖
      ≤ ((1 + 4 * τ) / 2) * (wAnti3 n * ‖c n‖) := by
    intro n
    rw [norm_mul]
    calc wAnti n * (‖cgoSymbol τ n‖ * ‖c n‖)
        ≤ wAnti n * (((1 + 4 * τ) * (1 + kSq n)) * ‖c n‖) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_right (norm_cgoSymbol_le τ hτ n) (norm_nonneg _))
            (wAnti_nonneg n)
      _ = ((1 + 4 * τ) / 2) * (wAnti3 n * ‖c n‖) := by
          rw [wAnti, wAnti3]
          ring
  have hmain : Summable fun n => wAnti n * ‖cgoSymbol τ n * c n‖ :=
    Summable.of_nonneg_of_le (fun n => mul_nonneg (wAnti_nonneg n) (norm_nonneg _)) hpoint
      (hc.mul_left ((1 + 4 * τ) / 2))
  refine ⟨hmain, ?_⟩
  calc ∑' n, wAnti n * ‖cgoSymbol τ n * c n‖
      ≤ ∑' n, ((1 + 4 * τ) / 2) * (wAnti3 n * ‖c n‖) :=
        hmain.tsum_le_tsum hpoint (hc.mul_left ((1 + 4 * τ) / 2))
    _ = ((1 + 4 * τ) / 2) * ∑' n, wAnti3 n * ‖c n‖ := tsum_mul_left

-- ============================================================================
-- Шаг 6: неоднородное матричное `∂̄`-уравнение переноса
-- ============================================================================

/-- **Неоднородный матричный перенос.** Для периодической матрицы `B` с малой
весовой нормой и правой части `g` существует единственная матрица `m` в `WA4×4`
с `m + ∂̄⁻¹(B m) = ∂̄⁻¹ g` и `‖m‖ ≤ 4 ‖g‖`. -/
theorem dbar_weighted_matrix4_transport_inhom
    (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖)
    (hCper : (∑ k, ∑ j, ∑' p, wPer p * ‖B k j p‖) ≤ 1 / 4)
    (g : Fin 4 → Fin 4 → WA1) :
    ∃! m : Fin 4 → Fin 4 → WA1,
      (m + dbarInverseMat (matMulWA B hB m) = dbarInverseMat g) ∧
      ‖m‖ ≤ 4 * ‖g‖ := by
  obtain ⟨m, hm, huniq⟩ := exists_unique_add_eq_of_lipschitz_half
    (fun m : Fin 4 → Fin 4 → WA1 => dbarInverseMat (matMulWA B hB m))
    (lipschitz_dbarInverse_matMul B hB hCper) (dbarInverseMat g)
  refine ⟨m, ⟨hm, ?_⟩, fun m' hm' => huniq m' hm'.1⟩
  have h := norm_le_two_norm_of_add_eq _
    (lipschitz_dbarInverse_matMul B hB hCper)
    (dbarInverse_matMul_zero B hB) hm
  calc ‖m‖ ≤ 2 * ‖dbarInverseMat g‖ := h
    _ ≤ 2 * (2 * ‖g‖) := by
        gcongr
        exact norm_dbarInverseMat_le g
    _ = 4 * ‖g‖ := by ring

/-- Покоординатное тождество неоднородного переноса:
`d(n) · m̂(n) + (B m)̂(n) = ĝ(n)`. -/
theorem dbar_weighted_matrix4_inhom_coeff
    (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖)
    {g : Fin 4 → Fin 4 → WA1} {m : Fin 4 → Fin 4 → WA1}
    (hm : m + dbarInverseMat (matMulWA B hB m) = dbarInverseMat g)
    (k j : Fin 4) (n : Z3) :
    dbarSymbol n * coeff (m k j) n
      + ∑ l, convPerAnti (B k l) (coeff (m l j)) n = coeff (g k j) n := by
  have h1 := congrFun (congrFun hm k) j
  have h3 := congrArg (fun w : WA1 => coeff w n) h1
  simp only [Pi.add_apply, coeff_add, dbarInverseMat, coeff_dbarInverseWA] at h3
  have hconv1 : ∀ l, coeff (convWA (B k l) (hB k l) (m l j))
      = convPerAnti (B k l) (coeff (m l j)) := fun l => coeff_toWA1 _ _
  have hconv : coeff ((matMulWA B hB m) k j) n
      = ∑ l, convPerAnti (B k l) (coeff (m l j)) n := by
    simp only [matMulWA]
    rw [coeff_sum]
    rw [show (∑ i, coeff (convWA (B k i) (hB k i) (m i j)))
        = ∑ i, convPerAnti (B k i) (coeff (m i j)) from
      Finset.sum_congr rfl fun i _ => hconv1 i]
    rw [Finset.sum_apply]
  rw [hconv] at h3
  have hp : dbarSymbol n ≠ 0 := dbarSymbol_ne_zero n
  have hmul := congrArg (fun z => dbarSymbol n * z) h3
  calc dbarSymbol n * coeff (m k j) n
        + ∑ l, convPerAnti (B k l) (coeff (m l j)) n
      = dbarSymbol n * (coeff (m k j) n + (dbarSymbol n)⁻¹
          * ∑ l, convPerAnti (B k l) (coeff (m l j)) n) := by
        field_simp
    _ = dbarSymbol n * ((dbarSymbol n)⁻¹ * coeff (g k j) n) := hmul
    _ = coeff (g k j) n := by
        rw [← mul_assoc, mul_inv_cancel₀ hp, one_mul]

/-- **Скалярный `∂̄`-перенос** (диагональный блок треугольной системы).

При малом дрейфе `B` (`∑ wPer p ‖B p‖ ≤ 1/4`) уравнение
`u + ∂̄⁻¹ (B ⋆ u) = ∂̄⁻¹ f` имеет единственное решение `u ∈ WA1` с оценкой
`‖u‖ ≤ 4 ‖f‖`. Это скалярная версия матричного переноса
`dbar_weighted_matrix4_transport_inhom`; для блочно-треугольной системы её
применяют последовательно к диагональным блокам. -/
theorem dbar_transport_wa (B : Z3 → ℂ) (hB : Summable fun p => wPer p * ‖B p‖)
    (hC : (∑' p, wPer p * ‖B p‖) ≤ 1 / 4) (f : WA1) :
    ∃! u : WA1, (u + dbarInverseWA (convWA B hB u) = dbarInverseWA f) ∧
      ‖u‖ ≤ 4 * ‖f‖ := by
  have hLip : LipschitzWith ⟨1 / 2, by norm_num⟩
      (fun u : WA1 => dbarInverseWA (convWA B hB u)) := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    have hsub : dbarInverseWA (convWA B hB x) - dbarInverseWA (convWA B hB y)
        = dbarInverseWA (convWA B hB (x - y)) := by
      rw [← map_sub, convWA_sub]
    have h1 : ‖dbarInverseWA (convWA B hB (x - y))‖ ≤ (1 / 2) * ‖x - y‖ := by
      calc ‖dbarInverseWA (convWA B hB (x - y))‖
          ≤ 2 * ‖convWA B hB (x - y)‖ := norm_dbarInverseWA_le _
        _ ≤ 2 * ((∑' p, wPer p * ‖B p‖) * ‖x - y‖) := by
            gcongr
            exact norm_convWA_le B hB (x - y)
        _ ≤ 2 * ((1 / 4) * ‖x - y‖) := by
            gcongr
        _ = (1 / 2) * ‖x - y‖ := by ring
    calc dist (dbarInverseWA (convWA B hB x)) (dbarInverseWA (convWA B hB y))
        = ‖dbarInverseWA (convWA B hB x) - dbarInverseWA (convWA B hB y)‖ := dist_eq_norm _ _
      _ = ‖dbarInverseWA (convWA B hB (x - y))‖ := by rw [hsub]
      _ ≤ (1 / 2) * ‖x - y‖ := h1
      _ = (⟨1 / 2, by norm_num⟩ : NNReal) * dist x y := by rw [dist_eq_norm]
  have hLip0 : (fun u : WA1 => dbarInverseWA (convWA B hB u)) 0 = 0 := by
    show dbarInverseWA (convWA B hB 0) = 0
    rw [convWA_zero, map_zero]
  obtain ⟨u, hu, huniq⟩ := exists_unique_add_eq_of_lipschitz_half _ hLip (dbarInverseWA f)
  refine ⟨u, ⟨hu, ?_⟩, fun u' hu' => huniq u' hu'.1⟩
  calc ‖u‖ ≤ 2 * ‖dbarInverseWA f‖ := norm_le_two_norm_of_add_eq _ hLip hLip0 hu
    _ ≤ 2 * (2 * ‖f‖) := by
        gcongr
        exact norm_dbarInverseWA_le f
    _ = 4 * ‖f‖ := by ring

-- ============================================================================
-- Шаг 7: τ-бухгалтерия ВКБ-цепочки
-- ============================================================================

/-- Оценка второй амплитуды по τ: `‖a₂‖ ≤ 4⁻¹ τ⁻¹ ‖f‖`. -/
theorem norm_wkbAmp2_le_tau (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (f : WA4) :
    ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ ≤ (1 / 4) * τ⁻¹ * ‖f‖ := by
  calc ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖
      ≤ 2⁻¹ * ‖wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f‖ :=
        norm_wkbAmp2_le τ hτ hAsmall hτbig f
    _ ≤ 2⁻¹ * (2⁻¹ * ‖wkbAmp0 τ hτ f‖) := by
        gcongr
        exact norm_wkbAmp1_le τ hτ hAsmall hτbig f
    _ ≤ 2⁻¹ * (2⁻¹ * (τ⁻¹ * ‖f‖)) := by
        gcongr
        exact norm_wkbAmp0_le τ hτ f
    _ = (1 / 4) * τ⁻¹ * ‖f‖ := by ring

/-- Норма `toWA1` равна весовой норме коэффициентов. -/
theorem norm_toWA1_eq (c : Z3 → ℂ) (hc : Summable fun n => wAnti n * ‖c n‖) :
    ‖toWA1 c hc‖ = ∑' n, wAnti n * ‖c n‖ := by
  rw [norm_WA1_eq_tsum]
  refine tsum_congr fun n => ?_
  show ‖wAnti n * c n‖ = wAnti n * ‖c n‖
  rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (wAnti_nonneg n)]

/-- Весовая норма коэффициентного градиента компоненты `k`:
`gradWeight R k i = ∑ n, wAnti n ‖I kᵢ(n) R̂_k(n)‖`. -/
def gradWeight (R : WA4) (k : Fin 4) (i : Fin 3) : ℝ :=
  ∑' n, wAnti n * ‖Complex.I * (kVec n i : ℂ) * coeff (R k) n‖

/-- **Градиент после символа.** Если `p_ζ · c` весово суммируемо, то `I kᵢ · c`
весово суммируемо, и весовая норма градиента не больше учетверённой весовой
нормы `p_ζ · c`: множитель `(I kᵢ)/p_ζ` ограничен по норме числом `4`. -/
theorem summable_weight_ikMul_of_cgoSymbol_mul {τ : ℝ} (hτ : 1 ≤ τ) {c : Z3 → ℂ}
    (hc : Summable fun n => wAnti n * ‖cgoSymbol τ n * c n‖) (i : Fin 3) :
    (Summable fun n => wAnti n * ‖Complex.I * (kVec n i : ℂ) * c n‖) ∧
      (∑' n, wAnti n * ‖Complex.I * (kVec n i : ℂ) * c n‖
        ≤ 4 * ∑' n, wAnti n * ‖cgoSymbol τ n * c n‖) := by
  have hEq : ∀ n, Complex.I * (kVec n i : ℂ) * c n
      = cgoDivGradMul τ i n * (cgoSymbol τ n * c n) := by
    intro n
    rw [cgoDivGradMul, div_eq_mul_inv]
    have hp := cgoSymbol_ne_zero τ hτ n
    calc Complex.I * (kVec n i : ℂ) * c n
        = Complex.I * (kVec n i : ℂ) * ((cgoSymbol τ n)⁻¹ * cgoSymbol τ n) * c n := by
          rw [inv_mul_cancel₀ hp]
          ring
      _ = (Complex.I * (kVec n i : ℂ) * (cgoSymbol τ n)⁻¹) * (cgoSymbol τ n * c n) := by
          ring
  have hpoint : ∀ n, wAnti n * ‖Complex.I * (kVec n i : ℂ) * c n‖
      ≤ 4 * (wAnti n * ‖cgoSymbol τ n * c n‖) := by
    intro n
    rw [hEq n, norm_mul]
    calc wAnti n * (‖cgoDivGradMul τ i n‖ * ‖cgoSymbol τ n * c n‖)
        ≤ wAnti n * (4 * ‖cgoSymbol τ n * c n‖) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_right (norm_cgoDivGradMul_le τ hτ i n) (norm_nonneg _))
            (wAnti_nonneg n)
      _ = 4 * (wAnti n * ‖cgoSymbol τ n * c n‖) := by ring
  have hmain : Summable fun n => wAnti n * ‖Complex.I * (kVec n i : ℂ) * c n‖ :=
    Summable.of_nonneg_of_le (fun n => mul_nonneg (wAnti_nonneg n) (norm_nonneg _)) hpoint
      (hc.mul_left 4)
  refine ⟨hmain, ?_⟩
  calc ∑' n, wAnti n * ‖Complex.I * (kVec n i : ℂ) * c n‖
      ≤ ∑' n, 4 * (wAnti n * ‖cgoSymbol τ n * c n‖) :=
        hmain.tsum_le_tsum hpoint (hc.mul_left 4)
    _ = 4 * ∑' n, wAnti n * ‖cgoSymbol τ n * c n‖ := tsum_mul_left

/-- Поточечная производная оценивается весовой нормой коэффициентного градиента:
`‖∂ᵢ R_k‖ ≤ gradWeight R k i`. -/
theorem norm_partialC_eval_le_gradWeight (R : WA4) (k : Fin 4) (i : Fin 3)
    (h : Summable fun n => wAnti n * ‖Complex.I * (kVec n i : ℂ) * coeff (R k) n‖)
    (x : X) :
    ‖partialC i (evalCGOSeries (coeff (R k))) x‖ ≤ gradWeight R k i := by
  rw [← evalCGOSeries_IkMul (R k) i x]
  have h1 : Summable fun n => ‖Complex.I * (kVec n i : ℂ) * coeff (R k) n‖ :=
    Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => by
      nth_rewrite 1 [← one_mul ‖Complex.I * (kVec n i : ℂ) * coeff (R k) n‖]
      exact mul_le_mul_of_nonneg_right (one_le_wAnti n) (norm_nonneg _)) h
  calc ‖evalCGOSeries (fun n => Complex.I * (kVec n i : ℂ) * coeff (R k) n) x‖
      ≤ ∑' n, ‖Complex.I * (kVec n i : ℂ) * coeff (R k) n‖ :=
        norm_evalCGOSeries_le h1 x
    _ ≤ ∑' n, wAnti n * ‖Complex.I * (kVec n i : ℂ) * coeff (R k) n‖ :=
        h1.tsum_le_tsum (fun n => by
          nth_rewrite 1 [← one_mul ‖Complex.I * (kVec n i : ℂ) * coeff (R k) n‖]
          exact mul_le_mul_of_nonneg_right (one_le_wAnti n) (norm_nonneg _)) h
    _ = gradWeight R k i := rfl

/-- Градиентная оценка остатка: если `p_ζ · R̂₃` весово суммируемо с нормой
`≤ τ⁻² ‖f‖`, то весовые нормы градиента не больше `4 τ⁻² ‖f‖`. -/
theorem wkb3_gradWeight_bound
    (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ)
    (f : WA4)
    (hP : ∀ k, Summable fun n => wAnti n * ‖cgoSymbol τ n *
      coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖)
    (hPτ : ∀ k, (∑' n, wAnti n * ‖cgoSymbol τ n *
      coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖) ≤ (τ ^ 2)⁻¹ * ‖f‖) :
    ∀ k i, gradWeight (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f) k i
      ≤ 4 * (τ ^ 2)⁻¹ * ‖f‖ := by
  intro k i
  have h := (summable_weight_ikMul_of_cgoSymbol_mul hτ (hP k) i).2
  have h2 : 4 * (∑' n, wAnti n * ‖cgoSymbol τ n *
      coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖)
      ≤ 4 * ((τ ^ 2)⁻¹ * ‖f‖) :=
    mul_le_mul_of_nonneg_left (hPτ k) (by norm_num)
  calc gradWeight (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f) k i
      = ∑' n, wAnti n * ‖Complex.I * (kVec n i : ℂ) *
          coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖ := rfl
    _ ≤ 4 * (∑' n, wAnti n * ‖cgoSymbol τ n *
          coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖) := h
    _ ≤ 4 * ((τ ^ 2)⁻¹ * ‖f‖) := h2
    _ = 4 * (τ ^ 2)⁻¹ * ‖f‖ := by ring

/-- **τ-бухгалтерия ВКБ-цепочки (условная форма).**

Честно зафиксированный блокер: умножение на символ `p_ζ` не ограничено на
весовом `ℓ¹` `WA1`, поэтому из оценок уровня `WA1` порядок `τ⁻³` второй
амплитуды `a₂ = -K a₁` не выводится (нужна весово-третья суммируемость
свёрток `A · a₂`, которой в ядре Mathlib нет). Поэтому WKB-порядок второй
амплитуды взят явной гипотезой `hAmp2`, а из него выводится оценка остатка
`‖R₃‖ ≤ 4⁻¹ τ⁻³ ‖f‖`; градиентная часть `‖∇R₃‖ ≤ 4 τ⁻² ‖f‖` доказана из
весовой суммируемости `p_ζ · R̂` (`hP`, `hPτ`).

Гипотеза `hAmp2` не просто не доказана, а ложна в общем случае:
`hAmp2_not_derivable` (данные `τ = 100`, `dA = (99/16) δ₀`, `A = M₀ = 0`,
`f = δ₀ e₀`) показывает, что при выполнении `hAsmall` и `hτbig` она
нарушается. Поэтому безусловная версия теоремы с порядком `τ⁻³`
невозможна без дополнительной структуры. -/
theorem wkb3_remainder_bound
    (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ)
    (f : WA4)
    (hAmp2 : ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ ≤ (1 / 4) * (τ ^ 3)⁻¹ * ‖f‖)
    (hP : ∀ k, Summable fun n => wAnti n * ‖cgoSymbol τ n *
      coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖)
    (hPτ : ∀ k, (∑' n, wAnti n * ‖cgoSymbol τ n *
      coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖) ≤ (τ ^ 2)⁻¹ * ‖f‖) :
    ‖wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f‖ ≤ (1 / 4) * (τ ^ 3)⁻¹ * ‖f‖ ∧
      (∀ k i, gradWeight (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f) k i
        ≤ 4 * (τ ^ 2)⁻¹ * ‖f‖) ∧
      (∀ k i (x : X),
        ‖partialC i (evalCGOSeries (coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k))) x‖
          ≤ 4 * (τ ^ 2)⁻¹ * ‖f‖) := by
  refine ⟨(norm_wkbRem_le τ hτ hAsmall hτbig f).trans hAmp2,
    wkb3_gradWeight_bound τ hτ hAsmall hτbig f hP hPτ, ?_⟩
  intro k i x
  exact (norm_partialC_eval_le_gradWeight _ k i
    (summable_weight_ikMul_of_cgoSymbol_mul hτ (hP k) i).1 x).trans
    (wkb3_gradWeight_bound τ hτ hAsmall hτbig f hP hPτ k i)

/-- **Максимальная версия без `hAmp2`.** Порядок `τ⁻³` невозможен
(`hAmp2_not_derivable`), поэтому остаток оценивается доказуемым порядком
`τ⁻¹`; градиентные оценки сохранены при весовой суммируемости `p_ζ · R̂`. -/
theorem wkb3_remainder_bound_tau_inv
    (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ)
    (f : WA4)
    (hP : ∀ k, Summable fun n => wAnti n * ‖cgoSymbol τ n *
      coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖)
    (hPτ : ∀ k, (∑' n, wAnti n * ‖cgoSymbol τ n *
      coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖) ≤ (τ ^ 2)⁻¹ * ‖f‖) :
    ‖wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f‖ ≤ (1 / 4) * τ⁻¹ * ‖f‖ ∧
      (∀ k i, gradWeight (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f) k i
        ≤ 4 * (τ ^ 2)⁻¹ * ‖f‖) ∧
      (∀ k i (x : X),
        ‖partialC i (evalCGOSeries (coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k))) x‖
          ≤ 4 * (τ ^ 2)⁻¹ * ‖f‖) := by
  refine ⟨norm_wkbRem_le_tau τ hτ hAsmall hτbig f,
    wkb3_gradWeight_bound τ hτ hAsmall hτbig f hP hPτ, ?_⟩
  intro k i x
  exact (norm_partialC_eval_le_gradWeight _ k i
    (summable_weight_ikMul_of_cgoSymbol_mul hτ (hP k) i).1 x).trans
    (wkb3_gradWeight_bound τ hτ hAsmall hτbig f hP hPτ k i)

-- ============================================================================
-- Шаг 8: явная весовая форма остатка
-- ============================================================================

/-- **τ-бухгалтерия ВКБ-цепочки с явными весовыми нормами.**

Та же оценка остатка, что `wkb3_remainder_bound`, но вместо абстрактных `hP`,
`hPτ` --- весовая суммируемость `R̂₃` с весом 3 (`hP3`) и её явная оценка
`‖R̂₃‖_{wAnti3} ≤ (2 (1 + 4τ))⁻¹ τ⁻² ‖f‖` (`hP3τ`). Перенос на вес 1 делается
готовой леммой `summable_weight_cgoSymbol_mul_of_wAnti3` с константой
`(1 + 4τ)/2`. Точный оставшийся блокер: порядок `τ⁻³` второй амплитуды
(`hAmp2`) --- он не следует из цепочки Неймана, поскольку `p_ζ` не ограничен
на `WA1` (см. doc-комментарий `wkb3_remainder_bound`); его
неустранимость доказана в `hAmp2_not_derivable`. -/
theorem wkb3_remainder_bound_w3
    (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ)
    (f : WA4)
    (hAmp2 : ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ ≤ (1 / 4) * (τ ^ 3)⁻¹ * ‖f‖)
    (hP3 : ∀ k, Summable fun n =>
      wAnti3 n * ‖coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖)
    (hP3τ : ∀ k, (∑' n, wAnti3 n *
        ‖coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖)
      ≤ (2 * (1 + 4 * τ))⁻¹ * (τ ^ 2)⁻¹ * ‖f‖) :
    ‖wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f‖ ≤ (1 / 4) * (τ ^ 3)⁻¹ * ‖f‖ ∧
      (∀ k i, gradWeight (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f) k i
        ≤ 4 * (τ ^ 2)⁻¹ * ‖f‖) ∧
      (∀ k i (x : X),
        ‖partialC i (evalCGOSeries (coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k))) x‖
          ≤ 4 * (τ ^ 2)⁻¹ * ‖f‖) := by
  have hτ0 : (0 : ℝ) < τ := by linarith
  refine wkb3_remainder_bound τ hτ hAsmall hτbig f hAmp2 ?_ ?_
  · intro k
    exact (summable_weight_cgoSymbol_mul_of_wAnti3 τ (by linarith) (hP3 k)).1
  · intro k
    have h := (summable_weight_cgoSymbol_mul_of_wAnti3 τ (by linarith) (hP3 k)).2
    have h2 : ((1 + 4 * τ) / 2) * (∑' n, wAnti3 n
          * ‖coeff (wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f k) n‖)
        ≤ ((1 + 4 * τ) / 2) * ((2 * (1 + 4 * τ))⁻¹ * (τ ^ 2)⁻¹ * ‖f‖) := by
      apply mul_le_mul_of_nonneg_left (hP3τ k)
      linarith
    have h4 : ((1 + 4 * τ) / 2) * (2 * (1 + 4 * τ))⁻¹ = 1 / 4 := by
      have hne : (1 + 4 * τ) ≠ 0 := by linarith
      field_simp
      ring
    have h3 : ((1 + 4 * τ) / 2) * ((2 * (1 + 4 * τ))⁻¹ * (τ ^ 2)⁻¹ * ‖f‖)
        ≤ (τ ^ 2)⁻¹ * ‖f‖ := by
      rw [show ((1 + 4 * τ) / 2) * ((2 * (1 + 4 * τ))⁻¹ * (τ ^ 2)⁻¹ * ‖f‖)
          = (((1 + 4 * τ) / 2) * (2 * (1 + 4 * τ))⁻¹) * ((τ ^ 2)⁻¹ * ‖f‖) from by ring]
      rw [h4]
      have h5 : (0 : ℝ) ≤ (τ ^ 2)⁻¹ * ‖f‖ :=
        mul_nonneg (inv_nonneg.mpr (sq_nonneg τ)) (norm_nonneg f)
      linarith
    linarith

-- ============================================================================
-- Шаг 9: `C³`-машинерия для весового ряда
-- ============================================================================

/-- Куб веса `(1 + |k|²)³` не превосходит вес третьей степени `wAnti3`. -/
theorem oneAddKSq_pow_three_le_wAnti3 (n : Z3) : (1 + kSq n) ^ 3 ≤ wAnti3 n := by
  rw [wAnti3]
  calc (1 + kSq n) ^ 3 = 1 * (1 + kSq n) ^ 3 := (one_mul _).symm
    _ ≤ 8 * (1 + kSq n) ^ 3 := by
        apply mul_le_mul_of_nonneg_right (by norm_num : (1 : ℝ) ≤ 8)
        exact pow_nonneg (by linarith [kSq_nonneg n] : (0 : ℝ) ≤ 1 + kSq n) 3

/-- `1 + |k|²` не превосходит вес третьей степени. -/
theorem oneAddKSq_le_wAnti3 (n : Z3) : 1 + kSq n ≤ wAnti3 n := by
  calc 1 + kSq n = (1 + kSq n) ^ 1 := (pow_one _).symm
    _ ≤ (1 + kSq n) ^ 3 := pow_le_pow_right₀ (one_le_one_add_kSq n) (by norm_num)
    _ ≤ wAnti3 n := oneAddKSq_pow_three_le_wAnti3 n

/-- `|k|²` не превосходит вес третьей степени. -/
theorem kSq_le_wAnti3 (n : Z3) : kSq n ≤ wAnti3 n := by
  have h := oneAddKSq_le_wAnti3 n
  linarith [kSq_nonneg n]

/-- Весовая суммируемость третьей степени влечёт суммируемость с весом
`(1 + |k|²)²`, то есть принадлежность `WeightedSummable`. -/
theorem weightedSummable_of_wAnti3 {c : Z3 → ℂ}
    (hc : Summable fun n => wAnti3 n * ‖c n‖) : WeightedSummable c := by
  refine Summable.of_nonneg_of_le (fun n => mul_nonneg (by positivity) (norm_nonneg _))
    (fun n => ?_) hc
  have h2 : (1 + kSq n) ^ 2 ≤ (1 + kSq n) ^ 3 := by
    calc (1 + kSq n) ^ 2 = (1 + kSq n) ^ 2 * 1 := (mul_one _).symm
      _ ≤ (1 + kSq n) ^ 2 * (1 + kSq n) := by
          gcongr
          exact one_le_one_add_kSq n
      _ = (1 + kSq n) ^ 3 := by ring
  calc (1 + kSq n) ^ 2 * ‖c n‖ ≤ (1 + kSq n) ^ 3 * ‖c n‖ :=
        mul_le_mul_of_nonneg_right h2 (norm_nonneg _)
    _ ≤ wAnti3 n * ‖c n‖ :=
        mul_le_mul_of_nonneg_right (oneAddKSq_pow_three_le_wAnti3 n) (norm_nonneg _)

/-- Умножение на `I k·y` (скалярное произведение с фиксированным `y`) сохраняет
весовую суммируемость третьей степени в весовом пространстве `WeightedSummable`. -/
theorem weightedSummable_kDot_mul_of_wAnti3 {c : Z3 → ℂ}
    (hc : Summable fun n => wAnti3 n * ‖c n‖) (y : X) :
    WeightedSummable fun n => c n * Complex.I * (kDot n y : ℂ) := by
  have hk : ∀ n : Z3, |kDot n y| ≤ 3 * (1 + kSq n) * ‖y‖ := by
    intro n
    have h1 : |kDot n y| ≤ ‖kCLM n‖ * ‖y‖ := by
      rw [← kCLM_apply]
      exact (kCLM n).le_opNorm y
    have h2 : ‖kCLM n‖ ≤ 3 * (1 + kSq n) := norm_kCLM_le_three n
    nlinarith [norm_nonneg y]
  refine Summable.of_nonneg_of_le (fun n => mul_nonneg (by positivity) (norm_nonneg _))
    (fun n => ?_) (hc.mul_left (3 * ‖y‖))
  have hnorm : ‖c n * Complex.I * (kDot n y : ℂ)‖ = ‖c n‖ * |kDot n y| := by
    rw [norm_mul, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs]
  calc (1 + kSq n) ^ 2 * ‖c n * Complex.I * (kDot n y : ℂ)‖
      = ‖c n‖ * ((1 + kSq n) ^ 2 * |kDot n y|) := by
        rw [hnorm]
        ring
    _ ≤ ‖c n‖ * ((1 + kSq n) ^ 2 * (3 * (1 + kSq n) * ‖y‖)) := by
        apply mul_le_mul_of_nonneg_left _ (norm_nonneg _)
        exact mul_le_mul_of_nonneg_left (hk n) (by positivity)
    _ = (3 * ‖y‖) * ((1 + kSq n) ^ 3 * ‖c n‖) := by ring
    _ ≤ (3 * ‖y‖) * (wAnti3 n * ‖c n‖) := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        exact mul_le_mul_of_nonneg_right (oneAddKSq_pow_three_le_wAnti3 n) (norm_nonneg _)

/-- **`C³`-гладкость весового ряда.** Если коэффициенты суммируемы с весом
третьей степени, то `evalCGOSeries c` принадлежит классу `C³`. -/
theorem contDiff_three_evalCGOSeries_of_wAnti3 {c : Z3 → ℂ}
    (hc : Summable fun n => wAnti3 n * ‖c n‖) :
    ContDiff ℝ 3 (evalCGOSeries c) := by
  have hc2 : WeightedSummable c := weightedSummable_of_wAnti3 hc
  change ContDiff ℝ (((2 : ℕ) : WithTop ℕ∞) + 1) (evalCGOSeries c)
  rw [contDiff_succ_iff_fderiv_apply]
  refine ⟨differentiable_evalCGOSeries hc2, ?_, ?_⟩
  · intro hω
    exact absurd hω (by simp : ((2 : ℕ) : WithTop ℕ∞) ≠ ⊤)
  · intro y
    have hfun : (fun x => fderiv ℝ (evalCGOSeries c) x y)
        = fun x => evalCGOSeries (fun n => c n * Complex.I * (kDot n y : ℂ)) x := by
      funext x
      rw [fderiv_evalCGOSeries hc2 x]
      change (ContinuousLinearMap.apply ℝ ℂ y) (∑' n, (c n) • dWave n x) = _
      rw [(ContinuousLinearMap.apply ℝ ℂ y).map_tsum (summable_deriv_term hc2 x)]
      exact tsum_congr fun n => by
        change c n * dWave n x y = c n * Complex.I * (kDot n y : ℂ) * cgoWave n x
        rw [dWave, smul_apply, linC_apply]
        ring
    rw [hfun]
    exact evalCGOSeries_contDiff_two (weightedSummable_kDot_mul_of_wAnti3 hc y)

/-- Оценка лапласиана весового ряда: норма `Δ (evalCGOSeries c) x` не
превосходит весовой суммы `∑ wAnti3 n ‖c n‖`. -/
theorem norm_laplaceC_eval_le {c : Z3 → ℂ}
    (hc : Summable fun n => wAnti3 n * ‖c n‖) (x : X) :
    ‖laplaceC (evalCGOSeries c) x‖ ≤ ∑' n, wAnti3 n * ‖c n‖ := by
  have hc2 : WeightedSummable c := weightedSummable_of_wAnti3 hc
  rw [laplaceC_evalCGOSeries hc2 x]
  have hksq : ∀ n : Z3, (0 : ℝ) ≤ kSq n := fun n => kSq_nonneg n
  have hterm : ∀ n, ‖- c n * cgoWave n x * (kSq n : ℂ)‖ ≤ wAnti3 n * ‖c n‖ := by
    intro n
    have hnorm : ‖- c n * cgoWave n x * (kSq n : ℂ)‖ = kSq n * ‖c n‖ := by
      rw [show - c n * cgoWave n x * (kSq n : ℂ)
          = -((c n * cgoWave n x) * (kSq n : ℂ)) by ring]
      rw [norm_neg, norm_mul, norm_mul, norm_cgoWave, mul_one, Complex.norm_real,
        Real.norm_eq_abs, abs_of_nonneg (hksq n)]
      ring
    rw [hnorm]
    exact mul_le_mul_of_nonneg_right (kSq_le_wAnti3 n) (norm_nonneg _)
  have hsum : Summable fun n => - c n * cgoWave n x * (kSq n : ℂ) :=
    Summable.of_norm_bounded hc hterm
  calc ‖∑' n, - c n * cgoWave n x * (kSq n : ℂ)‖
      ≤ ∑' n, ‖- c n * cgoWave n x * (kSq n : ℂ)‖ :=
        norm_tsum_le_tsum_norm hsum.norm
    _ ≤ ∑' n, wAnti3 n * ‖c n‖ := hsum.norm.tsum_le_tsum hterm hc

/-- Произведение координат `kᵢ kⱼ` уводит вес третьей степени в `WA1`:
`∑ wAnti n ‖kᵢ kⱼ c n‖ < ∞`. -/
theorem summable_weight_kMul_kMul_of_wAnti3 {c : Z3 → ℂ}
    (hc : Summable fun n => wAnti3 n * ‖c n‖) (i j : Fin 3) :
    Summable fun n => wAnti n * ‖(kVec n i : ℂ) * (kVec n j : ℂ) * c n‖ := by
  refine Summable.of_nonneg_of_le (fun n => mul_nonneg (wAnti_nonneg n) (norm_nonneg _))
    (fun n => ?_) hc
  have hkij : |kVec n i| * |kVec n j| ≤ 1 + kSq n := by
    have h1 : |kVec n i| * |kVec n j| ≤ kSq n := by
      rcases eq_or_ne i j with rfl | h
      · nlinarith [kVec_sq_le_kSq n i, sq_abs (kVec n i), abs_nonneg (kVec n i)]
      · have h2 : 2 * (|kVec n i| * |kVec n j|)
            ≤ |kVec n i| ^ 2 + |kVec n j| ^ 2 := by
          nlinarith [sq_nonneg (|kVec n i| - |kVec n j|)]
        have h3 : |kVec n i| ^ 2 + |kVec n j| ^ 2 ≤ kSq n + kSq n := by
          rw [sq_abs, sq_abs]
          exact add_le_add (kVec_sq_le_kSq n i) (kVec_sq_le_kSq n j)
        linarith [kSq_nonneg n]
    linarith [kSq_nonneg n]
  have hnorm : ‖(kVec n i : ℂ) * (kVec n j : ℂ) * c n‖
      = (|kVec n i| * |kVec n j|) * ‖c n‖ := by
    rw [norm_mul, norm_mul, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs,
      Real.norm_eq_abs]
  rw [hnorm]
  have hw1 : wAnti n * (1 + kSq n) ≤ wAnti3 n := by
    rw [wAnti, wAnti3]
    calc 4 * (1 + kSq n) ^ 2 * (1 + kSq n) = 4 * (1 + kSq n) ^ 3 := by ring
      _ ≤ 8 * (1 + kSq n) ^ 3 := by
          apply mul_le_mul_of_nonneg_right (by norm_num : (4 : ℝ) ≤ 8)
          exact pow_nonneg (by linarith [kSq_nonneg n] : (0 : ℝ) ≤ 1 + kSq n) 3
  calc wAnti n * ((|kVec n i| * |kVec n j|) * ‖c n‖)
      = (wAnti n * (|kVec n i| * |kVec n j|)) * ‖c n‖ := by ring
    _ ≤ (wAnti n * (1 + kSq n)) * ‖c n‖ := by
        apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
        exact mul_le_mul_of_nonneg_left hkij (wAnti_nonneg n)
    _ ≤ wAnti3 n * ‖c n‖ :=
        mul_le_mul_of_nonneg_right hw1 (norm_nonneg _)

-- ============================================================================
-- Шаг 10: `C^N`-машинерия для весового ряда
-- ============================================================================

/-- Семейство полилинейных отображений `v ↦ ∏ᵢ L(vᵢ)` для `L = linC n`. -/
noncomputable def linCPow (n : Z3) (k : ℕ) :
    ContinuousMultilinearMap ℝ (fun _ : Fin k => X) ℂ :=
  (ContinuousMultilinearMap.mkPiAlgebra ℝ (Fin k) ℂ).compContinuousLinearMap
    (fun _ => linC n)

/-- Рекурсия `linCPow`: первый аргумент выносится множителем. -/
theorem linCPow_succ_apply (n : Z3) (k : ℕ) (m : Fin (k + 1) → X) :
    linCPow n (k + 1) m = linC n (m 0) * linCPow n k (Fin.tail m) := by
  rw [linCPow, ContinuousMultilinearMap.compContinuousLinearMap_apply,
    ContinuousMultilinearMap.mkPiAlgebra_apply, Fin.prod_univ_succ]
  rfl

/-- Норма `linCPow` не превосходит `‖linC n‖^k`. -/
theorem norm_linCPow_le (n : Z3) (k : ℕ) : ‖linCPow n k‖ ≤ ‖linC n‖ ^ k := by
  have h := ContinuousMultilinearMap.norm_compContinuousLinearMap_le
    (ContinuousMultilinearMap.mkPiAlgebra ℝ (Fin k) ℂ) (fun _ : Fin k => linC n)
  refine h.trans ?_
  rw [ContinuousMultilinearMap.norm_mkPiAlgebra, one_mul]
  simp

/-- `‖linC n‖ ≤ 3 (1 + |k|²)`. -/
theorem norm_linC_le_three (n : Z3) : ‖linC n‖ ≤ 3 * (1 + kSq n) := by
  rw [linC]
  calc ‖Complex.I • (Complex.ofRealCLM.comp (kCLM n))‖
      = ‖Complex.ofRealCLM.comp (kCLM n)‖ := by rw [norm_smul, Complex.norm_I, one_mul]
    _ ≤ ‖Complex.ofRealCLM‖ * ‖kCLM n‖ := ContinuousLinearMap.opNorm_comp_le _ _
    _ = ‖kCLM n‖ := by rw [Complex.ofRealCLM_norm, one_mul]
    _ ≤ 3 * (1 + kSq n) := norm_kCLM_le_three n

/-- **Итерированные производные плоской волны**: `k`-я производная
`cgoWave n` равна `cgoWave n x • linCPow n k`. -/
theorem iteratedFDeriv_cgoWave_eq (n : Z3) (k : ℕ) (x : X) :
    iteratedFDeriv ℝ k (cgoWave n) x = (cgoWave n x) • linCPow n k := by
  induction k generalizing x with
  | zero =>
      rw [iteratedFDeriv_zero_eq_comp]
      ext m
      simp [linCPow]
  | succ k ih =>
      rw [iteratedFDeriv_succ_eq_comp_left]
      simp only [Function.comp_apply]
      rw [show iteratedFDeriv ℝ k (cgoWave n) = fun y => (cgoWave n y) • linCPow n k from
        funext ih]
      rw [fderiv_smul_const (hasFDerivAt_cgoWave n x).differentiableAt]
      rw [(hasFDerivAt_cgoWave n x).fderiv]
      ext m
      rw [continuousMultilinearCurryLeftEquiv_symm_apply]
      simp only [ContinuousLinearMap.smulRight_apply, smul_apply, dWave]
      rw [linCPow_succ_apply]
      ring

/-- Оценка итерированных производных плоской волны:
`‖D^k (cgoWave n)‖ ≤ (3 (1 + |k|²))^k`. -/
theorem norm_iteratedFDeriv_cgoWave_le (n : Z3) (k : ℕ) (x : X) :
    ‖iteratedFDeriv ℝ k (cgoWave n) x‖ ≤ (3 * (1 + kSq n)) ^ k := by
  rw [iteratedFDeriv_cgoWave_eq, norm_smul, norm_cgoWave, one_mul]
  exact (norm_linCPow_le n k).trans
    (pow_le_pow_left₀ (norm_nonneg _) (norm_linC_le_three n) k)

/-- Оценка итерированных производных слагаемого `c n * cgoWave n`. -/
theorem norm_iteratedFDeriv_const_mul_cgoWave_le (c : Z3 → ℂ) (n : Z3) (k : ℕ) (x : X) :
    ‖iteratedFDeriv ℝ k (fun y => c n * cgoWave n y) x‖
      ≤ ‖c n‖ * (3 * (1 + kSq n)) ^ k := by
  have hfun : (fun y => c n * cgoWave n y)
      = ((c n • ContinuousLinearMap.id ℝ ℂ : ℂ →L[ℝ] ℂ)) ∘ (cgoWave n) := by
    funext y
    simp [smul_eq_mul]
  rw [hfun, ContinuousLinearMap.iteratedFDeriv_comp_left _
    ((contDiff_cgoWave n).contDiffAt) (WithTop.coe_le_coe.mpr le_top)]
  calc ‖(c n • ContinuousLinearMap.id ℝ ℂ).compContinuousMultilinearMap
        (iteratedFDeriv ℝ k (cgoWave n) x)‖
      ≤ ‖(c n • ContinuousLinearMap.id ℝ ℂ : ℂ →L[ℝ] ℂ)‖ *
          ‖iteratedFDeriv ℝ k (cgoWave n) x‖ :=
        ContinuousLinearMap.norm_compContinuousMultilinearMap_le _ _
    _ = ‖c n‖ * ‖iteratedFDeriv ℝ k (cgoWave n) x‖ := by
        rw [norm_smul, ContinuousLinearMap.norm_id, mul_one]
    _ ≤ ‖c n‖ * (3 * (1 + kSq n)) ^ k := by
        gcongr
        exact norm_iteratedFDeriv_cgoWave_le n k x

/-- **`C^N`-гладкость весового ряда** из суммируемых мажорант итерированных
производных: если `∑ ‖c n‖ (3 (1 + |k|²))^k < ∞` для всех `k ≤ N`, то
`evalCGOSeries c` принадлежит классу `C^N`. -/
theorem contDiff_evalCGOSeries_of_deriv_summable {c : Z3 → ℂ} {N : ℕ∞}
    (hc : ∀ k : ℕ, (k : ℕ∞) ≤ N → Summable fun n => ‖c n‖ * (3 * (1 + kSq n)) ^ k) :
    ContDiff ℝ N (evalCGOSeries c) := by
  refine contDiff_tsum (f := fun n (y : X) => c n * cgoWave n y)
    (v := fun k n => ‖c n‖ * (3 * (1 + kSq n)) ^ k) (N := N)
    (fun n => ?_) (fun k hk => hc k hk) (fun k n x _ => ?_)
  · exact ((contDiff_cgoWave n).const_smul (c n)).of_le (WithTop.coe_le_coe.mpr le_top)
  · exact norm_iteratedFDeriv_const_mul_cgoWave_le c n k x

-- ============================================================================
-- Шаг 11: неустранимость блокера `p_ζ ∉ WA1`
-- ============================================================================

/-- Символ `p_ζ` неограничен по модулю (на оси `n = (N, 0, 0)` вещественная
часть равна `-|k|²`). -/
theorem exists_cgoSymbol_norm_gt (τ : ℝ) (C : ℝ) :
    ∃ n : Z3, C < ‖cgoSymbol τ n‖ := by
  obtain ⟨N, hN⟩ := exists_nat_gt (max C 0 + 1)
  refine ⟨((N : ℤ), 0, 0), ?_⟩
  have hre : (cgoSymbol τ ((N : ℤ), 0, 0)).re = -((N : ℝ) + 1 / 2) ^ 2 := by
    rw [cgoSymbol_re, Fin.sum_univ_three, kVec_zero, kVec_one, kVec_two]
    norm_num
  have habs : |(cgoSymbol τ ((N : ℤ), 0, 0)).re|
      ≤ ‖cgoSymbol τ ((N : ℤ), 0, 0)‖ := Complex.abs_re_le_norm _
  have hN0 : (0 : ℝ) ≤ (N : ℝ) := Nat.cast_nonneg N
  have hN' : max C 0 + 1 < (N : ℝ) := hN
  have hsq : max C 0 < ((N : ℝ) + 1 / 2) ^ 2 := by nlinarith
  have h1 : max C 0 < ‖cgoSymbol τ ((N : ℤ), 0, 0)‖ := by
    rw [hre, abs_neg, abs_of_nonneg (sq_nonneg _)] at habs
    linarith
  exact (le_max_left C 0).trans_lt h1

/-- **Неустранимость блокера**: умножение на символ `p_ζ` не является
ограниченным оператором на весовом `ℓ¹` `WA1`.

Доказательство: если бы константа `C` существовала, то на дельта-последовательности
в точке `n` (её весовая норма равна `wAnti n`) получилось бы
`wAnti n ‖p_ζ(n)‖ ≤ C wAnti n`, то есть `‖p_ζ(n)‖ ≤ C` для всех `n`, что
противоречит неограниченности символа. Именно поэтому порядок `τ⁻¹`
неймановской цепочки нельзя улучшить до `τ⁻³` средствами `WA1`-норм. -/
theorem not_exists_bound_cgoSymbol_mul (τ : ℝ) :
    ¬ ∃ C : ℝ, ∀ c : Z3 → ℂ, (Summable fun n => wAnti n * ‖c n‖) →
      (Summable fun n => wAnti n * ‖cgoSymbol τ n * c n‖) ∧
      (∑' n, wAnti n * ‖cgoSymbol τ n * c n‖
        ≤ C * ∑' n, wAnti n * ‖c n‖) := by
  rintro ⟨C, hC⟩
  obtain ⟨n, hn⟩ := exists_cgoSymbol_norm_gt τ C
  let c : Z3 → ℂ := fun m => if m = n then 1 else 0
  have hc : Summable fun m => wAnti m * ‖c m‖ :=
    (hasSum_single (f := fun m => wAnti m * ‖c m‖) n (fun b hb => by simp [c, hb])).summable
  obtain ⟨-, hle⟩ := hC c hc
  have h1 : (∑' m, wAnti m * ‖c m‖) = wAnti n := by
    rw [tsum_eq_single n (fun b hb => by simp [c, hb])]
    simp [c]
  have h2 : (∑' m, wAnti m * ‖cgoSymbol τ m * c m‖) = wAnti n * ‖cgoSymbol τ n‖ := by
    rw [tsum_eq_single n (fun b hb => by simp [c, hb])]
    simp [c]
  rw [h1, h2] at hle
  have hw : 0 < wAnti n := wAnti_pos n
  have : ‖cgoSymbol τ n‖ ≤ C :=
    (mul_le_mul_iff_of_pos_right hw).mp (by simpa [mul_comm] using hle)
  linarith

/-- **Множитель `(I kᵢ)/p_ζ` не убывает по τ**: для каждого `τ ≥ 1` найдётся
частота `n` с `1/2 ≤ ‖(I kᵢ)/p_ζ‖`. Это вторая половина объяснения блокера:
даже при наличии весов всех порядков нельзя получить лишнюю степень `τ⁻¹`
из неймановской цепочки, потому что на частотах `|k| ~ 2τ` (где вещественная
часть `p_ζ` сокращается) множитель имеет порядок единицы. -/
theorem exists_cgoDivGradMul_ge_half (τ : ℝ) (hτ : 1 ≤ τ) :
    ∃ (i : Fin 3) (n : Z3), 1 / 2 ≤ ‖cgoDivGradMul τ i n‖ := by
  have hτ0 : 0 < τ := by linarith
  set m : ℕ := ⌈2 * τ⌉₊ with hm
  have hm2 : 2 * τ ≤ (m : ℝ) := Nat.le_ceil _
  have hm1 : (m : ℝ) < 2 * τ + 1 := Nat.ceil_lt_add_one (by linarith)
  have hm0 : (0 : ℝ) ≤ (m : ℝ) := Nat.cast_nonneg m
  let n : Z3 := ((0 : ℤ), -(m : ℤ), 0)
  have hk0 : kVec n 0 = 1 / 2 := by simp [n]
  have hk1 : kVec n 1 = -(m : ℝ) := by simp [n]
  have hk2 : kVec n 2 = 0 := by simp [n]
  have hn21 : (n.2.1 : ℝ) = -(m : ℝ) := by simp [n]
  have hre : (cgoSymbol τ n).re = -(m : ℝ) * ((m : ℝ) - 2 * τ) - 1 / 4 := by
    rw [cgoSymbol_re, Fin.sum_univ_three, hk0, hk1, hk2, hn21]
    ring
  have him : (cgoSymbol τ n).im = τ := by
    rw [cgoSymbol_im]
    simp [n]
  have hmτ : (0 : ℝ) ≤ (m : ℝ) - 2 * τ := by linarith
  have hre_le : (cgoSymbol τ n).re ≤ -1 / 4 := by
    rw [hre]
    nlinarith
  have hre_abs : |(cgoSymbol τ n).re| ≤ (m : ℝ) + 1 / 4 := by
    rw [abs_of_neg (by linarith), hre]
    have hle : (m : ℝ) * ((m : ℝ) - 2 * τ) ≤ (m : ℝ) * 1 :=
      mul_le_mul_of_nonneg_left (by linarith) hm0
    nlinarith
  have hnorm : ‖cgoSymbol τ n‖ ≤ (m : ℝ) + 1 / 4 + τ := by
    have h1 : ‖cgoSymbol τ n‖
        ≤ |(cgoSymbol τ n).re| + |(cgoSymbol τ n).im| := by
      have hsq : ‖cgoSymbol τ n‖ ^ 2
          ≤ (|(cgoSymbol τ n).re| + |(cgoSymbol τ n).im|) ^ 2 := by
        rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
        nlinarith [sq_abs (cgoSymbol τ n).re, sq_abs (cgoSymbol τ n).im,
          abs_nonneg (cgoSymbol τ n).re, abs_nonneg (cgoSymbol τ n).im]
      calc ‖cgoSymbol τ n‖ = Real.sqrt (‖cgoSymbol τ n‖ ^ 2) :=
            (Real.sqrt_sq (norm_nonneg _)).symm
        _ ≤ Real.sqrt ((|(cgoSymbol τ n).re| + |(cgoSymbol τ n).im|) ^ 2) :=
            Real.sqrt_le_sqrt hsq
        _ = |(cgoSymbol τ n).re| + |(cgoSymbol τ n).im| := Real.sqrt_sq (by positivity)
    rw [him, abs_of_pos hτ0] at h1
    linarith
  have hnorm_pos : 0 < ‖cgoSymbol τ n‖ := by
    have : τ ≤ ‖cgoSymbol τ n‖ := cgoSymbol_norm_ge_tau τ hτ n
    linarith
  have hge : (1 / 2 : ℝ) ≤ (m : ℝ) / ‖cgoSymbol τ n‖ := by
    rw [le_div_iff₀ hnorm_pos]
    nlinarith
  refine ⟨1, n, ?_⟩
  rw [cgoDivGradMul]
  have hnorm_eq : ‖Complex.I * (kVec n 1 : ℂ) / cgoSymbol τ n‖
      = (m : ℝ) / ‖cgoSymbol τ n‖ := by
    rw [norm_div, norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs,
      hk1, abs_neg, abs_of_nonneg hm0]
  rw [hnorm_eq]
  exact hge

-- ============================================================================
-- Шаг 10: порядок `τ⁻³` второй амплитуды и контрпример
-- ============================================================================

/-- Обращение CGO-символа действует на функцию-представитель умножением на
`p_ζ⁻¹`: `(T_ζ v)(n) = p_ζ(n)⁻¹ v(n)`. -/
theorem cgoInvWA_apply_eq (τ : ℝ) (hτ : 1 ≤ τ) (v : WA1) (n : Z3) :
    (cgoInvWA τ hτ v : Z3 → ℂ) n = (cgoSymbol τ n)⁻¹ * v n := by
  rw [cgoInvWA_apply, coeff_apply]
  have hw : (↑(wAnti n) : ℂ) * ↑((wAnti n)⁻¹) = 1 := by
    rw [← Complex.ofReal_mul, mul_inv_cancel₀ (wAnti_pos n).ne', Complex.ofReal_one]
  calc wAnti n * ((cgoSymbol τ n)⁻¹ * (↑((wAnti n)⁻¹) * v n))
      = (cgoSymbol τ n)⁻¹ * (↑(wAnti n) * ↑((wAnti n)⁻¹)) * v n := by ring
    _ = (cgoSymbol τ n)⁻¹ * v n := by rw [hw]; ring

/-- Действие `TW` на функцию-представитель покомпонентно. -/
theorem TW_apply_eq (τ : ℝ) (hτ : 1 ≤ τ) (v : WA4) (k : Fin 4) (n : Z3) :
    (TW τ hτ v k : Z3 → ℂ) n = (cgoSymbol τ n)⁻¹ * v k n :=
  cgoInvWA_apply_eq τ hτ (v k) n

/-- `TW` линейно по скалярному множителю. -/
theorem cgoInvWA_smul (τ : ℝ) (hτ : 1 ≤ τ) (a : ℂ) (u : WA1) :
    cgoInvWA τ hτ (a • u) = a • cgoInvWA τ hτ u := by
  apply lp.ext
  funext n
  rw [cgoInvWA_apply_eq]
  simp only [lp.coeFn_smul, Pi.smul_apply, smul_eq_mul]
  rw [cgoInvWA_apply_eq]
  ring

/-- `TW` линейно по скалярному множителю. -/
theorem TW_smul (τ : ℝ) (hτ : 1 ≤ τ) (a : ℂ) (v : WA4) :
    TW τ hτ (a • v) = a • TW τ hτ v := by
  funext k
  exact cgoInvWA_smul τ hτ a (v k)

/-- Одиночная компонента 4-вектора: ненулевая только в `k = 0`. -/
def single (u : WA1) : WA4 := fun k => if k = 0 then u else 0

/-- `TW` переводит одиночную компоненту в одиночную. -/
theorem TW_single (τ : ℝ) (hτ : 1 ≤ τ) (u : WA1) :
    TW τ hτ (single u) = single (cgoInvWA τ hτ u) := by
  funext k
  rw [TW]
  by_cases h : k = 0
  · simp [single, h]
  · simp [single, h, cgoInvWA_zero]

/-- Одиночная компонента от нуля равна нулю. -/
theorem single_zero : single (0 : WA1) = 0 := by
  funext k
  by_cases h : k = 0
  · simp [single, h]
  · simp [single, h]

/-- Одиночная компонента линейна по скалярному множителю. -/
theorem single_smul (a : ℂ) (u : WA1) : single (a • u) = a • single u := by
  funext k
  by_cases h : k = 0
  · simp [single, h]
  · simp [single, h]

/-- Свёртка с нулевым ядром равна нулю. -/
theorem convWA_zero_kernel (h : Summable fun p => wPer p * ‖(0 : Z3 → ℂ) p‖)
    (u : WA1) : convWA 0 h u = 0 := by
  apply lp.ext
  funext n
  show wAnti n * convPerAnti 0 (coeff u) n = 0
  simp [convPerAnti]

/-- Свёртка с дельтой `D δ₀` есть умножение на `D`. -/
theorem convWA_delta (D : ℂ)
    (hD : Summable fun p => wPer p * ‖(fun p : Z3 => if p = 0 then D else 0) p‖)
    (u : WA1) :
    convWA (fun p : Z3 => if p = 0 then D else 0) hD u = D • u := by
  apply lp.ext
  funext n
  show wAnti n * convPerAnti (fun p : Z3 => if p = 0 then D else 0) (coeff u) n = (D • u) n
  have hconv : convPerAnti (fun p : Z3 => if p = 0 then D else 0) (coeff u) n
      = D * coeff u n := by
    rw [convPerAnti, tsum_eq_single 0]
    · simp
    · intro b hb
      simp [hb]
  rw [hconv, coeff_apply]
  simp only [lp.coeFn_smul, Pi.smul_apply, smul_eq_mul]
  have hw : (↑(wAnti n) : ℂ) * ↑((wAnti n)⁻¹) = 1 := by
    rw [← Complex.ofReal_mul, mul_inv_cancel₀ (wAnti_pos n).ne', Complex.ofReal_one]
  calc wAnti n * (D * (↑((wAnti n)⁻¹) * u n))
      = D * (↑(wAnti n) * ↑((wAnti n)⁻¹)) * u n := by ring
    _ = D * u n := by rw [hw]; ring


/-- Дельта-коэффициент в `WA1`: функция-представитель равна `δ₀`. -/
noncomputable def deltaWA1 : WA1 :=
  toWA1 (fun n => if n = 0 then (wAnti 0)⁻¹ else 0) (by
    apply summable_of_ne_finset_zero (s := {0})
    intro n hn
    rw [ite_eq_right (by simpa using hn)]
    simp)

/-- Значения дельта-коэффициента: `δ₀(n)` равно единице при `n = 0`. -/
theorem deltaWA1_apply (n : Z3) : (deltaWA1 : Z3 → ℂ) n = if n = 0 then 1 else 0 := by
  change (↑(wAnti n) : ℂ) * (if n = 0 then ((wAnti 0)⁻¹ : ℂ) else 0)
    = if n = 0 then 1 else 0
  by_cases hn : n = 0
  · subst hn
    have hw : (↑(wAnti 0) : ℂ) * ↑((wAnti 0)⁻¹) = 1 := by
      rw [← Complex.ofReal_mul, mul_inv_cancel₀ (wAnti_pos 0).ne', Complex.ofReal_one]
    simpa using hw
  · simp [hn]

/-- Норма дельта-коэффициента равна единице. -/
theorem norm_deltaWA1 : ‖deltaWA1‖ = 1 := by
  rw [norm_WA1_eq_tsum]
  simp only [deltaWA1_apply]
  rw [tsum_eq_single 0]
  · simp
  · intro b hb
    simp [hb]

/-- Тройное обращение символа на дельте: `(T_ζ³ δ)(n) = p_ζ(n)⁻³ δ(n)`. -/
theorem cgoInvWA_three_delta_apply (τ : ℝ) (hτ : 1 ≤ τ) (n : Z3) :
    (cgoInvWA τ hτ (cgoInvWA τ hτ (cgoInvWA τ hτ deltaWA1)) : Z3 → ℂ) n
      = (cgoSymbol τ n)⁻¹ ^ 3 * (if n = 0 then 1 else 0) := by
  rw [cgoInvWA_apply_eq, cgoInvWA_apply_eq, cgoInvWA_apply_eq, deltaWA1_apply]
  ring

/-- Норма тройного обращения символа на дельте: `‖T_ζ³ δ‖ = ‖p_ζ(0)⁻¹‖³`. -/
theorem norm_cgoInvWA_three_delta (τ : ℝ) (hτ : 1 ≤ τ) :
    ‖cgoInvWA τ hτ (cgoInvWA τ hτ (cgoInvWA τ hτ deltaWA1))‖
      = ‖(cgoSymbol τ 0)⁻¹‖ ^ 3 := by
  rw [norm_WA1_eq_tsum]
  simp only [cgoInvWA_three_delta_apply]
  rw [tsum_eq_single 0]
  · simp [norm_pow]
  · intro b hb
    simp [hb]

/-- Одиночная компонента `k = 0` не меняется под `TW` на дельте. -/
theorem TW_delta_apply (τ : ℝ) (hτ : 1 ≤ τ) (n : Z3) :
    (TW τ hτ (fun _ => deltaWA1) 0 : Z3 → ℂ) n
      = (cgoSymbol τ n)⁻¹ * (if n = 0 then 1 else 0) := by
  rw [TW_apply_eq, deltaWA1_apply]


/-- Вспомогательные данные контрпримера: `A = 0`. -/
def AExample : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ := fun _ _ _ _ => 0

/-- Вспомогательные данные контрпримера: `M₀ = 0`. -/
def MExample : Fin 4 → Fin 4 → Z3 → ℂ := fun _ _ _ => 0

/-- Вспомогательные данные контрпримера: `dA = 99/16 · δ₀` в компоненте `(0, 0, 0)`. -/
def dAExample : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ :=
  fun i k j p => if i = 0 ∧ k = 0 ∧ j = 0 ∧ p = 0 then (99 / 16 : ℂ) else 0

/-- Вспомогательная правая часть контрпримера: `f = δ₀ e₀`. -/
noncomputable def fExample : WA4 := fun k => if k = 0 then deltaWA1 else 0

/-- Значение `dAExample` в компоненте `(0, 0, 0)`: дельта с коэффициентом `99/16`. -/
theorem dAExample_zero_zero_zero :
    dAExample 0 0 0 = fun p : Z3 => if p = 0 then (99 / 16 : ℂ) else 0 := by
  funext p
  simp [dAExample]

/-- `dAExample` равен нулю во всех остальных компонентах. -/
theorem dAExample_eq_zero_of_ne {i : Fin 3} {k : Fin 4} {j : Fin 4}
    (h : ¬ (i = 0 ∧ k = 0 ∧ j = 0)) : dAExample i k j = 0 := by
  funext p
  have hp : ¬ (i = 0 ∧ k = 0 ∧ j = 0 ∧ p = 0) :=
    fun hp => h ⟨hp.1, hp.2.1, hp.2.2.1⟩
  simp [dAExample, hp]

/-- Суммируемость `AExample`. -/
theorem hAExample : ∀ i k j, Summable fun p => wPer p * ‖AExample i k j p‖ := by
  intro i k j
  simp [AExample]

/-- Суммируемость `MExample`. -/
theorem hMExample : ∀ k j, Summable fun p => wPer p * ‖MExample k j p‖ := by
  intro k j
  simp [MExample]

/-- Суммируемость `dAExample`. -/
theorem hdAExample : ∀ i k j, Summable fun p => wPer p * ‖dAExample i k j p‖ := by
  intro i k j
  by_cases h : i = 0 ∧ k = 0 ∧ j = 0
  · obtain ⟨rfl, rfl, rfl⟩ := h
    rw [dAExample_zero_zero_zero]
    apply summable_of_ne_finset_zero (s := {0})
    intro n hn
    have hn0 : n ≠ 0 := by simpa using hn
    show wPer n * ‖(if n = 0 then (99 / 16 : ℂ) else 0)‖ = 0
    rw [ite_eq_right hn0]
    simp
  · rw [dAExample_eq_zero_of_ne h]
    simp

/-- Весовая норма `AExample` равна нулю. -/
theorem coefSum3_AExample : coefSum3 AExample = 0 := by
  simp [coefSum3, AExample]

/-- Весовая норма `MExample` равна нулю. -/
theorem coefSum_MExample : coefSum MExample = 0 := by
  simp [coefSum, MExample]

/-- Весовая норма `dAExample` равна `99/4` (ровно столько допускает `hτbig`
при `τ = 100`). -/
theorem coefSum3_dAExample : coefSum3 dAExample = 99 / 4 := by
  unfold coefSum3
  have h0 : ∀ i : Fin 3, ∀ k : Fin 4, ∀ j : Fin 4,
      (∑' p, wPer p * ‖dAExample i k j p‖)
        = if i = 0 ∧ k = 0 ∧ j = 0 then (99 / 4 : ℝ) else 0 := by
    intro i k j
    by_cases h : i = 0 ∧ k = 0 ∧ j = 0
    · obtain ⟨rfl, rfl, rfl⟩ := h
      rw [ite_eq_left ⟨rfl, rfl, rfl⟩]
      rw [dAExample_zero_zero_zero]
      have hw : (99 / 4 : ℝ) = wPer 0 * ‖(99 / 16 : ℂ)‖ := by
        have hp0 : (∑ i : Fin 3, pVec 0 i ^ 2) = 0 := by
          rw [Fin.sum_univ_three, pVec_zero, pVec_one, pVec_two]
          norm_num
        rw [wPer]
        simp only [hp0, add_zero]
        norm_num
      rw [hw, tsum_eq_single 0]
      · simp
      · intro b hb
        simp [hb]
    · rw [ite_eq_right h, dAExample_eq_zero_of_ne h]
      simp
  simp only [h0]
  rw [Finset.sum_eq_single (0 : Fin 3)]
  · rw [Finset.sum_eq_single (0 : Fin 4)]
    · rw [Finset.sum_eq_single (0 : Fin 4)]
      · simp
      · intro j hj hj0
        simp [hj0]
      · intro h
        exact absurd (Finset.mem_univ _) h
    · intro k hk hk0
      simp [hk0]
    · intro h
      exact absurd (Finset.mem_univ _) h
  · intro i hi hi0
    simp [hi0]
  · intro h
    exact absurd (Finset.mem_univ _) h

/-- Норма `fExample` равна единице. -/
theorem norm_fExample : ‖fExample‖ = 1 := by
  apply le_antisymm
  · refine (pi_norm_le_iff_of_nonneg (by norm_num)).mpr fun k => ?_
    by_cases h : k = 0
    · simp [fExample, h, norm_deltaWA1]
    · simp [fExample, h]
  · have h := norm_le_pi_norm fExample 0
    simpa [fExample, norm_deltaWA1] using h


/-- Свёртка нулевого ядра: вариант с явным равенством ядра нулю. -/
theorem convWA_eq_zero_of_eq_zero {m : Z3 → ℂ} (hm : m = 0)
    (h : Summable fun p => wPer p * ‖m p‖) (u : WA1) : convWA m h u = 0 := by
  subst hm
  exact convWA_zero_kernel h u

/-- Свёртка с дельтой: вариант с явным равенством ядра дельте. -/
theorem convWA_delta_of_eq (D : ℂ) {m : Z3 → ℂ}
    (hm : m = fun p : Z3 => if p = 0 then D else 0)
    (h : Summable fun p => wPer p * ‖m p‖) (u : WA1) : convWA m h u = D • u := by
  subst hm
  exact convWA_delta D h u

/-- При `A = 0` и `M₀ = 0` оператор переноса равен `-T_ζ` от свёрточной части. -/
theorem driftK_eq_neg_TW (hτ : 1 ≤ (100 : ℝ)) (R : WA4) :
    driftK AExample dAExample MExample hAExample hdAExample hMExample 100 hτ R
      = - TW 100 hτ (fun k => ∑ i, ∑ j,
          convWA (dAExample i k j) (hdAExample i k j) (R j)) := by
  unfold driftK
  have h1 : driftOpWA AExample hAExample 100 hτ R = 0 := by
    funext k
    simp only [driftOpWA]
    apply Finset.sum_eq_zero
    intro i _
    have h0 : (∑ j, convWA (AExample i k j) (hAExample i k j) (R j)) = 0 := by
      apply Finset.sum_eq_zero
      intro j _
      exact convWA_eq_zero_of_eq_zero (by rfl) (hAExample i k j) (R j)
    rw [h0, map_zero]
  have h2 : Mop MExample hMExample R = 0 := by
    funext k
    simp only [Mop]
    apply Finset.sum_eq_zero
    intro j _
    exact convWA_eq_zero_of_eq_zero (by rfl) (hMExample k j) (R j)
  rw [h1, h2, TW_zero]
  abel

/-- Свёрточная часть в компоненте `k = 0`: только `(i, j) = (0, 0)` даёт вклад. -/
theorem star_dAExample (R : WA4) :
    (∑ i : Fin 3, ∑ j : Fin 4,
        convWA (dAExample i 0 j) (hdAExample i 0 j) (R j))
      = (99 / 16 : ℂ) • R 0 := by
  rw [Finset.sum_eq_single (0 : Fin 3)]
  · rw [Finset.sum_eq_single (0 : Fin 4)]
    · exact convWA_delta_of_eq (99 / 16) dAExample_zero_zero_zero (hdAExample 0 0 0) (R 0)
    · intro j hj hj0
      exact convWA_eq_zero_of_eq_zero (dAExample_eq_zero_of_ne (by simp [hj0]))
        (hdAExample 0 0 j) (R j)
    · intro h
      exact absurd (Finset.mem_univ _) h
  · intro i hi hi0
    apply Finset.sum_eq_zero
    intro j _
    exact convWA_eq_zero_of_eq_zero (dAExample_eq_zero_of_ne (by simp [hi0]))
      (hdAExample i 0 j) (R j)
  · intro h
    exact absurd (Finset.mem_univ _) h

/-- Свёрточная часть в компоненте `k ≠ 0` равна нулю. -/
theorem star_dAExample_eq_zero {k : Fin 4} (hk : k ≠ 0) (R : WA4) :
    (∑ i : Fin 3, ∑ j : Fin 4,
        convWA (dAExample i k j) (hdAExample i k j) (R j)) = 0 := by
  apply Finset.sum_eq_zero
  intro i _
  apply Finset.sum_eq_zero
  intro j _
  exact convWA_eq_zero_of_eq_zero (dAExample_eq_zero_of_ne (by simp [hk]))
    (hdAExample i k j) (R j)

/-- Численная часть контрпримера: `(1/4) τ⁻³ < (99/16)² ‖p_ζ(0)⁻¹‖³`
при `τ = 100`. -/
theorem counterexample_numeric :
    (1 / 4 : ℝ) * ((100 : ℝ) ^ 3)⁻¹
      < (99 / 16 : ℝ) ^ 2 * ‖(cgoSymbol 100 0)⁻¹‖ ^ 3 := by
  have hp2 : ‖cgoSymbol 100 0‖ ^ 2 = 160001 / 16 := by
    rw [show cgoSymbol 100 0 = -1 / 4 + 100 * Complex.I by
      apply Complex.ext
      · rw [cgoSymbol_re]
        rw [Fin.sum_univ_three, kVec_zero, kVec_one, kVec_two]
        norm_num
      · rw [cgoSymbol_im]
        norm_num]
    rw [show (-1 / 4 + 100 * Complex.I : ℂ)
        = ((-1 / 4 : ℝ) + (100 : ℝ) * Complex.I) by push_cast; ring]
    rw [Complex.norm_add_mul_I, div_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  have hlt : ‖cgoSymbol 100 0‖ < 401 / 4 := by
    have h : ‖cgoSymbol 100 0‖ = Real.sqrt (160001 / 16) := by
      rw [← hp2]
      exact (Real.sqrt_sq (norm_nonneg _)).symm
    rw [h, Real.sqrt_div (by norm_num)]
    have h2 : Real.sqrt (160001 : ℝ) < 401 := by
      rw [Real.sqrt_lt' (by norm_num)]
      norm_num
    have h4 : Real.sqrt (16 : ℝ) = 4 := by norm_num
    rw [h4]
    exact div_lt_div_of_pos_right h2 (by norm_num)
  have hcube : ‖cgoSymbol 100 0‖ ^ 3 < (401 / 4 : ℝ) ^ 3 := by
    exact pow_lt_pow_left₀ hlt (norm_nonneg _) (by norm_num : (3 : ℕ) ≠ 0)
  have hp0 : 0 < ‖cgoSymbol 100 0‖ :=
    norm_pos_iff.mpr (cgoSymbol_ne_zero 100 (by norm_num) 0)
  have hinv : ((401 / 4 : ℝ) ^ 3)⁻¹ < (‖cgoSymbol 100 0‖ ^ 3)⁻¹ :=
    (inv_lt_inv₀ (by positivity) (pow_pos hp0 3)).mpr hcube
  have hnorm3 : ‖(cgoSymbol 100 0)⁻¹‖ ^ 3 = (‖cgoSymbol 100 0‖ ^ 3)⁻¹ := by
    rw [norm_inv, ← inv_pow]
  rw [hnorm3]
  calc (1 / 4 : ℝ) * ((100 : ℝ) ^ 3)⁻¹
      < (99 / 16 : ℝ) ^ 2 * ((401 / 4 : ℝ) ^ 3)⁻¹ := by norm_num
    _ < (99 / 16 : ℝ) ^ 2 * (‖cgoSymbol 100 0‖ ^ 3)⁻¹ := by
        apply mul_lt_mul_of_pos_left hinv
        norm_num

/-- **Контрпример к порядку `τ⁻³` второй амплитуды.**

При `τ = 100`, `dA = (99/16) δ₀` (одна компонента), `A = M₀ = 0`,
`f = δ₀ e₀` вторая амплитуда `a₂ = -K a₁` имеет норму не меньше
`(99/16)² ‖p_ζ(0)⁻¹‖³ > (1/4) τ⁻³ ‖f‖`. Значит, гипотеза `hAmp2`
в `wkb3_remainder_bound` не выводится из остальных гипотез: порядок
`τ⁻³` для второй амплитуды неустранимо требует дополнительной
структуры (например, весовой суммируемости свёрток в весе 3). -/
theorem wkbAmp2_counterexample :
    (1 / 4) * ((100 : ℝ) ^ 3)⁻¹ * ‖fExample‖
      < ‖wkbAmp2 AExample dAExample MExample hAExample hdAExample hMExample
          100 (by norm_num) fExample‖ := by
  have hτ : (1 : ℝ) ≤ 100 := by norm_num
  have ha0 : wkbAmp0 100 hτ fExample 0 = cgoInvWA 100 hτ deltaWA1 := by
    show cgoInvWA 100 hτ (fExample 0) = cgoInvWA 100 hτ deltaWA1
    rw [show fExample 0 = deltaWA1 by simp [fExample]]
  have ha1 : wkbAmp1 AExample dAExample MExample hAExample hdAExample hMExample
        100 hτ fExample 0
      = (99 / 16 : ℂ) • cgoInvWA 100 hτ (cgoInvWA 100 hτ deltaWA1) := by
    have hTW : wkbAmp1 AExample dAExample MExample hAExample hdAExample hMExample
        100 hτ fExample
        = TW 100 hτ (fun k => ∑ i, ∑ j,
            convWA (dAExample i k j) (hdAExample i k j) (wkbAmp0 100 hτ fExample j)) := by
      show - driftK AExample dAExample MExample hAExample hdAExample hMExample 100 hτ
          (wkbAmp0 100 hτ fExample) = _
      rw [driftK_eq_neg_TW]
      abel
    rw [hTW]
    have hb : (fun k => ∑ i, ∑ j,
        convWA (dAExample i k j) (hdAExample i k j) (wkbAmp0 100 hτ fExample j)) 0
        = (99 / 16 : ℂ) • cgoInvWA 100 hτ deltaWA1 := by
      simpa [ha0] using star_dAExample (wkbAmp0 100 hτ fExample)
    show cgoInvWA 100 hτ ((fun k => ∑ i, ∑ j,
        convWA (dAExample i k j) (hdAExample i k j) (wkbAmp0 100 hτ fExample j)) 0)
      = (99 / 16 : ℂ) • cgoInvWA 100 hτ (cgoInvWA 100 hτ deltaWA1)
    rw [hb, cgoInvWA_smul]
  have ha2 : wkbAmp2 AExample dAExample MExample hAExample hdAExample hMExample
        100 hτ fExample 0
      = ((99 / 16 : ℂ) ^ 2) •
          cgoInvWA 100 hτ (cgoInvWA 100 hτ (cgoInvWA 100 hτ deltaWA1)) := by
    have hTW : wkbAmp2 AExample dAExample MExample hAExample hdAExample hMExample
        100 hτ fExample
        = TW 100 hτ (fun k => ∑ i, ∑ j,
            convWA (dAExample i k j) (hdAExample i k j)
              (wkbAmp1 AExample dAExample MExample hAExample hdAExample hMExample
                100 hτ fExample j)) := by
      show - driftK AExample dAExample MExample hAExample hdAExample hMExample 100 hτ
          (wkbAmp1 AExample dAExample MExample hAExample hdAExample hMExample
            100 hτ fExample) = _
      rw [driftK_eq_neg_TW]
      abel
    rw [hTW]
    have hb : (fun k => ∑ i, ∑ j,
        convWA (dAExample i k j) (hdAExample i k j)
          (wkbAmp1 AExample dAExample MExample hAExample hdAExample hMExample
            100 hτ fExample j)) 0
        = (99 / 16 : ℂ) •
            ((99 / 16 : ℂ) • cgoInvWA 100 hτ (cgoInvWA 100 hτ deltaWA1)) := by
      simpa [ha1] using star_dAExample
        (wkbAmp1 AExample dAExample MExample hAExample hdAExample hMExample 100 hτ fExample)
    show cgoInvWA 100 hτ ((fun k => ∑ i, ∑ j,
        convWA (dAExample i k j) (hdAExample i k j)
          (wkbAmp1 AExample dAExample MExample hAExample hdAExample hMExample
            100 hτ fExample j)) 0)
      = ((99 / 16 : ℂ) ^ 2) •
          cgoInvWA 100 hτ (cgoInvWA 100 hτ (cgoInvWA 100 hτ deltaWA1))
    rw [hb, cgoInvWA_smul, cgoInvWA_smul, smul_smul]
    congr 1
    ring
  have hnorm : ‖wkbAmp2 AExample dAExample MExample hAExample hdAExample hMExample
        100 hτ fExample 0‖
      = (99 / 16 : ℝ) ^ 2 * ‖(cgoSymbol 100 0)⁻¹‖ ^ 3 := by
    rw [ha2, norm_smul, norm_cgoInvWA_three_delta, norm_pow]
    have hD : ((99 / 16 : ℂ)) = ((99 / 16 : ℝ) : ℂ) := by norm_num
    rw [hD, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 99 / 16)]
  rw [norm_fExample, mul_one]
  calc (1 / 4 : ℝ) * ((100 : ℝ) ^ 3)⁻¹
      < (99 / 16 : ℝ) ^ 2 * ‖(cgoSymbol 100 0)⁻¹‖ ^ 3 := counterexample_numeric
    _ = ‖wkbAmp2 AExample dAExample MExample hAExample hdAExample hMExample
          100 hτ fExample 0‖ := hnorm.symm
    _ ≤ ‖wkbAmp2 AExample dAExample MExample hAExample hdAExample hMExample
          100 hτ fExample‖ := norm_le_pi_norm _ 0

/-- Гипотезы малости для данных контрпримера выполнены при `τ = 100`. -/
theorem counterexample_hypotheses :
    4 * coefSum3 AExample ≤ 1 / 4 ∧
      4 * (coefSum3 dAExample + coefSum MExample) + 1 ≤ 100 := by
  rw [coefSum3_AExample, coefSum3_dAExample, coefSum_MExample]
  norm_num

/-- **Гипотеза `hAmp2` не выводится** из остальных гипотез
`wkb3_remainder_bound`: для данных контрпримера при `τ = 100` она ложна. -/
theorem hAmp2_not_derivable :
    ¬ (‖wkbAmp2 AExample dAExample MExample hAExample hdAExample hMExample
          100 (by norm_num) fExample‖
        ≤ (1 / 4) * ((100 : ℝ) ^ 3)⁻¹ * ‖fExample‖) := by
  intro h
  have hlt := wkbAmp2_counterexample
  linarith


/-- Дельта в точке `n₀` в `WA1`. -/
noncomputable def deltaAt (n₀ : Z3) : WA1 :=
  toWA1 (fun n => if n = n₀ then (wAnti n₀)⁻¹ else 0) (by
    apply summable_of_ne_finset_zero (s := {n₀})
    intro n hn
    rw [ite_eq_right (by simpa using hn)]
    simp)

/-- Значения дельты: единица в точке `n₀`. -/
theorem deltaAt_apply (n₀ n : Z3) : (deltaAt n₀ : Z3 → ℂ) n = if n = n₀ then 1 else 0 := by
  change (↑(wAnti n) : ℂ) * (if n = n₀ then ((wAnti n₀)⁻¹ : ℂ) else 0)
    = if n = n₀ then 1 else 0
  by_cases hn : n = n₀
  · rw [ite_eq_left hn, ite_eq_left hn]
    have hw : (↑(wAnti n) : ℂ) * ↑((wAnti n₀)⁻¹) = 1 := by
      rw [hn, ← Complex.ofReal_mul, mul_inv_cancel₀ (wAnti_pos n₀).ne', Complex.ofReal_one]
    simpa using hw
  · rw [ite_eq_right hn, ite_eq_right hn]
    simp

/-- Норма дельты равна единице. -/
theorem norm_deltaAt (n₀ : Z3) : ‖deltaAt n₀‖ = 1 := by
  rw [norm_WA1_eq_tsum]
  simp only [deltaAt_apply]
  rw [tsum_eq_single n₀]
  · simp
  · intro b hb
    simp [hb]

/-- Действие `T_ζ ∂ᵢ` на функцию-представитель: `(T_ζ ∂ᵢ u)(n) = (I kᵢ/p_ζ) u(n)`. -/
theorem cgoDivGradOpWA_apply_eq (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (u : WA1) (n : Z3) :
    (cgoDivGradOpWA τ hτ i u : Z3 → ℂ) n
      = Complex.I * (kVec n i : ℂ) / cgoSymbol τ n * u n := by
  have h1 : (cgoDivGradOpWA τ hτ i u : Z3 → ℂ) n
      = wAnti n * coeff (cgoDivGradOpWA τ hτ i u) n := (wAnti_mul_coeff _ n).symm
  rw [h1, coeff_cgoDivGradOpWA, cgoDivGradMul]
  calc wAnti n * (Complex.I * (kVec n i : ℂ) / cgoSymbol τ n * coeff u n)
      = Complex.I * (kVec n i : ℂ) / cgoSymbol τ n * (wAnti n * coeff u n) := by ring
    _ = Complex.I * (kVec n i : ℂ) / cgoSymbol τ n * u n := by rw [wAnti_mul_coeff]

/-- Нулевая матрица `Z3 → ℂ` формы `3 × 4 × 4`. -/
def ZeroMat34 : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ := fun _ _ _ _ => 0

/-- Нулевая матрица `Z3 → ℂ` формы `4 × 4`. -/
def ZeroMat4 : Fin 4 → Fin 4 → Z3 → ℂ := fun _ _ _ => 0

theorem hZeroMat34 : ∀ i k j, Summable fun p => wPer p * ‖ZeroMat34 i k j p‖ := by
  intro i k j
  simp [ZeroMat34]

theorem hZeroMat4 : ∀ k j, Summable fun p => wPer p * ‖ZeroMat4 k j p‖ := by
  intro k j
  simp [ZeroMat4]

/-- Контрпримерное ядро `A`: `(1/64) δ₀` в компоненте `(1, 0, 0)`. -/
def ACounter : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ :=
  fun i k j p => if i = 1 ∧ k = 0 ∧ j = 0 ∧ p = 0 then (1 / 64 : ℂ) else 0

theorem hACounter : ∀ i k j, Summable fun p => wPer p * ‖ACounter i k j p‖ := by
  intro i k j
  by_cases h : i = 1 ∧ k = 0 ∧ j = 0
  · obtain ⟨rfl, rfl, rfl⟩ := h
    have hfun : ACounter 1 0 0
        = fun p : Z3 => if p = 0 then (1 / 64 : ℂ) else 0 := by
      funext p
      simp [ACounter]
    rw [hfun]
    apply summable_of_ne_finset_zero (s := {0})
    intro n hn
    have hn0 : n ≠ 0 := by simpa using hn
    show wPer n * ‖(if n = 0 then (1 / 64 : ℂ) else 0)‖ = 0
    rw [ite_eq_right hn0]
    simp
  · have hz : ACounter i k j = 0 := by
      funext p
      have hp : ¬ (i = 1 ∧ k = 0 ∧ j = 0 ∧ p = 0) :=
        fun hp => h ⟨hp.1, hp.2.1, hp.2.2.1⟩
      simp [ACounter, hp]
    rw [hz]
    simp

/-- Весовая норма `ACounter` равна `1/16`: ровно столько допускает `hAsmall`. -/
theorem coefSum3_ACounter : coefSum3 ACounter = 1 / 16 := by
  unfold coefSum3
  have h0 : ∀ i : Fin 3, ∀ k : Fin 4, ∀ j : Fin 4,
      (∑' p, wPer p * ‖ACounter i k j p‖)
        = if i = 1 ∧ k = 0 ∧ j = 0 then (1 / 16 : ℝ) else 0 := by
    intro i k j
    by_cases h : i = 1 ∧ k = 0 ∧ j = 0
    · obtain ⟨rfl, rfl, rfl⟩ := h
      rw [ite_eq_left ⟨rfl, rfl, rfl⟩]
      have hfun : ACounter 1 0 0
          = fun p : Z3 => if p = 0 then (1 / 64 : ℂ) else 0 := by
        funext p
        simp [ACounter]
      rw [hfun]
      have hw : (1 / 16 : ℝ) = wPer 0 * ‖(1 / 64 : ℂ)‖ := by
        have hp0 : (∑ i : Fin 3, pVec 0 i ^ 2) = 0 := by
          rw [Fin.sum_univ_three, pVec_zero, pVec_one, pVec_two]
          norm_num
        rw [wPer]
        simp only [hp0, add_zero]
        norm_num
      rw [hw, tsum_eq_single 0]
      · simp
      · intro b hb
        simp [hb]
    · rw [ite_eq_right h]
      have hz : ACounter i k j = 0 := by
        funext p
        have hp : ¬ (i = 1 ∧ k = 0 ∧ j = 0 ∧ p = 0) :=
          fun hp => h ⟨hp.1, hp.2.1, hp.2.2.1⟩
        simp [ACounter, hp]
      rw [hz]
      simp
  simp only [h0]
  rw [Finset.sum_eq_single (1 : Fin 3)]
  · rw [Finset.sum_eq_single (0 : Fin 4)]
    · rw [Finset.sum_eq_single (0 : Fin 4)]
      · simp
      · intro j hj hj0
        simp [hj0]
      · intro h
        exact absurd (Finset.mem_univ _) h
    · intro k hk hk0
      simp [hk0]
    · intro h
      exact absurd (Finset.mem_univ _) h
  · intro i hi hi1
    simp [hi1]
  · intro h
    exact absurd (Finset.mem_univ _) h


/-- Дрейфовая часть для `ACounter`: остаётся только компонента `(1, 0)`. -/
theorem driftOpWA_ACounter (τ : ℝ) (hτ : 1 ≤ τ) (R : WA4) :
    driftOpWA ACounter hACounter τ hτ R
      = single (cgoDivGradOpWA τ hτ 1 ((1 / 64 : ℂ) • R 0)) := by
  funext k
  simp only [driftOpWA, single]
  by_cases hk : k = 0
  · subst hk
    rw [ite_eq_left rfl]
    rw [Finset.sum_eq_single (1 : Fin 3)]
    · have hinner : (∑ j : Fin 4, convWA (ACounter 1 0 j) (hACounter 1 0 j) (R j))
          = convWA (ACounter 1 0 0) (hACounter 1 0 0) (R 0) := by
        rw [Finset.sum_eq_single (0 : Fin 4)]
        · intro j hj hj0
          exact convWA_eq_zero_of_eq_zero (by
            funext p
            simp [ACounter, hj0]) (hACounter 1 0 j) (R j)
        · intro h
          exact absurd (Finset.mem_univ _) h
      rw [hinner]
      have hfun : ACounter 1 0 0 = fun p : Z3 => if p = 0 then (1 / 64 : ℂ) else 0 := by
        funext p
        simp [ACounter]
      exact congrArg (cgoDivGradOpWA τ hτ 1)
        (convWA_delta_of_eq (1 / 64) hfun (hACounter 1 0 0) (R 0))
    · intro i hi hi1
      have hinner : (∑ j : Fin 4, convWA (ACounter i 0 j) (hACounter i 0 j) (R j)) = 0 := by
        apply Finset.sum_eq_zero
        intro j _
        exact convWA_eq_zero_of_eq_zero (by
          funext p
          simp [ACounter, hi1]) (hACounter i 0 j) (R j)
      rw [hinner, map_zero]
    · intro h
      exact absurd (Finset.mem_univ _) h
  · rw [ite_eq_right hk]
    rw [Finset.sum_eq_zero]
    intro i _
    have hinner : (∑ j : Fin 4, convWA (ACounter i k j) (hACounter i k j) (R j)) = 0 := by
      apply Finset.sum_eq_zero
      intro j _
      exact convWA_eq_zero_of_eq_zero (by
        funext p
        simp [ACounter, hk]) (hACounter i k j) (R j)
    rw [hinner, map_zero]

/-- При `dA = 0` и `M₀ = 0` оператор переноса для `ACounter` равен дрейфовой части. -/
theorem driftK_ACounter (τ : ℝ) (hτ : 1 ≤ τ) (R : WA4) :
    driftK ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4 τ hτ R
      = driftOpWA ACounter hACounter τ hτ R := by
  unfold driftK
  have h1 : TW τ hτ (fun k => ∑ i, ∑ j,
      convWA (ZeroMat34 i k j) (hZeroMat34 i k j) (R j)) = 0 := by
    have hz : (fun k => ∑ i, ∑ j,
        convWA (ZeroMat34 i k j) (hZeroMat34 i k j) (R j)) = 0 := by
      funext k
      apply Finset.sum_eq_zero
      intro i _
      apply Finset.sum_eq_zero
      intro j _
      exact convWA_eq_zero_of_eq_zero (by rfl) (hZeroMat34 i k j) (R j)
    rw [hz, TW_zero]
  have h2 : TW τ hτ (Mop ZeroMat4 hZeroMat4 R) = 0 := by
    have hz : Mop ZeroMat4 hZeroMat4 R = 0 := by
      funext k
      simp only [Mop]
      apply Finset.sum_eq_zero
      intro j _
      exact convWA_eq_zero_of_eq_zero (by rfl) (hZeroMat4 k j) (R j)
    rw [hz, TW_zero]
  rw [h1, h2]
  abel


/-- Одиночная компонента в нуле: `(single u) 0 = u`. -/
theorem single_zero_apply (u : WA1) : (single u : WA4) 0 = u := by
  simp [single]

/-- `T_ζ ∂ᵢ` на скалярном кратном: вынос множителя. -/
theorem cgoDivGradOpWA_smul_apply (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (a : ℂ)
    (u : WA1) (n : Z3) :
    (cgoDivGradOpWA τ hτ i (a • u) : Z3 → ℂ) n
      = Complex.I * (kVec n i : ℂ) / cgoSymbol τ n * (a * u n) := by
  rw [cgoDivGradOpWA_apply_eq, lp.coeFn_smul, Pi.smul_apply, smul_eq_mul]

/-- Значение второй амплитуды для `ACounter` на одиночной компоненте. -/
theorem wkbAmp2_ACounter_apply (τ : ℝ) (hτ : 1 ≤ τ) (n₀ n : Z3) :
    (wkbAmp2 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4 τ hτ
        (single (deltaAt n₀)) 0 : Z3 → ℂ) n
      = (1 / 64 : ℂ) ^ 2 *
          (Complex.I * (kVec n 1 : ℂ) / cgoSymbol τ n) ^ 2 *
          (cgoSymbol τ n)⁻¹ * (if n = n₀ then 1 else 0) := by
  have h0 : wkbAmp0 τ hτ (single (deltaAt n₀))
      = single (cgoInvWA τ hτ (deltaAt n₀)) := TW_single τ hτ _
  have e0 : (wkbAmp0 τ hτ (single (deltaAt n₀)) 0 : Z3 → ℂ) n
      = (cgoSymbol τ n)⁻¹ * (if n = n₀ then 1 else 0) := by
    rw [h0]
    show (single (cgoInvWA τ hτ (deltaAt n₀)) : WA4) 0 n = _
    rw [single_zero_apply, cgoInvWA_apply_eq, deltaAt_apply]
  have h1 : wkbAmp1 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4 τ hτ
      (single (deltaAt n₀))
      = -single (cgoDivGradOpWA τ hτ 1
          ((1 / 64 : ℂ) • wkbAmp0 τ hτ (single (deltaAt n₀)) 0)) := by
    show -driftK ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4 τ hτ
        (wkbAmp0 τ hτ (single (deltaAt n₀))) = _
    rw [driftK_ACounter, driftOpWA_ACounter]
  have e1 : (wkbAmp1 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4 τ hτ
        (single (deltaAt n₀)) 0 : Z3 → ℂ) n
      = -((1 / 64 : ℂ) * (Complex.I * (kVec n 1 : ℂ) / cgoSymbol τ n) *
          ((cgoSymbol τ n)⁻¹ * (if n = n₀ then 1 else 0))) := by
    rw [h1]
    show (-single (cgoDivGradOpWA τ hτ 1
        ((1 / 64 : ℂ) • wkbAmp0 τ hτ (single (deltaAt n₀)) 0)) : WA4) 0 n = _
    rw [show (-single (cgoDivGradOpWA τ hτ 1
        ((1 / 64 : ℂ) • wkbAmp0 τ hτ (single (deltaAt n₀)) 0)) : WA4) 0
        = -(single (cgoDivGradOpWA τ hτ 1
          ((1 / 64 : ℂ) • wkbAmp0 τ hτ (single (deltaAt n₀)) 0))) 0 from rfl]
    rw [single_zero_apply, lp.coeFn_neg, Pi.neg_apply, cgoDivGradOpWA_smul_apply, e0]
    ring
  have h2 : wkbAmp2 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4 τ hτ
      (single (deltaAt n₀))
      = -single (cgoDivGradOpWA τ hτ 1
          ((1 / 64 : ℂ) • wkbAmp1 ACounter ZeroMat34 ZeroMat4 hACounter
            hZeroMat34 hZeroMat4 τ hτ (single (deltaAt n₀)) 0)) := by
    show -driftK ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4 τ hτ
        (wkbAmp1 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4 τ hτ
          (single (deltaAt n₀))) = _
    rw [driftK_ACounter, driftOpWA_ACounter]
  rw [h2]
  show (-single (cgoDivGradOpWA τ hτ 1
      ((1 / 64 : ℂ) • wkbAmp1 ACounter ZeroMat34 ZeroMat4 hACounter
        hZeroMat34 hZeroMat4 τ hτ (single (deltaAt n₀)) 0)) : WA4) 0 n = _
  rw [show (-single (cgoDivGradOpWA τ hτ 1
      ((1 / 64 : ℂ) • wkbAmp1 ACounter ZeroMat34 ZeroMat4 hACounter
        hZeroMat34 hZeroMat4 τ hτ (single (deltaAt n₀)) 0)) : WA4) 0
      = -(single (cgoDivGradOpWA τ hτ 1
        ((1 / 64 : ℂ) • wkbAmp1 ACounter ZeroMat34 ZeroMat4 hACounter
          hZeroMat34 hZeroMat4 τ hτ (single (deltaAt n₀)) 0))) 0 from rfl]
  rw [single_zero_apply, lp.coeFn_neg, Pi.neg_apply, cgoDivGradOpWA_smul_apply, e1]
  ring


/-- Нижняя оценка нормы второй амплитуды для `ACounter`. -/
theorem norm_wkbAmp2_ACounter_ge (τ : ℝ) (hτ : 1 ≤ τ) (n₀ : Z3) :
    (1 / 64 : ℝ) ^ 2 * ‖Complex.I * (kVec n₀ 1 : ℂ) / cgoSymbol τ n₀‖ ^ 2
        * ‖(cgoSymbol τ n₀)⁻¹‖
      ≤ ‖wkbAmp2 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4 τ hτ
          (single (deltaAt n₀))‖ := by
  have hnorm : ‖wkbAmp2 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4 τ hτ
        (single (deltaAt n₀)) 0‖
      = (1 / 64 : ℝ) ^ 2 * ‖Complex.I * (kVec n₀ 1 : ℂ) / cgoSymbol τ n₀‖ ^ 2
          * ‖(cgoSymbol τ n₀)⁻¹‖ := by
    rw [norm_WA1_eq_tsum]
    simp only [wkbAmp2_ACounter_apply]
    rw [tsum_eq_single n₀]
    · have h64 : ‖((1 / 64 : ℂ) ^ 2)‖ = (1 / 64 : ℝ) ^ 2 := by
        rw [norm_pow]
        have h : ((1 / 64 : ℂ)) = ((1 / 64 : ℝ) : ℂ) := by norm_num
        rw [h, Complex.norm_real, Real.norm_eq_abs,
          abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 64)]
      simp only [norm_mul, norm_pow, h64]
      simp
    · intro b hb
      simp [hb]
  have h := norm_le_pi_norm
    (wkbAmp2 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4 τ hτ
      (single (deltaAt n₀))) 0
  rwa [hnorm] at h

/-- Точка решётки семейства: `(0, -2T, 0)`. -/
def pSeq (T : ℕ) : Z3 := (0, -(2 * (T : ℤ)), 0)

theorem kVec_pSeq_zero (T : ℕ) : kVec (pSeq T) 0 = 1 / 2 := by
  rw [kVec_zero]
  simp [pSeq]

theorem kVec_pSeq_one (T : ℕ) : kVec (pSeq T) 1 = -(2 * (T : ℝ)) := by
  rw [kVec_one]
  show ((pSeq T).2.1 : ℝ) = -(2 * (T : ℝ))
  simp [pSeq]

theorem kVec_pSeq_two (T : ℕ) : kVec (pSeq T) 2 = 0 := by
  rw [kVec_two]
  rfl

theorem kSq_pSeq (T : ℕ) : kSq (pSeq T) = 4 * (T : ℝ) ^ 2 + 1 / 4 := by
  unfold kSq
  rw [Fin.sum_univ_three, kVec_pSeq_zero, kVec_pSeq_one, kVec_pSeq_two]
  ring

/-- Символ в точке семейства равен `-1/4 + T I`: это ровно точка вблизи
нулевого множества символа, где `|k|/|p_ζ|` не убывает по `τ`. -/
theorem cgoSymbol_pSeq (T : ℕ) :
    cgoSymbol (T : ℝ) (pSeq T) = -1 / 4 + (T : ℂ) * Complex.I := by
  apply Complex.ext
  · rw [cgoSymbol_re]
    have hksq : (∑ i : Fin 3, kVec (pSeq T) i ^ 2) = 4 * (T : ℝ) ^ 2 + 1 / 4 := by
      rw [Fin.sum_univ_three, kVec_pSeq_zero, kVec_pSeq_one, kVec_pSeq_two]
      ring
    have hk1 : ((pSeq T).2.1 : ℝ) = -(2 * (T : ℝ)) := by
      simp [pSeq]
    rw [hksq, hk1]
    simp
    ring
  · rw [cgoSymbol_im]
    have h0 : (pSeq T).1 = 0 := rfl
    rw [h0]
    simp

/-- Квадрат нормы символа в точке семейства: `T² + 1/16`. -/
theorem norm_cgoSymbol_pSeq_sq (T : ℕ) :
    ‖cgoSymbol (T : ℝ) (pSeq T)‖ ^ 2 = (T : ℝ) ^ 2 + 1 / 16 := by
  rw [cgoSymbol_pSeq, Complex.sq_norm, Complex.normSq_apply]
  simp
  ring

/-- Нижняя оценка нормы для семейства `ACounter`: `‖a₂‖ ≥ (8192 T)⁻¹`. -/
theorem norm_wkbAmp2_ACounter_ge_inv (T : ℕ) (hT : 1 ≤ T) :
    (8192 * (T : ℝ))⁻¹
      ≤ ‖wkbAmp2 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4
          (T : ℝ) (by exact_mod_cast hT) (single (deltaAt (pSeq T)))‖ := by
  have hT1 : (1 : ℝ) ≤ T := by exact_mod_cast hT
  have hT0 : (0 : ℝ) < T := by linarith
  have hp2 := norm_cgoSymbol_pSeq_sq T
  have hp_le : ‖cgoSymbol (T : ℝ) (pSeq T)‖ ≤ 2 * T := by
    have h2 : ‖cgoSymbol (T : ℝ) (pSeq T)‖ ^ 2 ≤ (2 * (T : ℝ)) ^ 2 := by
      rw [hp2]
      nlinarith
    nlinarith [norm_nonneg (cgoSymbol (T : ℝ) (pSeq T)), hT1]
  have hp3 : ‖cgoSymbol (T : ℝ) (pSeq T)‖ ^ 3 ≤ 8 * (T : ℝ) ^ 3 := by
    have h2 : ‖cgoSymbol (T : ℝ) (pSeq T)‖ ^ 2 ≤ (2 * (T : ℝ)) ^ 2 := by
      rw [hp2]
      nlinarith
    calc ‖cgoSymbol (T : ℝ) (pSeq T)‖ ^ 3
        = ‖cgoSymbol (T : ℝ) (pSeq T)‖ ^ 2 * ‖cgoSymbol (T : ℝ) (pSeq T)‖ := by ring
      _ ≤ (2 * (T : ℝ)) ^ 2 * (2 * (T : ℝ)) :=
          mul_le_mul h2 hp_le (norm_nonneg _) (by positivity)
      _ = 8 * (T : ℝ) ^ 3 := by ring
  have hM : ‖Complex.I * (kVec (pSeq T) 1 : ℂ) / cgoSymbol (T : ℝ) (pSeq T)‖ ^ 2
      = 4 * (T : ℝ) ^ 2 / ((T : ℝ) ^ 2 + 1 / 16) := by
    rw [kVec_pSeq_one, norm_div, norm_mul, Complex.norm_I, one_mul, Complex.norm_real,
      Real.norm_eq_abs, abs_neg, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * (T : ℝ))]
    rw [div_pow, hp2]
    ring
  have hpnorm : ‖(cgoSymbol (T : ℝ) (pSeq T))⁻¹‖ = (Real.sqrt ((T : ℝ) ^ 2 + 1 / 16))⁻¹ := by
    rw [norm_inv]
    congr 1
    rw [← hp2, Real.sqrt_sq (norm_nonneg _)]
  have hkey : (1 / 1024) * (T : ℝ) ^ 2 * (‖cgoSymbol (T : ℝ) (pSeq T)‖ ^ 3)⁻¹
      = (1 / 64 : ℝ) ^ 2 * ‖Complex.I * (kVec (pSeq T) 1 : ℂ) / cgoSymbol (T : ℝ) (pSeq T)‖ ^ 2
          * ‖(cgoSymbol (T : ℝ) (pSeq T))⁻¹‖ := by
    have hsp : ‖cgoSymbol (T : ℝ) (pSeq T)‖ = Real.sqrt ((T : ℝ) ^ 2 + 1 / 16) := by
      rw [← hp2, Real.sqrt_sq (norm_nonneg _)]
    rw [hM, hpnorm, hsp]
    have hs : Real.sqrt ((T : ℝ) ^ 2 + 1 / 16) ≠ 0 :=
      (Real.sqrt_pos.mpr (by nlinarith [sq_nonneg (T : ℝ)] : (0 : ℝ) < (T : ℝ) ^ 2 + 1 / 16)).ne'
    field_simp
    rw [Real.sq_sqrt (by positivity : (0 : ℝ) ≤ ((T : ℝ) ^ 2 * 16 + 1) / 16)]
    ring
  have hbound : (8192 * (T : ℝ))⁻¹ ≤ (1 / 1024) * (T : ℝ) ^ 2
      * (‖cgoSymbol (T : ℝ) (pSeq T)‖ ^ 3)⁻¹ := by
    have h8T : (0 : ℝ) < 8 * (T : ℝ) ^ 3 := by
      have h2 : (0 : ℝ) < (T : ℝ) ^ 3 := pow_pos hT0 3
      linarith
    have hp3pos : (0 : ℝ) < ‖cgoSymbol (T : ℝ) (pSeq T)‖ ^ 3 :=
      pow_pos (norm_pos_iff.mpr (cgoSymbol_ne_zero (T : ℝ) (by linarith) (pSeq T))) 3
    have hinv : ((8 : ℝ) * (T : ℝ) ^ 3)⁻¹ ≤ (‖cgoSymbol (T : ℝ) (pSeq T)‖ ^ 3)⁻¹ :=
      (inv_le_inv₀ h8T hp3pos).mpr hp3
    calc (8192 * (T : ℝ))⁻¹
        = (1 / 1024) * (T : ℝ) ^ 2 * ((8 : ℝ) * (T : ℝ) ^ 3)⁻¹ := by
          field_simp
          ring
      _ ≤ (1 / 1024) * (T : ℝ) ^ 2 * (‖cgoSymbol (T : ℝ) (pSeq T)‖ ^ 3)⁻¹ := by
          gcongr
  calc (8192 * (T : ℝ))⁻¹
      ≤ (1 / 1024) * (T : ℝ) ^ 2 * (‖cgoSymbol (T : ℝ) (pSeq T)‖ ^ 3)⁻¹ := hbound
    _ = (1 / 64 : ℝ) ^ 2 * ‖Complex.I * (kVec (pSeq T) 1 : ℂ)
          / cgoSymbol (T : ℝ) (pSeq T)‖ ^ 2 * ‖(cgoSymbol (T : ℝ) (pSeq T))⁻¹‖ := hkey
    _ ≤ ‖wkbAmp2 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4
          (T : ℝ) (by linarith) (single (deltaAt (pSeq T)))‖ :=
        norm_wkbAmp2_ACounter_ge (T : ℝ) (by linarith) (pSeq T)

/-- В фиксированном малоконтрастном режиме порядок `τ⁻³` для второй
амплитуды невозможен: для любого `C` найдётся `T`, где `‖a₂‖` больше
`C τ⁻³` при `τ = T`. Причина --- высокая частота `f`: в точке `(0, -2T, 0)`
символ равен `-1/4 + T I`, так что множитель `|k|/|p_ζ|` не убывает по `τ`. -/
theorem wkbAmp2_fixed_contrast_family :
    ∀ C : ℝ, ∃ T : ℕ, ∃ hT : 1 ≤ T,
      C * ((T : ℝ) ^ 3)⁻¹
        < ‖wkbAmp2 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4
            (T : ℝ) (by exact_mod_cast hT) (single (deltaAt (pSeq T)))‖ := by
  intro C
  obtain ⟨T, hT⟩ := exists_nat_gt (max 1 (8192 * max C 0))
  have hT1 : (1 : ℝ) ≤ T := le_trans (le_max_left _ _) hT.le
  have hT2 : 8192 * max C 0 < (T : ℝ) ^ 2 := by
    have h2 : 8192 * max C 0 ≤ max 1 (8192 * max C 0) := le_max_right _ _
    nlinarith [hT, hT1, h2]
  refine ⟨T, by exact_mod_cast hT1, ?_⟩
  have hCT : C * ((T : ℝ) ^ 3)⁻¹ < (8192 * (T : ℝ))⁻¹ := by
    have h1 : C * ((T : ℝ) ^ 3)⁻¹ ≤ max C 0 * ((T : ℝ) ^ 3)⁻¹ := by
      gcongr
      exact le_max_left _ _
    have hc2 : max C 0 < (T : ℝ) ^ 2 / 8192 :=
      (lt_div_iff₀ (by norm_num)).mpr (by linarith [hT2])
    have h2 : max C 0 * ((T : ℝ) ^ 3)⁻¹ < ((T : ℝ) ^ 2 / 8192) * ((T : ℝ) ^ 3)⁻¹ :=
      mul_lt_mul_of_pos_right hc2 (by positivity)
    have h3 : ((T : ℝ) ^ 2 / 8192) * ((T : ℝ) ^ 3)⁻¹ = (8192 * (T : ℝ))⁻¹ := by
      field_simp
    linarith [h1, h2, h3.le, h3.ge]
  exact hCT.trans_le (norm_wkbAmp2_ACounter_ge_inv T (by exact_mod_cast hT1))

/-- Порядок `τ⁻³` для второй амплитуды не следует из фиксированного
малоконтрастного режима: утверждение `∃ C, ∀ T ≥ 1, ‖a₂‖ ≤ C τ⁻³ ‖f‖`
ложно.

Это не противоречит `hAmp2_not_derivable`: там контрпример относился к
растущему контрасту (`dA` порядка `τ`), а здесь контраст фиксирован
(`coefSum3 A = 1/16`, `dA = M₀ = 0`). Обструкция здесь другая --- высокая
частота `f`: в точке `(0, -2T, 0)` символ равен `-1/4 + T I`, поэтому
множитель `|k|/|p_ζ|` не убывает по `τ` и вторая амплитуда имеет порядок
`τ⁻¹`. Порядок `τ⁻³` требует дополнительной локализации по частоте
(или более сильной нормы на `f`), которой в постановке нет. -/
theorem not_tau_cube_fixed :
    ¬ ∃ C : ℝ, ∀ (T : ℕ) (hT : 1 ≤ T),
      ‖wkbAmp2 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4
          (T : ℝ) (by exact_mod_cast hT) (single (deltaAt (pSeq T)))‖
        ≤ C * ((T : ℝ) ^ 3)⁻¹ * ‖(single (deltaAt (pSeq T)) : WA4)‖ := by
  rintro ⟨C, hC⟩
  obtain ⟨T, hT, hgt⟩ := wkbAmp2_fixed_contrast_family C
  have h := hC T hT
  have hnorm : ∀ u : WA1, ‖single u‖ = ‖u‖ := by
    intro u
    apply le_antisymm
    · refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun k => ?_
      by_cases hk : k = 0
      · simp [single, hk]
      · simp [single, hk]
    · exact norm_le_pi_norm (single u) 0
  rw [hnorm, norm_deltaAt] at h
  linarith


-- ============================================================================
-- Шаг 12: масштабирование контраста и выживающая нормировка предела
-- ============================================================================

/-- Порядок второй амплитуды при контрасте `δ`: `‖a₂‖ ≤ δ² τ⁻¹ ‖f‖`,
если `4 C_A + C_dA + C_M ≤ δ`. Каждое применение `K` даёт множитель
размера контраста, поэтому две итерации дают `δ²`. -/
theorem norm_wkbAmp2_le_contrast
    (τ : ℝ) (hτ : 1 ≤ τ) (f : WA4) (δ : ℝ)
    (hcontr : 4 * coefSum3 A + coefSum3 dA + coefSum M₀ ≤ δ) :
    ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ ≤ δ ^ 2 * τ⁻¹ * ‖f‖ := by
  have hτ0 : (0 : ℝ) < τ := by linarith
  have hτinv0 : (0 : ℝ) ≤ τ⁻¹ := inv_nonneg.mpr hτ0.le
  have hA0 : (0 : ℝ) ≤ coefSum3 A := coefSum3_nonneg A
  have hdA0 : (0 : ℝ) ≤ coefSum3 dA := coefSum3_nonneg dA
  have hM0 : (0 : ℝ) ≤ coefSum M₀ := coefSum_nonneg M₀
  have hτinv1 : τ⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hτ
  set B : ℝ := 4 * coefSum3 A + τ⁻¹ * coefSum3 dA + τ⁻¹ * coefSum M₀ with hB
  have hB0 : (0 : ℝ) ≤ B := by
    rw [hB]
    nlinarith
  have hBδ : B ≤ δ := by
    rw [hB]
    nlinarith [hcontr]
  have h1 : ‖wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f‖ ≤ B * ‖wkbAmp0 τ hτ f‖ := by
    have h := norm_driftK_le A hA dA hdA M₀ hM₀ τ hτ (wkbAmp0 τ hτ f)
    have heq : wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f
        = -driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp0 τ hτ f) := rfl
    rw [heq, norm_neg]
    rwa [hB]
  have h2 : ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖
      ≤ B * ‖wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f‖ := by
    have h := norm_driftK_le A hA dA hdA M₀ hM₀ τ hτ (wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f)
    have heq : wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f
        = -driftK A dA M₀ hA hdA hM₀ τ hτ (wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f) := rfl
    rw [heq, norm_neg]
    rwa [hB]
  have h0 : ‖wkbAmp0 τ hτ f‖ ≤ τ⁻¹ * ‖f‖ := norm_wkbAmp0_le τ hτ f
  calc ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖
      ≤ B * ‖wkbAmp1 A dA M₀ hA hdA hM₀ τ hτ f‖ := h2
    _ ≤ B * (B * ‖wkbAmp0 τ hτ f‖) := by gcongr
    _ ≤ B * (B * (τ⁻¹ * ‖f‖)) := by gcongr
    _ = B ^ 2 * τ⁻¹ * ‖f‖ := by ring
    _ ≤ δ ^ 2 * τ⁻¹ * ‖f‖ := by
        have hBδ2 : B ^ 2 ≤ δ ^ 2 := by nlinarith
        exact mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_right hBδ2 hτinv0) (norm_nonneg _)

/-- При контрасте, убывающем как `τ^{-α}`, вторая амплитуда имеет порядок
`τ^{-2α-1}`. -/
theorem norm_wkbAmp2_le_scaled
    (τ : ℝ) (hτ : 1 ≤ τ) (f : WA4) (α : ℕ)
    (hcontr : 4 * coefSum3 A + coefSum3 dA + coefSum M₀ ≤ (τ⁻¹) ^ α) :
    ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ ≤ (τ⁻¹) ^ (2 * α) * τ⁻¹ * ‖f‖ := by
  have h := norm_wkbAmp2_le_contrast (A := A) (dA := dA) (M₀ := M₀) (hA := hA)
    (hdA := hdA) (hM₀ := hM₀) τ hτ f ((τ⁻¹) ^ α) hcontr
  have hpow : ((τ⁻¹) ^ α) ^ 2 = (τ⁻¹) ^ (2 * α) := by
    rw [← pow_mul, Nat.mul_comm]
  rwa [hpow] at h

/-- Ключевой выживающий случай `α = 1`: при контрасте порядка `τ⁻¹`
вторая амплитуда есть `O(τ⁻³)`. -/
theorem norm_wkbAmp2_le_tau_cube_of_contrast
    (τ : ℝ) (hτ : 1 ≤ τ) (f : WA4)
    (hcontr : 4 * coefSum3 A + coefSum3 dA + coefSum M₀ ≤ τ⁻¹) :
    ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ ≤ (τ ^ 3)⁻¹ * ‖f‖ := by
  have hc1 : 4 * coefSum3 A + coefSum3 dA + coefSum M₀ ≤ (τ⁻¹) ^ 1 := by
    simpa using hcontr
  have h := norm_wkbAmp2_le_scaled (A := A) (dA := dA) (M₀ := M₀) (hA := hA)
    (hdA := hdA) (hM₀ := hM₀) τ hτ f 1 hc1
  have h2 : (τ⁻¹) ^ (2 * 1) * τ⁻¹ = (τ ^ 3)⁻¹ := by
    rw [show 2 * 1 = 2 from rfl, ← pow_succ, inv_pow]
  rwa [h2] at h

/-- Остаток в том же масштабе: `‖R₃‖ ≤ τ^{-2α-1} ‖f‖`. -/
theorem wkb3_remainder_bound_scaled
    (τ : ℝ) (hτ : 1 ≤ τ) (α : ℕ) (f : WA4)
    (hcontr : 4 * coefSum3 A + coefSum3 dA + coefSum M₀ ≤ (τ⁻¹) ^ α)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) :
    ‖wkbRem A dA M₀ hA hdA hM₀ τ hτ hAsmall hτbig f‖
      ≤ (τ⁻¹) ^ (2 * α) * τ⁻¹ * ‖f‖ :=
  (norm_wkbRem_le τ hτ hAsmall hτbig f).trans
    (norm_wkbAmp2_le_scaled τ hτ f α hcontr)

/-- В масштабированном режиме `α ≥ 1` при `τ ≥ 4` гипотезы малости
`hAsmall` и `hτbig` выполняются автоматически. -/
theorem hAsmall_hτbig_of_contrast
    (τ : ℝ) (hτ4 : 4 ≤ τ) (α : ℕ) (hα : 1 ≤ α)
    (hcontr : 4 * coefSum3 A + coefSum3 dA + coefSum M₀ ≤ (τ⁻¹) ^ α) :
    4 * coefSum3 A ≤ 1 / 4 ∧ 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ := by
  have hτ : 1 ≤ τ := by linarith
  have hτ0 : (0 : ℝ) < τ := by linarith
  have hA0 : (0 : ℝ) ≤ coefSum3 A := coefSum3_nonneg A
  have hdA0 : (0 : ℝ) ≤ coefSum3 dA := coefSum3_nonneg dA
  have hM0 : (0 : ℝ) ≤ coefSum M₀ := coefSum_nonneg M₀
  have hτinv1 : τ⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hτ
  have hτinv : τ⁻¹ ≤ 1 / 4 := by
    have h := (inv_le_inv₀ hτ0 (by norm_num : (0 : ℝ) < 4)).mpr hτ4
    simpa using h
  have hpow : (τ⁻¹) ^ α ≤ τ⁻¹ := by
    calc (τ⁻¹) ^ α ≤ τ⁻¹ :=
          pow_le_of_le_one (by positivity) hτinv1 (by omega)
      _ = τ⁻¹ := rfl
  constructor
  · nlinarith
  · nlinarith


-- ============================================================================
-- Шаг 13: какие нормировки предела выживают
-- ============================================================================

/-!
## Анализ нормировок

Пусть `I_τ` --- интеграл Алессандрини с CGO-решениями `U₁(τ), U₂(τ)`, и пусть
`a₂` --- вторая амплитуда ВКБ-цепочки. Доказанная максимальная оценка
`‖a₂‖ ≤ 4⁻¹ τ⁻¹ ‖f‖` (`norm_wkbAmp2_le_tau`) вместе с семейством
`wkbAmp2_fixed_contrast_family` (где `‖a₂‖ ≥ (8192 T)⁻¹`) даёт точную картину.

* (a) Нормировка на естественную норму произведения `‖u₁‖ ‖u₂‖` или
  `‖∇u₁‖ ‖∇u₂‖`: отношение `|I_τ| / (‖u₁‖ ‖u₂‖)` ограничено нормой билинейной
  формы Алессандрини, то есть корректно определено как ограниченная величина.
  Однако ограниченность не даёт сходимости, а нормировка `τ²` неверна:
  `τ² ‖a₂‖` неограничена (`norm_wkbAmp2_mul_tau_pow_unbounded`, `β = 2`).
* (b) Точное решение постоянного фона плюс поправка Липпмана--Швингера:
  оператор поправки содержит `T_ζ`, поэтому его норма зависит от `τ`; в
  текущем ядре нет τ-равномерной оценки этого оператора, и этот маршрут здесь
  не формализован.
* (c) Масштабирование контраста `δ(τ) = τ^{-α}`: доказано
  `norm_wkbAmp2_le_scaled`, то есть `‖a₂‖ ≤ τ^{-2α-1} ‖f‖`. Значит `α = 1`
  (контраст порядка `τ⁻¹`) --- минимальный показатель, при котором остаток
  `O(τ⁻³)` (`norm_wkbAmp2_le_tau_cube_of_contrast`,
  `wkb3_remainder_bound_scaled`).
* (d) Точная дихотомия по нормировке `τ^β` для целых `β`: при `β ≤ 1`
  величина `τ^β ‖a₂‖` ограничена `‖f‖/4`, при `β ≥ 2` она неограничена на
  семействе `ACounter`. Таким образом, максимальная целая нормировка,
  которая остаётся ограниченной, --- `τ¹`, а используемая в `WKBLimit`
  нормировка `τ²` невозможна.
-/

/-- Для нормировки `τ^β` с `β ≤ 1` величина `τ^β ‖a₂‖` ограничена:
`τ^β ‖a₂‖ ≤ ‖f‖/4`. -/
theorem norm_wkbAmp2_mul_tau_pow_le (τ : ℝ) (hτ : 1 ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (β : ℕ) (hβ : β ≤ 1)
    (f : WA4) :
    ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ * τ ^ β ≤ (1 / 4) * ‖f‖ := by
  have hτ0 : (0 : ℝ) < τ := by linarith
  have h2 : ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ ≤ (1 / 4) * τ⁻¹ * ‖f‖ :=
    norm_wkbAmp2_le_tau τ hτ hAsmall hτbig f
  have hβ' : β = 0 ∨ β = 1 := by omega
  rcases hβ' with rfl | rfl
  · calc ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ * τ ^ 0
        = ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ := by ring
      _ ≤ (1 / 4) * τ⁻¹ * ‖f‖ := h2
      _ ≤ (1 / 4) * ‖f‖ := by
          apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
          calc (1 / 4) * τ⁻¹ ≤ (1 / 4) * 1 :=
                mul_le_mul_of_nonneg_left (inv_le_one_of_one_le₀ hτ) (by norm_num)
            _ = 1 / 4 := by ring
  · calc ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ * τ ^ 1
        = τ * ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ := by ring
      _ ≤ τ * ((1 / 4) * τ⁻¹ * ‖f‖) := by gcongr
      _ = (1 / 4) * ‖f‖ := by
          have hτne : τ ≠ 0 := ne_of_gt hτ0
          field_simp

/-- Для нормировки `τ^β` с `β ≥ 2` величина `τ^β ‖a₂‖` неограничена на
семействе `ACounter`. -/
theorem norm_wkbAmp2_mul_tau_pow_unbounded (β : ℕ) (hβ : 2 ≤ β) :
    ∀ B : ℝ, ∃ T : ℕ, ∃ hT : 1 ≤ T,
      B < ‖wkbAmp2 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4
            (T : ℝ) (by exact_mod_cast hT) (single (deltaAt (pSeq T)))‖ * (T : ℝ) ^ β := by
  intro B
  obtain ⟨T, hT⟩ := exists_nat_gt (max 1 (8192 * max B 0))
  have hT1 : (1 : ℝ) ≤ T := le_trans (le_max_left _ _) hT.le
  have hT1' : 1 ≤ T := by exact_mod_cast hT1
  refine ⟨T, hT1', ?_⟩
  have hlow := norm_wkbAmp2_ACounter_ge_inv T hT1'
  have hT0 : (0 : ℝ) < T := by linarith
  have hpow : T ≤ (T : ℝ) ^ (β - 1) := by
    calc (T : ℝ) = (T : ℝ) ^ 1 := (pow_one _).symm
      _ ≤ (T : ℝ) ^ (β - 1) := pow_le_pow_right₀ hT1 (by omega)
  have hB : max B 0 < (T : ℝ) ^ (β - 1) / 8192 := by
    have h2 : 8192 * max B 0 < T := lt_of_le_of_lt (le_max_right _ _) hT
    nlinarith
  have hmain : B < (T : ℝ) ^ (β - 1) / 8192 :=
    lt_of_le_of_lt (le_max_left _ _) hB
  have hβ1 : β = (β - 1) + 1 := by omega
  calc B < (T : ℝ) ^ (β - 1) / 8192 := hmain
    _ = (8192 * (T : ℝ))⁻¹ * (T : ℝ) ^ β := by
        rw [hβ1, pow_succ]
        have hTne : (T : ℝ) ≠ 0 := ne_of_gt hT0
        field_simp
        rw [show β - 1 + 1 - 1 = β - 1 from by omega]
    _ ≤ ‖wkbAmp2 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4
          (T : ℝ) (by linarith) (single (deltaAt (pSeq T)))‖ * (T : ℝ) ^ β :=
        mul_le_mul_of_nonneg_right hlow (pow_nonneg hT0.le β)

/-- **Дихотомия нормировок `τ^β`.** При `β ≤ 1` величина `τ^β ‖a₂‖`
ограничена; при `β ≥ 2` она неограничена. Максимальная целая степень,
которая выживает, --- `τ¹`; нормировка `τ²` из `WKBLimit` невозможна. -/
theorem tau_pow_normalization_dichotomy :
    (∀ (β : ℕ), β ≤ 1 → ∀ (τ : ℝ) (hτ : 1 ≤ τ)
      (_hAsmall : 4 * coefSum3 A ≤ 1 / 4)
      (_hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (f : WA4),
      ‖wkbAmp2 A dA M₀ hA hdA hM₀ τ hτ f‖ * τ ^ β ≤ (1 / 4) * ‖f‖) ∧
    (∀ (β : ℕ), 2 ≤ β → ∀ B : ℝ, ∃ T : ℕ, ∃ hT : 1 ≤ T,
      B < ‖wkbAmp2 ACounter ZeroMat34 ZeroMat4 hACounter hZeroMat34 hZeroMat4
            (T : ℝ) (by exact_mod_cast hT) (single (deltaAt (pSeq T)))‖ * (T : ℝ) ^ β) :=
  ⟨fun β hβ τ hτ hAsmall hτbig f =>
      norm_wkbAmp2_mul_tau_pow_le τ hτ hAsmall hτbig β hβ f,
    fun β hβ B => norm_wkbAmp2_mul_tau_pow_unbounded β hβ B⟩

end

end Tev.L01.Continuum.Calderon
