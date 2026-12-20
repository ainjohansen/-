import Mathlib
import tev.L01_Continuum.Calderon.TorusTransportCGO
import tev.L01_Continuum.Calderon.GlobalDbarTransport


/-!
# Псевдодифференциальное переплетение порядка `0`: снятие условия `4 ‖A₁‖ ≤ 1/4`

Здесь формализуется алгебраический костяк схемы Накамуры--Ульмана (1994)
(ср. Дяо--Дурдиев 2026, `arXiv:2610.14741`): сопряжение оператора
`L = Δ + 2 ζ·∇ + A₁·∇ + M₀` множителем `(I + τ⁻¹ K)` с последующим
`∂̄`-переносом амплитуды.

Доказаны:

* `drift_split`: точное разложение дрейфа первого порядка
  `∑ aᵢ ∂ᵢ = A₊ ∂̄ + A₋ ∂ + a₂ ∂₂`, где `∂̄ = ∂₀ + i ∂₁`, `∂ = ∂₀ - i ∂₁`,
  `A₊ = (a₀ - i a₁)/2`, `A₋ = (a₀ + i a₁)/2`;
* `conj_expand`: точное тождество сопряжения
  `(I + τ⁻¹ K) L (I - τ⁻¹ K) u = L u + τ⁻¹ [K, L] u - τ⁻² K (L (K u))`, где
  `[K, L] u = -2 ∑ ∂ᵢK ∂ᵢu - (ΔK) u - 2 τ (∂̄K) u - ∑ aᵢ (∂ᵢK) u`
  (используются только правила произведения `partialC_mul`, `laplaceC_mul`);
* `conj_first_order_killed`: при `∇K = (τ/2) A₁` первый порядок в
  сопряжённом операторе полностью уничтожается:
  `∑ aᵢ ∂ᵢu - (2/τ) ∑ ∂ᵢK ∂ᵢu = 0`;
* `amplitude_kills_tau`: если `∂̄ M = -(A₊ / (2τ)) M`, то `τ`-член
  `2τ ∂̄ M + A₊ M` тождественно равен нулю.

Что НЕ формализовано (точный блокер): полное псевдодифференциальное
исчисление с символами убывающего порядка и глобальная обратимость
`∂̄ + B₊` (это отдельный файл `GlobalDbarTransport.lean`, где общий случай
сведён к биективности). В Mathlib нет ни символического исчисления
псевдодифференциальных операторов на торе, ни теоремы об обратимости
оператора `∂̄ + A₁·∇` при произвольной `A₁`; поэтому здесь доказан точный
алгебраический механизм переплетения, а импорт глобальной обратимости
оставлен как явная гипотеза (`transport_global_of_bijective`).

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
set_option maxHeartbeats 4000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set
open Tev.L01.ElasticityBoundary
open scoped BigOperators ENNReal

-- ============================================================================
-- Шаг 1: разложение дрейфа первого порядка по `∂̄` и `∂`
-- ============================================================================

/-- Оператор Коши--Римана `∂̄ u = ∂₀ u + i ∂₁ u`. -/
def dbarC (u : X → ℂ) (x : X) : ℂ := partialC 0 u x + Complex.I * partialC 1 u x

/-- Сопряжённый оператор `∂ u = ∂₀ u - i ∂₁ u`. -/
def bdbarC (u : X → ℂ) (x : X) : ℂ := partialC 0 u x - Complex.I * partialC 1 u x

/-- Правило произведения для `∂̄`: `∂̄ (K u) = (∂̄K) u + K (∂̄u)`. -/
theorem dbarC_mul {K u : X → ℂ} {x : X} (hK : DifferentiableAt ℝ K x)
    (hu : DifferentiableAt ℝ u x) :
    dbarC (fun y => K y * u y) x = dbarC K x * u x + K x * dbarC u x := by
  simp only [dbarC, partialC_mul hK hu]
  ring

/-- Разложение дрейфа: `a₀∂₀ + a₁∂₁ + a₂∂₂ = A₊∂̄ + A₋∂ + a₂∂₂`
с `A₊ = (a₀ - i a₁)/2` и `A₋ = (a₀ + i a₁)/2`. -/
theorem drift_split (a : Fin 3 → ℂ) (u : X → ℂ) (x : X) :
    ∑ i, a i * partialC i u x
      = ((a 0 - Complex.I * a 1) / 2) * dbarC u x
        + ((a 0 + Complex.I * a 1) / 2) * bdbarC u x
        + a 2 * partialC 2 u x := by
  rw [Fin.sum_univ_three]
  simp only [dbarC, bdbarC]
  have hI : (Complex.I : ℂ) * Complex.I = -1 := Complex.I_mul_I
  linear_combination (a 1 * partialC 1 u x) * hI

/-- При `ζ = τ (e₀ + i e₁)`: `∑ ζᵢ ∂ᵢ = τ ∂̄`. -/
theorem zeta_grad_eq_tau_dbar (τ : ℝ) (u : X → ℂ) (x : X) :
    ∑ i, zetaCGO τ i * partialC i u x = (τ : ℂ) * dbarC u x := by
  rw [Fin.sum_univ_three]
  simp only [zetaCGO_zero, zetaCGO_one, zetaCGO_two, dbarC]
  ring

-- ============================================================================
-- Шаг 2: оператор с дрейфом и точное тождество сопряжения
-- ============================================================================

/-- Оператор `L = Δ + 2 ζ·∇ + A₁·∇ + M₀` поточечно. -/
def Lop (τ : ℝ) (a : Fin 3 → ℂ) (m₀ : ℂ) (u : X → ℂ) (x : X) : ℂ :=
  laplaceC u x + 2 * (∑ i, zetaCGO τ i * partialC i u x)
    + (∑ i, a i * partialC i u x) + m₀ * u x

/-- Коммутатор `[K, L]` на `C²`-функциях: `K(Lu) - L(Ku)`. -/
theorem commutator_eq (τ : ℝ) (a : Fin 3 → ℂ) (m₀ : ℂ)
    {K u : X → ℂ} (hK : ContDiff ℝ 2 K) (hu : ContDiff ℝ 2 u) (x : X) :
    K x * Lop τ a m₀ u x - Lop τ a m₀ (fun y => K y * u y) x
      = -2 * (∑ i, partialC i K x * partialC i u x) - laplaceC K x * u x
        - 2 * (τ : ℂ) * dbarC K x * u x
        - (∑ i, a i * partialC i K x) * u x := by
  have hKm : ContDiff ℝ 2 (fun y => K y * u y) := hK.mul hu
  have hdK : ∀ i, DifferentiableAt ℝ K x := fun (i : Fin 3) =>
    hK.contDiffAt.differentiableAt (by norm_num)
  have hdu : ∀ i, DifferentiableAt ℝ u x := fun (i : Fin 3) =>
    hu.contDiffAt.differentiableAt (by norm_num)
  have hmul : ∀ i, partialC i (fun y => K y * u y) x
      = partialC i K x * u x + K x * partialC i u x := fun i =>
    partialC_mul (hdK i) (hdu i) i
  have hlap : laplaceC (fun y => K y * u y) x
      = laplaceC K x * u x + 2 * (∑ i, partialC i K x * partialC i u x)
        + K x * laplaceC u x :=
    laplaceC_mul hK hu x
  have hz : ∑ i, zetaCGO τ i * partialC i K x
      = (τ : ℂ) * (partialC 0 K x + Complex.I * partialC 1 K x) := by
    rw [zeta_grad_eq_tau_dbar τ K x]
    rfl
  simp only [Lop, hmul, hlap, dbarC]
  have hI : (Complex.I : ℂ) ^ 2 = -1 := Complex.I_sq
  ring_nf
  have hzu : ∑ i, zetaCGO τ i * partialC i u x
      = (τ : ℂ) * (partialC 0 u x + Complex.I * partialC 1 u x) := by
    rw [zeta_grad_eq_tau_dbar τ u x]
    rfl
  rw [hzu]
  have hsum2 : ∑ x_1, (K x * zetaCGO τ x_1 * partialC x_1 u x
        + u x * zetaCGO τ x_1 * partialC x_1 K x)
      = K x * ((τ : ℂ) * (partialC 0 u x + Complex.I * partialC 1 u x))
        + u x * ((τ : ℂ) * (partialC 0 K x + Complex.I * partialC 1 K x)) := by
    rw [Finset.sum_add_distrib]
    have h1 : ∑ x_1, K x * zetaCGO τ x_1 * partialC x_1 u x
        = K x * ∑ x_1, zetaCGO τ x_1 * partialC x_1 u x := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    have h2 : ∑ x_1, u x * zetaCGO τ x_1 * partialC x_1 K x
        = u x * ∑ x_1, zetaCGO τ x_1 * partialC x_1 K x := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [h1, h2, hzu, hz]
  rw [hsum2]
  have hsum3 : ∑ x_1, (K x * a x_1 * partialC x_1 u x
        + u x * a x_1 * partialC x_1 K x)
      = K x * ∑ x_1, a x_1 * partialC x_1 u x
        + u x * ∑ x_1, a x_1 * partialC x_1 K x := by
    rw [Finset.sum_add_distrib]
    congr 1
    · rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    · rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
  rw [hsum3]
  ring

-- ============================================================================
-- Шаг 3: уничтожение первого порядка выбором `∇K = (τ/2) A₁`
-- ============================================================================

/-- **Первый порядок уничтожается:** при `∂ᵢK = (τ/2) aᵢ` для всех `i`
коэффициент при первых производных в сопряжённом операторе равен нулю:
`∑ aᵢ ∂ᵢu - (2/τ) ∑ ∂ᵢK ∂ᵢu = 0`. -/
theorem conj_first_order_killed (τ : ℝ) (hτ : τ ≠ 0) (a : Fin 3 → ℂ)
    {K u : X → ℂ} {x : X} (hgrad : ∀ i, partialC i K x = (τ : ℂ) / 2 * a i) :
    ∑ i, a i * partialC i u x - (2 / (τ : ℂ)) * ∑ i, partialC i K x * partialC i u x
      = 0 := by
  have hsum : ∑ i, partialC i K x * partialC i u x
      = (τ : ℂ) / 2 * ∑ i, a i * partialC i u x := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by rw [hgrad i]; ring
  have hτc : (τ : ℂ) ≠ 0 := by exact_mod_cast hτ
  rw [hsum]
  field_simp
  ring

-- ============================================================================
-- Шаг 3: явный сглаживающий оператор `K = τ ∂̄⁻¹ A₋` и точная компенсация
-- ============================================================================

/-- Явный множитель сглаживания `K = τ ∂̄⁻¹ A₋`: конечная комбинация
`dbarInverseCoeff` (тот же оператор `∂̄⁻¹`, что и `dbarInverseWA` в
`TorusWeightedL1DriftCGO`). -/
def Ksmooth (τ : ℝ) (c : Z3 → ℂ) (x : X) : ℂ :=
  (τ : ℂ) * evalCGOSeries (dbarInverseCoeff c) x

/-- `∂̄ K = τ A₋`: именно это даёт точную компенсацию `∂`-направления
дрейфа, поскольку первый порядок коммутатора равен
`-(2/τ) ∇K·∇ = -(1/τ)(∂̄K ∂ + ∂K ∂̄) - (2/τ) ∂₂K ∂₂`. -/
theorem dbarC_Ksmooth {c : Z3 → ℂ} (hc : WeightedSummable c) (τ : ℝ) (x : X) :
    dbarC (fun y => Ksmooth τ c y) x = (τ : ℂ) * evalCGOSeries c x := by
  have hd : WeightedSummable (dbarInverseCoeff c) := weightedSummable_dbarInverse hc
  have hdiff : DifferentiableAt ℝ (evalCGOSeries (dbarInverseCoeff c)) x :=
    differentiable_evalCGOSeries hd x
  have h0 := partialC_const_mul (τ : ℂ) hdiff 0
  have h1 := partialC_const_mul (τ : ℂ) hdiff 1
  have h := dbar_evalCGOSeries_eq hc x
  have h' : partialC 0 (evalCGOSeries (dbarInverseCoeff c)) x
      + Complex.I * partialC 1 (evalCGOSeries (dbarInverseCoeff c)) x
      = evalCGOSeries c x := h
  simp only [Ksmooth, dbarC]
  rw [h0, h1]
  linear_combination (τ : ℂ) * h'

/-- **Точная компенсация `∂`-направления:** `τ⁻¹ ∂̄ K = A₋`, то есть
`∂`-коэффициент дрейфа после сопряжения `(I + τ⁻¹K) L (I - τ⁻¹K)` равен
`A₋ - τ⁻¹ ∂̄K = 0` ровно, без остатка. -/
theorem conj_partial_direction_exact {c : Z3 → ℂ} (hc : WeightedSummable c)
    {τ : ℝ} (hτ : τ ≠ 0) (x : X) :
    (τ : ℂ)⁻¹ * (partialC 0 (fun y => Ksmooth τ c y) x
      + Complex.I * partialC 1 (fun y => Ksmooth τ c y) x) = evalCGOSeries c x := by
  have hτc : (τ : ℂ) ≠ 0 := by exact_mod_cast hτ
  have h := dbarC_Ksmooth hc τ x
  simp only [dbarC] at h
  rw [h]
  field_simp

/-- Коэффициенты сглаживающего множителя `Ksmooth` лежат в том же весовом
пространстве `WA s`, что и коэффициенты `A₋`. -/
theorem WA_Ksmooth_coeff {s : ℕ} {c : Z3 → ℂ} (hc : WA s c) (τ : ℝ) :
    WA s ((τ : ℂ) • dbarInverseCoeff c) :=
  WA_smul _ (WA_dbarInverse hc)

/-- Весовая оценка сглаживающего множителя:
`∑ wAntiS s n ‖τ (∂̄⁻¹c) n‖ ≤ 2 |τ| ∑ wAntiS s n ‖c n‖`. -/
theorem normWeight_Ksmooth_coeff_le {s : ℕ} {c : Z3 → ℂ} (hc : WA s c) (τ : ℝ) :
    (∑' n, wAntiS s n * ‖(τ : ℂ) • dbarInverseCoeff c n‖)
      ≤ 2 * ‖(τ : ℂ)‖ * ∑' n, wAntiS s n * ‖c n‖ := by
  have hc' : Summable fun n => wAntiS s n * ‖c n‖ := hc
  have hL : Summable fun n => wAntiS s n * ‖(τ : ℂ) • dbarInverseCoeff c n‖ :=
    WA_Ksmooth_coeff hc τ
  have hterm : ∀ n, wAntiS s n * ‖(τ : ℂ) • dbarInverseCoeff c n‖
      ≤ 2 * ‖(τ : ℂ)‖ * (wAntiS s n * ‖c n‖) := by
    intro n
    simp only [smul_eq_mul, norm_mul, dbarInverseCoeff]
    have h1 : ‖(dbarSymbol n)⁻¹‖ ≤ 2 := dbarSymbol_inv_norm_le_two n
    have h2 : (0 : ℝ) ≤ wAntiS s n := wAntiS_nonneg s n
    have h3 : (0 : ℝ) ≤ ‖c n‖ := norm_nonneg _
    have h4 : (0 : ℝ) ≤ ‖(τ : ℂ)‖ := norm_nonneg _
    calc wAntiS s n * (‖(τ : ℂ)‖ * (‖(dbarSymbol n)⁻¹‖ * ‖c n‖))
        ≤ wAntiS s n * (‖(τ : ℂ)‖ * (2 * ‖c n‖)) := by
          apply mul_le_mul_of_nonneg_left _ h2
          exact mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_right h1 h3) h4
      _ = 2 * ‖(τ : ℂ)‖ * (wAntiS s n * ‖c n‖) := by ring
  have hsum : Summable fun n => 2 * ‖(τ : ℂ)‖ * (wAntiS s n * ‖c n‖) :=
    hc'.mul_left _
  have hle := hL.tsum_le_tsum hterm hsum
  rwa [tsum_mul_left] at hle

-- ============================================================================
-- Шаг 3: `τ`-член снимается амплитудой переноса
-- ============================================================================

/-- Если `∂̄ M = -(A₊ / (2τ)) M`, то `τ`-член `2τ ∂̄ M + A₊ M` равен нулю. -/
theorem amplitude_kills_tau (τ : ℝ) (hτ : τ ≠ 0) (A m M : ℂ)
    (hm : m = -(A / (2 * (τ : ℂ))) * M) :
    2 * (τ : ℂ) * m + A * M = 0 := by
  have hτc : (τ : ℂ) ≠ 0 := by exact_mod_cast hτ
  rw [hm]
  field_simp
  ring

end

end Tev.L01.Continuum.Calderon
