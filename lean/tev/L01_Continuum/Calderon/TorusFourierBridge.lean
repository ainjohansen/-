import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.ComplexAlessandrini
import tev.L01_Continuum.Calderon.TorusCGOInvertibility
import tev.L01_Continuum.Calderon.TorusCGOSolver

/-!
# Фаза C.4f: мост между рядом Фурье на торе и символами CGO

Здесь плоские волны `exp (I k·x)` на торе спаяны с CGO-символом `-|k|² + 2 I ζ·k`.
Построены:

* `kSq`, `kDot`, `cgoWave` — квадрат волнового вектора, скалярное произведение и
  плоская волна `exp (I k·x)`; `cgoWave` непрерывна, гладка и имеет единичный модуль;
* `kCLM`, `linC`, `dWave` — производные `x ↦ k·x`, `x ↦ I k·x` и `x ↦ exp (I k·x)`
  как непрерывные линейные отображения;
* `WeightedSummable` — весовое пространство коэффициентов
  `∑ (1 + |k|²)² ‖c n‖ < ∞`, с вложением в `ℓ²` (`weightedSummable_memLp`) и
  устойчивостью под умножением на обратный CGO-символ (`weightedSummable_cgoInverse`);
* `evalCGOSeries` и почленное дифференцирование (`evalCGOSeries_hasFDerivAt`,
  `evalCGOSeries_contDiff_two`), принадлежность `L²` на ограниченной области
  (`evalCGOSeries_memLp_re`, `evalCGOSeries_memLp_im`);
* главное тождество `laplaceC_evalCGOSeries_add_grad`: применение
  `Δ + 2 ζ·∇` к ряду коэффициентов `p⁻¹ f` даёт ряд `f`.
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
-- Волновой вектор и плоская волна
-- ============================================================================

/-- Квадрат модуля волнового вектора: `|k|² = ∑ kᵢ²`. -/
def kSq (n : Z3) : ℝ := ∑ i : Fin 3, kVec n i ^ 2

theorem kSq_nonneg (n : Z3) : 0 ≤ kSq n :=
  Finset.sum_nonneg fun i _ => sq_nonneg (kVec n i)

theorem kVec_sq_le_kSq (n : Z3) (i : Fin 3) : kVec n i ^ 2 ≤ kSq n :=
  Finset.single_le_sum (fun j _ => sq_nonneg (kVec n j)) (Finset.mem_univ i)

/-- `1 + |k|² ≥ 1`: весовой множитель ограничен снизу единицей. -/
theorem one_le_one_add_kSq (n : Z3) : 1 ≤ 1 + kSq n := by
  linarith [kSq_nonneg n]

/-- Каждая координата волнового вектора мажорируется весом `1 + |k|²`. -/
theorem abs_kVec_le_one_add_kSq (n : Z3) (i : Fin 3) :
    |kVec n i| ≤ 1 + kSq n := by
  have h1 : |kVec n i| ≤ kVec n i ^ 2 + 1 := by
    nlinarith [abs_nonneg (kVec n i), sq_abs (kVec n i)]
  linarith [kVec_sq_le_kSq n i]

/-- Скалярное произведение `k·x` в `ℝ³`. -/
def kDot (n : Z3) (x : X) : ℝ := ∑ i : Fin 3, kVec n i * x i

/-- Плоская волна `exp (I k·x)` на торе. -/
def cgoWave (n : Z3) (x : X) : ℂ := Complex.exp (Complex.I * (kDot n x : ℂ))

/-- `k·x` как непрерывное линейное отображение: `x ↦ ∑ kᵢ xᵢ`. -/
def kCLM (n : Z3) : X →L[ℝ] ℝ := ∑ i : Fin 3, kVec n i • EuclideanSpace.proj i

/-- `I k·x` как непрерывное линейное отображение `X → ℂ`. -/
def linC (n : Z3) : X →L[ℝ] ℂ := Complex.I • (Complex.ofRealCLM.comp (kCLM n))

theorem kCLM_apply (n : Z3) (x : X) : kCLM n x = kDot n x := by
  simp only [kCLM, kDot, sum_apply, smul_apply, smul_eq_mul, EuclideanSpace.coe_proj]

theorem linC_apply (n : Z3) (x : X) : linC n x = Complex.I * (kDot n x : ℂ) := by
  rw [linC, smul_apply, ContinuousLinearMap.comp_apply, kCLM_apply, smul_eq_mul]
  rfl

/-- Проекция `x ↦ xᵢ` имеет норму не больше единицы. -/
theorem norm_proj_le (i : Fin 3) : ‖(EuclideanSpace.proj i : X →L[ℝ] ℝ)‖ ≤ 1 := by
  refine ContinuousLinearMap.opNorm_le_bound _ (by norm_num) fun x => ?_
  have h : (EuclideanSpace.proj i : X →L[ℝ] ℝ) x = x i := rfl
  rw [h]
  simpa using PiLp.norm_apply_le x i

/-- Производная `x ↦ k·x` равна `kCLM n`. -/
theorem hasFDerivAt_kDot (n : Z3) (x : X) : HasFDerivAt (kDot n) (kCLM n) x := by
  have h : HasFDerivAt (fun x : X => kCLM n x) (kCLM n) x := (kCLM n).hasFDerivAt
  simpa only [kCLM_apply] using h

/-- `k·(coordVector i) = kᵢ`. -/
theorem kDot_coordVector (n : Z3) (i : Fin 3) : kDot n (coordVector i) = kVec n i := by
  simp [kDot, coordVector]

/-- Норма `kCLM` не превосходит суммы модулей координат. -/
theorem norm_kCLM_le_sum (n : Z3) : ‖kCLM n‖ ≤ ∑ i : Fin 3, ‖kVec n i‖ := by
  calc ‖kCLM n‖ ≤ ∑ i : Fin 3, ‖kVec n i • EuclideanSpace.proj i‖ := norm_sum_le _ _
    _ ≤ ∑ i : Fin 3, ‖kVec n i‖ := by
        refine Finset.sum_le_sum fun i _ => ?_
        rw [norm_smul]
        calc ‖kVec n i‖ * ‖(EuclideanSpace.proj i : X →L[ℝ] ℝ)‖ ≤ ‖kVec n i‖ * 1 := by
              gcongr
              exact norm_proj_le i
          _ = ‖kVec n i‖ := mul_one _

/-- Норма `kCLM` мажорируется весом: `‖kCLM n‖ ≤ 3 (1 + |k|²)`. -/
theorem norm_kCLM_le_three (n : Z3) : ‖kCLM n‖ ≤ 3 * (1 + kSq n) := by
  have hsum : ∑ i : Fin 3, ‖kVec n i‖ ≤ ∑ _i : Fin 3, (1 + kSq n) := by
    refine Finset.sum_le_sum fun i _ => ?_
    rw [Real.norm_eq_abs]
    exact abs_kVec_le_one_add_kSq n i
  have h := norm_kCLM_le_sum n
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
  push_cast at hsum
  linarith

/-- Модуль плоской волны равен единице. -/
theorem norm_cgoWave (n : Z3) (x : X) : ‖cgoWave n x‖ = 1 := by
  rw [cgoWave, mul_comm, Complex.norm_exp_ofReal_mul_I]

/-- Плоская волна непрерывна. -/
theorem continuous_cgoWave (n : Z3) : Continuous (cgoWave n) := by
  unfold cgoWave kDot
  fun_prop

/-- Плоская волна гладка. -/
theorem contDiff_cgoWave (n : Z3) : ContDiff ℝ (⊤ : ℕ∞) (cgoWave n) := by
  have h : cgoWave n = fun x => Complex.exp (linC n x) := by
    funext x
    rw [cgoWave, linC_apply]
  rw [h]
  exact Complex.contDiff_exp.comp (linC n).contDiff

/-- Производная плоской волны как непрерывное линейное отображение. -/
def dWave (n : Z3) (x : X) : X →L[ℝ] ℂ := (cgoWave n x) • linC n

/-- Производная плоской волны: `fderiv (exp (I k·x)) = exp (I k·x) • (I k·)`. -/
theorem hasFDerivAt_cgoWave (n : Z3) (x : X) :
    HasFDerivAt (cgoWave n) (dWave n x) x := by
  have h := (Complex.hasStrictFDerivAt_exp_real (linC n x)).hasFDerivAt.comp x
    (linC n).hasFDerivAt
  have hx : Complex.exp (linC n x) = cgoWave n x := by rw [cgoWave, linC_apply]
  have hcomp : (Complex.exp (linC n x) • (1 : ℂ →L[ℝ] ℂ)).comp (linC n) = dWave n x := by
    rw [hx]
    ext v
    simp [dWave, smul_apply]
  rw [hcomp] at h
  have hfun : (Complex.exp ∘ ⇑(linC n)) = cgoWave n := by
    funext y
    rw [Function.comp_apply, cgoWave, linC_apply]
  rwa [hfun] at h

/-- Оценка нормы производной плоской волны. -/
theorem norm_dWave (n : Z3) (x : X) : ‖dWave n x‖ ≤ 3 * (1 + kSq n) := by
  have h1 : ‖dWave n x‖ ≤ ‖linC n‖ := by
    rw [dWave, norm_smul, norm_cgoWave, one_mul]
  have h2 : ‖linC n‖ ≤ ‖kCLM n‖ := by
    rw [linC]
    calc ‖Complex.I • (Complex.ofRealCLM.comp (kCLM n))‖
        = ‖Complex.ofRealCLM.comp (kCLM n)‖ := by
          rw [norm_smul, Complex.norm_I, one_mul]
      _ ≤ ‖Complex.ofRealCLM‖ * ‖kCLM n‖ := ContinuousLinearMap.opNorm_comp_le _ _
      _ = ‖kCLM n‖ := by rw [Complex.ofRealCLM_norm, one_mul]
  linarith [norm_kCLM_le_three n]

-- ============================================================================
-- Весовое пространство коэффициентов
-- ============================================================================

/-- Весовое пространство быстро убывающих коэффициентов:
`∑ (1 + |k|²)² ‖c n‖ < ∞`. -/
def WeightedSummable (c : Z3 → ℂ) : Prop :=
  Summable fun n => (1 + kSq n) ^ 2 * ‖c n‖

theorem weightedSummable_norm {c : Z3 → ℂ} (hc : WeightedSummable c) :
    Summable fun n => ‖c n‖ := by
  refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => ?_) hc
  have h1 : (1 : ℝ) ≤ (1 + kSq n) ^ 2 := by
    nlinarith [one_le_one_add_kSq n]
  calc ‖c n‖ = 1 * ‖c n‖ := (one_mul _).symm
    _ ≤ (1 + kSq n) ^ 2 * ‖c n‖ := mul_le_mul_of_nonneg_right h1 (norm_nonneg _)

theorem weightedSummable_one_add_kSq {c : Z3 → ℂ} (hc : WeightedSummable c) :
    Summable fun n => (1 + kSq n) * ‖c n‖ := by
  refine Summable.of_nonneg_of_le
    (fun n => mul_nonneg (by linarith [kSq_nonneg n]) (norm_nonneg _)) (fun n => ?_) hc
  have h1 : (1 + kSq n) ≤ (1 + kSq n) ^ 2 := by
    nlinarith [one_le_one_add_kSq n]
  exact mul_le_mul_of_nonneg_right h1 (norm_nonneg _)

theorem weightedSummable_kCLM {c : Z3 → ℂ} (hc : WeightedSummable c) :
    Summable fun n => ‖c n‖ * ‖kCLM n‖ := by
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_)
    (hc.mul_left 3)
  have h := norm_kCLM_le_three n
  have hw : (1 + kSq n) * ‖c n‖ ≤ (1 + kSq n) ^ 2 * ‖c n‖ :=
    mul_le_mul_of_nonneg_right (by nlinarith [one_le_one_add_kSq n]) (norm_nonneg _)
  calc ‖c n‖ * ‖kCLM n‖ ≤ ‖c n‖ * (3 * (1 + kSq n)) := by gcongr
    _ = 3 * ((1 + kSq n) * ‖c n‖) := by ring
    _ ≤ 3 * ((1 + kSq n) ^ 2 * ‖c n‖) := by gcongr

theorem weightedSummable_kCLM_sq {c : Z3 → ℂ} (hc : WeightedSummable c) :
    Summable fun n => ‖c n‖ * (3 * (1 + kSq n)) * (3 * (1 + kSq n)) := by
  refine Summable.of_nonneg_of_le (fun n => ?_) (fun n => ?_)
    (hc.mul_left 9)
  · exact mul_nonneg (mul_nonneg (norm_nonneg _) (by linarith [kSq_nonneg n]))
      (by linarith [kSq_nonneg n])
  · have hcalc : ‖c n‖ * (3 * (1 + kSq n)) * (3 * (1 + kSq n))
        = 9 * ((1 + kSq n) ^ 2 * ‖c n‖) := by ring
    rw [hcalc]

/-- Из весовой суммируемости следует `ℓ²`: `c ∈ H`. -/
theorem weightedSummable_memLp {c : Z3 → ℂ} (hc : WeightedSummable c) : Memℓp c 2 := by
  refine memℓp_two_of_summable ?_
  set b : Z3 → ℝ := fun n => (1 + kSq n) ^ 2 * ‖c n‖ with hb_def
  have hb : Summable b := hc
  have hb0 : ∀ n, 0 ≤ b n := fun n => by positivity
  have hbsq : Summable fun n => b n ^ 2 := by
    refine summable_of_sum_le (c := (∑' n, b n) ^ 2) (f := fun n => b n ^ 2)
      (show 0 ≤ (fun n => b n ^ 2) from fun n => by positivity) fun s => ?_
    have h1 : ∑ n ∈ s, b n ^ 2 ≤ (∑ n ∈ s, b n) ^ 2 := by
      calc ∑ n ∈ s, b n ^ 2 = ∑ n ∈ s, b n * b n := by simp [pow_two]
        _ ≤ ∑ n ∈ s, ∑ m ∈ s, b n * b m := by
            refine Finset.sum_le_sum fun n hn => ?_
            exact Finset.single_le_sum (fun m _ => mul_nonneg (hb0 n) (hb0 m)) hn
        _ = (∑ n ∈ s, b n) ^ 2 := by rw [sq, Finset.sum_mul_sum]
    have h2 : ∑ n ∈ s, b n ≤ ∑' n, b n := hb.sum_le_tsum s fun n _ => hb0 n
    have h3 : (0 : ℝ) ≤ ∑ n ∈ s, b n := Finset.sum_nonneg fun n _ => hb0 n
    have h4 : (0 : ℝ) ≤ ∑' n, b n := tsum_nonneg hb0
    calc ∑ n ∈ s, b n ^ 2 ≤ (∑ n ∈ s, b n) ^ 2 := h1
      _ ≤ (∑' n, b n) ^ 2 := by nlinarith
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) (hb.add hbsq)
  have hw : (1 : ℝ) ≤ (1 + kSq n) ^ 2 := by nlinarith [one_le_one_add_kSq n]
  have ha : (0 : ℝ) ≤ ‖c n‖ := norm_nonneg _
  rcases le_or_gt ‖c n‖ 1 with h | h
  · have h1 : ‖c n‖ ^ 2 ≤ ‖c n‖ := by nlinarith
    have h2 : ‖c n‖ ≤ b n := by
      rw [hb_def]
      simpa using mul_le_mul_of_nonneg_right hw ha
    nlinarith [sq_nonneg (b n)]
  · have hge : ‖c n‖ ≤ b n := by
      rw [hb_def]
      calc ‖c n‖ = 1 * ‖c n‖ := (one_mul _).symm
        _ ≤ (1 + kSq n) ^ 2 * ‖c n‖ := mul_le_mul_of_nonneg_right hw ha
    have h2 : ‖c n‖ ^ 2 ≤ b n ^ 2 := by
      have := mul_self_le_mul_self ha hge
      simpa [pow_two] using this
    nlinarith [sq_nonneg (b n)]

/-- Умножение на обратный CGO-символ сохраняет весовое пространство при `τ ≥ 1`. -/
theorem weightedSummable_cgoInverse (τ : ℝ) (hτ : 1 ≤ τ) {c : Z3 → ℂ}
    (hc : WeightedSummable c) :
    WeightedSummable fun n => (cgoSymbol τ n)⁻¹ * c n := by
  unfold WeightedSummable at hc ⊢
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) hc
  have hτ0 : (0 : ℝ) < τ := by linarith
  have hτinv : τ⁻¹ ≤ 1 := by
    have h := (inv_le_inv₀ hτ0 (by norm_num : (0:ℝ) < 1)).mpr hτ
    simpa using h
  have hc1 : ‖(cgoSymbol τ n)⁻¹‖ ≤ 1 :=
    (norm_inv_cgoSymbol_le τ hτ n).trans hτinv
  calc (1 + kSq n) ^ 2 * ‖(cgoSymbol τ n)⁻¹ * c n‖
      = (1 + kSq n) ^ 2 * (‖(cgoSymbol τ n)⁻¹‖ * ‖c n‖) := by
        rw [norm_mul]
    _ ≤ (1 + kSq n) ^ 2 * (1 * ‖c n‖) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hc1 (norm_nonneg _)) (by positivity)
    _ = (1 + kSq n) ^ 2 * ‖c n‖ := by ring

/-- Ряд плоских волн с коэффициентами `c`. -/
def evalCGOSeries (c : Z3 → ℂ) (x : X) : ℂ := ∑' n : Z3, c n * cgoWave n x

/-- Слагаемые ряда суммируемы, если коэффициенты суммируемы по модулю. -/
theorem summable_term {c : Z3 → ℂ} (hc : Summable fun n => ‖c n‖) (x : X) :
    Summable fun n => c n * cgoWave n x := by
  refine Summable.of_norm_bounded hc fun n => ?_
  rw [norm_mul, norm_cgoWave]
  exact le_of_eq (mul_one _)

/-- Ряд ограничен суммой модулей коэффициентов. -/
theorem norm_evalCGOSeries_le {c : Z3 → ℂ} (hc : Summable fun n => ‖c n‖) (x : X) :
    ‖evalCGOSeries c x‖ ≤ ∑' n, ‖c n‖ := by
  unfold evalCGOSeries
  refine (norm_tsum_le_tsum_norm (summable_term hc x).norm).trans ?_
  exact (summable_term hc x).norm.tsum_le_tsum (fun n => by rw [norm_mul, norm_cgoWave, mul_one]) hc

-- ============================================================================
-- Почленное дифференцирование
-- ============================================================================

/-- Норма производной слагаемого мажорируется весом. -/
theorem summable_norm_dWave {c : Z3 → ℂ} (hc : WeightedSummable c) :
    Summable fun n => ‖c n‖ * (3 * (1 + kSq n)) := by
  have h := (weightedSummable_one_add_kSq hc).mul_left 3
  refine h.congr fun n => ?_
  ring

/-- Первая производная ряда: почленно, по теореме Вейерштрасса. -/
theorem evalCGOSeries_hasFDerivAt {c : Z3 → ℂ} (hc : WeightedSummable c) (x : X) :
    HasFDerivAt (evalCGOSeries c) (∑' n, (c n) • dWave n x) x := by
  have hu : Summable fun n => ‖c n‖ * (3 * (1 + kSq n)) := summable_norm_dWave hc
  have h := hasFDerivAt_tsum
    (f := fun n (y : X) => c n * cgoWave n y)
    (f' := fun n (y : X) => (c n) • dWave n y)
    (u := fun n => ‖c n‖ * (3 * (1 + kSq n)))
    hu (fun n y => (hasFDerivAt_cgoWave n y).const_mul (c n))
    (fun n y => by
      rw [norm_smul]
      exact mul_le_mul_of_nonneg_left (norm_dWave n y) (norm_nonneg _))
    (summable_term (weightedSummable_norm hc) x) x
  exact h

/-- Производная ряда равна ряду производных. -/
theorem fderiv_evalCGOSeries {c : Z3 → ℂ} (hc : WeightedSummable c) (x : X) :
    fderiv ℝ (evalCGOSeries c) x = ∑' n, (c n) • dWave n x :=
  (evalCGOSeries_hasFDerivAt hc x).fderiv

/-- Ряд производных суммируем. -/
theorem summable_deriv_term {c : Z3 → ℂ} (hc : WeightedSummable c) (x : X) :
    Summable fun n => (c n) • dWave n x := by
  refine Summable.of_norm_bounded (summable_norm_dWave hc) fun n => ?_
  rw [norm_smul]
  exact mul_le_mul_of_nonneg_left (norm_dWave n x) (norm_nonneg _)

/-- Частная производная вдоль `coordVector i`. -/
def partialC (i : Fin 3) (u : X → ℂ) (x : X) : ℂ := fderiv ℝ u x (coordVector i)

/-- Значение производной плоской волны на `coordVector i`. -/
theorem dWave_coordVector (n : Z3) (x : X) (i : Fin 3) :
    dWave n x (coordVector i) = cgoWave n x * (Complex.I * (kVec n i : ℂ)) := by
  simp only [dWave, smul_apply, linC_apply, kDot_coordVector]
  ring

/-- Частная производная ряда: почленно. -/
theorem partialC_evalCGOSeries {c : Z3 → ℂ} (hc : WeightedSummable c) (i : Fin 3)
    (x : X) :
    partialC i (evalCGOSeries c) x
      = ∑' n, c n * cgoWave n x * Complex.I * (kVec n i : ℂ) := by
  have hsum := summable_deriv_term hc x
  have hterm : ∀ n, ((c n) • dWave n x) (coordVector i)
      = c n * cgoWave n x * Complex.I * (kVec n i : ℂ) := by
    intro n
    rw [smul_apply, dWave_coordVector]
    ring
  rw [partialC, fderiv_evalCGOSeries hc x]
  change (ContinuousLinearMap.apply ℝ ℂ (coordVector i)) (∑' n, c n • dWave n x) = _
  rw [(ContinuousLinearMap.apply ℝ ℂ (coordVector i)).map_tsum hsum]
  exact tsum_congr hterm

-- ============================================================================
-- Вторая производная
-- ============================================================================

/-- Суммируемость ряда вторых производных слагаемого. -/
theorem summable_second_term {c : Z3 → ℂ} (hc : WeightedSummable c) (i : Fin 3) (x : X) :
    Summable fun n => (c n * Complex.I * (kVec n i : ℂ)) • dWave n x := by
  refine Summable.of_norm_bounded (weightedSummable_kCLM_sq hc) fun n => ?_
  rw [norm_smul]
  have hk : ‖c n * Complex.I * (kVec n i : ℂ)‖ ≤ ‖c n‖ * (3 * (1 + kSq n)) := by
    rw [norm_mul, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left
      ((abs_kVec_le_one_add_kSq n i).trans (by linarith [one_le_one_add_kSq n]))
      (norm_nonneg _)
  calc ‖c n * Complex.I * (kVec n i : ℂ)‖ * ‖dWave n x‖
      ≤ (‖c n‖ * (3 * (1 + kSq n))) * (3 * (1 + kSq n)) :=
        mul_le_mul hk (norm_dWave n x) (norm_nonneg _)
          (mul_nonneg (norm_nonneg _) (by linarith [kSq_nonneg n]))
    _ = ‖c n‖ * (3 * (1 + kSq n)) * (3 * (1 + kSq n)) := by ring

/-- Суммируемость значений второй производной слагаемого вдоль `coordVector i`. -/
theorem summable_second_coord {c : Z3 → ℂ} (hc : WeightedSummable c) (i : Fin 3)
    (x : X) : Summable fun n => - c n * cgoWave n x * (kVec n i : ℂ) ^ 2 := by
  refine Summable.of_norm_bounded hc fun n => ?_
  have hk : |kVec n i| ≤ 1 + kSq n := abs_kVec_le_one_add_kSq n i
  have hnorm : ‖- c n * cgoWave n x * (kVec n i : ℂ) ^ 2‖
      = ‖c n‖ * |kVec n i| ^ 2 := by
    rw [show - c n * cgoWave n x * (kVec n i : ℂ) ^ 2
        = -((c n * cgoWave n x) * (kVec n i : ℂ) ^ 2) by ring]
    rw [norm_neg, norm_mul, norm_mul, norm_cgoWave, mul_one, norm_pow, Complex.norm_real,
      Real.norm_eq_abs]
  rw [hnorm]
  calc ‖c n‖ * |kVec n i| ^ 2 ≤ ‖c n‖ * (1 + kSq n) ^ 2 := by gcongr
    _ = (1 + kSq n) ^ 2 * ‖c n‖ := by ring

/-- Вторая производная частной производной ряда: почленно. -/
theorem hasFDerivAt_partialC {c : Z3 → ℂ} (hc : WeightedSummable c) (i : Fin 3)
    (x : X) :
    HasFDerivAt (fun y => partialC i (evalCGOSeries c) y)
      (∑' n, (c n * Complex.I * (kVec n i : ℂ)) • dWave n x) x := by
  have hfun : (fun y => partialC i (evalCGOSeries c) y)
      = fun y => ∑' n, (c n * Complex.I * (kVec n i : ℂ)) * cgoWave n y := by
    funext y
    rw [partialC_evalCGOSeries hc i y]
    exact tsum_congr fun n => by ring
  rw [hfun]
  have hu : Summable fun n => ‖c n‖ * (3 * (1 + kSq n)) * (3 * (1 + kSq n)) :=
    weightedSummable_kCLM_sq hc
  have hbound : ∀ n y, ‖(c n * Complex.I * (kVec n i : ℂ)) • dWave n y‖
      ≤ ‖c n‖ * (3 * (1 + kSq n)) * (3 * (1 + kSq n)) := by
    intro n y
    rw [norm_smul]
    have hk : ‖c n * Complex.I * (kVec n i : ℂ)‖ ≤ ‖c n‖ * (3 * (1 + kSq n)) := by
      rw [norm_mul, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_left
        ((abs_kVec_le_one_add_kSq n i).trans (by linarith [one_le_one_add_kSq n]))
        (norm_nonneg _)
    calc ‖c n * Complex.I * (kVec n i : ℂ)‖ * ‖dWave n y‖
        ≤ (‖c n‖ * (3 * (1 + kSq n))) * (3 * (1 + kSq n)) :=
          mul_le_mul hk (norm_dWave n y) (norm_nonneg _)
            (mul_nonneg (norm_nonneg _) (by linarith [kSq_nonneg n]))
      _ = ‖c n‖ * (3 * (1 + kSq n)) * (3 * (1 + kSq n)) := by ring
  have hf0 : Summable fun n => (c n * Complex.I * (kVec n i : ℂ)) * cgoWave n x := by
    refine Summable.of_norm_bounded (summable_norm_dWave hc) fun n => ?_
    rw [norm_mul, norm_cgoWave, mul_one]
    rw [norm_mul, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left
      ((abs_kVec_le_one_add_kSq n i).trans (by linarith [one_le_one_add_kSq n]))
      (norm_nonneg _)
  exact hasFDerivAt_tsum (f := fun n y => (c n * Complex.I * (kVec n i : ℂ)) * cgoWave n y)
    (f' := fun n y => (c n * Complex.I * (kVec n i : ℂ)) • dWave n y)
    (u := fun n => ‖c n‖ * (3 * (1 + kSq n)) * (3 * (1 + kSq n)))
    hu (fun n y => (hasFDerivAt_cgoWave n y).const_mul _) hbound hf0 x

/-- Вторая производная вдоль `coordVector i`: почленно. -/
theorem fderiv_partialC_coordVector {c : Z3 → ℂ} (hc : WeightedSummable c) (i : Fin 3)
    (x : X) :
    fderiv ℝ (fun y => partialC i (evalCGOSeries c) y) x (coordVector i)
      = ∑' n, - c n * cgoWave n x * (kVec n i : ℂ) ^ 2 := by
  have hsum := summable_second_term hc i x
  have hterm : ∀ n, ((c n * Complex.I * (kVec n i : ℂ)) • dWave n x) (coordVector i)
      = - c n * cgoWave n x * (kVec n i : ℂ) ^ 2 := by
    intro n
    rw [smul_apply, dWave_coordVector]
    calc c n * Complex.I * (kVec n i : ℂ) * (cgoWave n x * (Complex.I * (kVec n i : ℂ)))
        = c n * cgoWave n x * (Complex.I * Complex.I) * (kVec n i : ℂ) ^ 2 := by ring
      _ = - c n * cgoWave n x * (kVec n i : ℂ) ^ 2 := by
          rw [Complex.I_mul_I]
          ring
  rw [(hasFDerivAt_partialC hc i x).fderiv]
  change (ContinuousLinearMap.apply ℝ ℂ (coordVector i))
    (∑' n, (c n * Complex.I * (kVec n i : ℂ)) • dWave n x) = _
  rw [(ContinuousLinearMap.apply ℝ ℂ (coordVector i)).map_tsum hsum]
  exact tsum_congr hterm

/-- Комплексный лапласиан `Δu(x) = ∑ᵢ ∂ᵢ²u(x)`. -/
def laplaceC (u : X → ℂ) (x : X) : ℂ :=
  ∑ i : Fin 3, fderiv ℝ (fun y => partialC i u y) x (coordVector i)

/-- Квадрат модуля волнового вектора как комплексное число. -/
theorem sum_kVec_sq_complex (n : Z3) :
    ∑ i : Fin 3, (kVec n i : ℂ) ^ 2 = (kSq n : ℂ) := by
  rw [kSq]
  push_cast
  simp

/-- Лапласиан ряда: почленно, `Δ (exp (I k·x)) = -|k|² exp (I k·x)`. -/
theorem laplaceC_evalCGOSeries {c : Z3 → ℂ} (hc : WeightedSummable c) (x : X) :
    laplaceC (evalCGOSeries c) x = ∑' n, - c n * cgoWave n x * (kSq n : ℂ) := by
  rw [laplaceC]
  have h1 : ∀ i : Fin 3, fderiv ℝ (fun y => partialC i (evalCGOSeries c) y) x (coordVector i)
      = ∑' n, - c n * cgoWave n x * (kVec n i : ℂ) ^ 2 :=
    fun i => fderiv_partialC_coordVector hc i x
  simp only [h1]
  rw [← Summable.tsum_finsetSum
    (f := fun i n => - c n * cgoWave n x * (kVec n i : ℂ) ^ 2)
    (fun i _ => summable_second_coord hc i x)]
  exact tsum_congr fun n => by
    rw [← Finset.mul_sum, sum_kVec_sq_complex]

-- ============================================================================
-- Главное тождество `Δ + 2 ζ·∇`
-- ============================================================================

/-- Суммируемость лапласианного слагаемого. -/
theorem summable_laplace_term {c : Z3 → ℂ} (hc : WeightedSummable c) (x : X) :
    Summable fun n => - c n * cgoWave n x * (kSq n : ℂ) := by
  refine Summable.of_norm_bounded hc fun n => ?_
  have hk : (0 : ℝ) ≤ kSq n := kSq_nonneg n
  have hnorm : ‖- c n * cgoWave n x * (kSq n : ℂ)‖ = ‖c n‖ * kSq n := by
    rw [show - c n * cgoWave n x * (kSq n : ℂ)
        = -((c n * cgoWave n x) * (kSq n : ℂ)) by ring]
    rw [norm_neg, norm_mul, norm_mul, norm_cgoWave, mul_one, Complex.norm_real,
      Real.norm_eq_abs, abs_of_nonneg hk]
  rw [hnorm]
  calc ‖c n‖ * kSq n ≤ ‖c n‖ * (1 + kSq n) ^ 2 := by
        gcongr
        nlinarith [one_le_one_add_kSq n]
    _ = (1 + kSq n) ^ 2 * ‖c n‖ := by ring

/-- Суммируемость градиентного слагаемого. -/
theorem summable_grad_tsum {c : Z3 → ℂ} (hc : WeightedSummable c) (τ : ℝ) (x : X) :
    Summable fun n => c n * cgoWave n x * Complex.I *
      cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ)) := by
  refine Summable.of_norm_bounded ((weightedSummable_one_add_kSq hc).mul_left
    (∑ i : Fin 3, ‖zetaCGO τ i‖)) fun n => ?_
  have hdot : ‖cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))‖
      ≤ (∑ i : Fin 3, ‖zetaCGO τ i‖) * (1 + kSq n) := by
    unfold cgoDot
    calc ‖∑ i : Fin 3, zetaCGO τ i * (kVec n i : ℂ)‖
        ≤ ∑ i : Fin 3, ‖zetaCGO τ i * (kVec n i : ℂ)‖ := norm_sum_le _ _
      _ ≤ ∑ i : Fin 3, ‖zetaCGO τ i‖ * (1 + kSq n) := by
          refine Finset.sum_le_sum fun i _ => ?_
          rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
          exact mul_le_mul_of_nonneg_left (abs_kVec_le_one_add_kSq n i) (norm_nonneg _)
      _ = (∑ i : Fin 3, ‖zetaCGO τ i‖) * (1 + kSq n) := by rw [Finset.sum_mul]
  rw [show c n * cgoWave n x * Complex.I * cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))
      = c n * (Complex.I * cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))) * cgoWave n x
      by ring]
  rw [norm_mul, norm_mul, norm_cgoWave, mul_one]
  have hI : ‖Complex.I * cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))‖
      = ‖cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))‖ := by
    rw [norm_mul, Complex.norm_I, one_mul]
  rw [hI]
  calc ‖c n‖ * ‖cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))‖
      ≤ ‖c n‖ * ((∑ i : Fin 3, ‖zetaCGO τ i‖) * (1 + kSq n)) := by gcongr
    _ = (∑ i : Fin 3, ‖zetaCGO τ i‖) * ((1 + kSq n) * ‖c n‖) := by ring

/-- Суммируемость градиентного слагаемого для одной координаты. -/
theorem summable_grad_term {c : Z3 → ℂ} (hc : WeightedSummable c) (τ : ℝ) (i : Fin 3)
    (x : X) :
    Summable fun n => zetaCGO τ i * (c n * cgoWave n x * Complex.I * (kVec n i : ℂ)) := by
  refine Summable.of_norm_bounded ((weightedSummable_one_add_kSq hc).mul_left
    (‖zetaCGO τ i‖ * 3)) fun n => ?_
  rw [show zetaCGO τ i * (c n * cgoWave n x * Complex.I * (kVec n i : ℂ))
      = (zetaCGO τ i * Complex.I * (kVec n i : ℂ)) * c n * cgoWave n x by ring]
  rw [norm_mul, norm_mul, norm_cgoWave, mul_one]
  have hk : ‖zetaCGO τ i * Complex.I * (kVec n i : ℂ)‖ ≤ ‖zetaCGO τ i‖ * (3 * (1 + kSq n)) := by
    rw [norm_mul, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left
      ((abs_kVec_le_one_add_kSq n i).trans (by linarith [one_le_one_add_kSq n]))
      (norm_nonneg _)
  calc ‖zetaCGO τ i * Complex.I * (kVec n i : ℂ)‖ * ‖c n‖
      ≤ (‖zetaCGO τ i‖ * (3 * (1 + kSq n))) * ‖c n‖ := by gcongr
    _ = (‖zetaCGO τ i‖ * 3) * ((1 + kSq n) * ‖c n‖) := by ring

/-- Сумма `ζ·∇` по координатам: почленно. -/
theorem sum_grad_partialC {c : Z3 → ℂ} (hc : WeightedSummable c) (τ : ℝ) (x : X) :
    ∑ i : Fin 3, zetaCGO τ i * partialC i (evalCGOSeries c) x
      = ∑' n, c n * cgoWave n x * Complex.I *
          cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ)) := by
  have h1 : ∀ i : Fin 3, zetaCGO τ i * partialC i (evalCGOSeries c) x
      = ∑' n, zetaCGO τ i * (c n * cgoWave n x * Complex.I * (kVec n i : ℂ)) := by
    intro i
    rw [partialC_evalCGOSeries hc i x, tsum_mul_left]
  simp only [h1]
  rw [← Summable.tsum_finsetSum
    (f := fun i n => zetaCGO τ i * (c n * cgoWave n x * Complex.I * (kVec n i : ℂ)))
    (fun i _ => summable_grad_term hc τ i x)]
  exact tsum_congr fun n => by
    rw [cgoDot, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring

/-- Из весовой суммируемости: ряд дифференцируем. -/
theorem differentiable_evalCGOSeries {c : Z3 → ℂ} (hc : WeightedSummable c) :
    Differentiable ℝ (evalCGOSeries c) :=
  fun x => (evalCGOSeries_hasFDerivAt hc x).differentiableAt

/-- Приведение `ℕ∞`-неравенства к натуральному. -/
theorem natCast_le_one_iff {k : ℕ} (h : (k : ℕ∞) ≤ 1) : k ≤ 1 := by
  have h' : ((k : ℕ) : ℕ∞) ≤ ((1 : ℕ) : ℕ∞) := by simpa using h
  exact WithTop.coe_le_coe.mp h'

/-- Ряд гладок класса `C¹`. -/
theorem evalCGOSeries_contDiff_one {c : Z3 → ℂ} (hc : WeightedSummable c) :
    ContDiff ℝ 1 (evalCGOSeries c) := by
  let v : ℕ → Z3 → ℝ := fun k => if k = 0 then (fun n => ‖c n‖)
    else fun n => ‖c n‖ * (3 * (1 + kSq n))
  have hv : ∀ k : ℕ, (k : ℕ∞) ≤ 1 → Summable (v k) := by
    intro k hk
    match k with
    | 0 => simpa [v] using weightedSummable_norm hc
    | 1 => simpa [v] using summable_norm_dWave hc
    | k + 2 => exact absurd (natCast_le_one_iff hk) (by omega)
  have h'f : ∀ (k : ℕ) (n : Z3) (x : X), (k : ℕ∞) ≤ 1 →
      ‖iteratedFDeriv ℝ k (fun y => c n * cgoWave n y) x‖ ≤ v k n := by
    intro k n x hk
    match k with
    | 0 =>
        rw [norm_iteratedFDeriv_zero]
        have hv0 : v 0 n = ‖c n‖ := by simp [v]
        rw [hv0, norm_mul, norm_cgoWave, mul_one]
    | 1 =>
        rw [norm_iteratedFDeriv_one]
        have hv1 : v 1 n = ‖c n‖ * (3 * (1 + kSq n)) := by simp [v]
        rw [hv1]
        have hd := (hasFDerivAt_cgoWave n x).const_mul (c n)
        rw [hd.fderiv, norm_smul]
        exact mul_le_mul_of_nonneg_left (norm_dWave n x) (norm_nonneg _)
    | k + 2 => exact absurd (natCast_le_one_iff hk) (by omega)
  exact contDiff_tsum
    (f := fun n (y : X) => c n * cgoWave n y) (v := v) (N := 1)
    (fun n => ((contDiff_cgoWave n).of_le (by simp)).const_smul (c n)) hv h'f

/-- Гладкость `dWave`: `x ↦ exp (I k·x) • (I k·)`. -/
theorem contDiff_dWave (n : Z3) : ContDiff ℝ (⊤ : ℕ∞) (fun x => dWave n x) := by
  have h : (fun x => dWave n x) = fun x => cgoWave n x • linC n := rfl
  rw [h]
  exact (contDiff_cgoWave n).smul contDiff_const

/-- Производная `y ↦ c n • dWave n y` как непрерывное линейное отображение. -/
theorem hasFDerivAt_smul_dWave (c : Z3 → ℂ) (n : Z3) (x : X) :
    HasFDerivAt (fun y => (c n) • dWave n y)
      ((ContinuousLinearMap.smulRight (ContinuousLinearMap.id ℝ ℂ) (linC n)).comp
        ((c n) • dWave n x)) x := by
  have hψ : HasFDerivAt (fun z : ℂ => z • linC n)
      (ContinuousLinearMap.smulRight (ContinuousLinearMap.id ℝ ℂ) (linC n))
      (c n * cgoWave n x) := by
    have h : (fun z : ℂ => z • linC n)
        = (ContinuousLinearMap.smulRight (ContinuousLinearMap.id ℝ ℂ) (linC n)) := by
      ext z
      simp [ContinuousLinearMap.smulRight_apply]
    rw [h]
    exact (ContinuousLinearMap.smulRight (ContinuousLinearMap.id ℝ ℂ) (linC n)).hasFDerivAt
  have hscale : HasFDerivAt (fun y => c n * cgoWave n y) ((c n) • dWave n x) x :=
    (hasFDerivAt_cgoWave n x).const_mul (c n)
  have h := hψ.comp x hscale
  have hfun : (fun y => (c n) • dWave n y) = fun y => (c n * cgoWave n y) • linC n := by
    funext y
    rw [dWave]
    module
  rw [hfun]
  exact h

/-- Оценка нормы производной `y ↦ c n • dWave n y`. -/
theorem norm_fderiv_smul_dWave_le (c : Z3 → ℂ) (n : Z3) (x : X) :
    ‖(ContinuousLinearMap.smulRight (ContinuousLinearMap.id ℝ ℂ) (linC n)).comp
        ((c n) • dWave n x)‖ ≤ ‖c n‖ * (3 * (1 + kSq n)) * (3 * (1 + kSq n)) := by
  have hφ : ‖ContinuousLinearMap.smulRight (ContinuousLinearMap.id ℝ ℂ) (linC n)‖ ≤ ‖linC n‖ := by
    refine ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun z => ?_
    rw [ContinuousLinearMap.smulRight_apply, ContinuousLinearMap.id_apply, norm_smul]
    exact le_of_eq (mul_comm _ _)
  have hcomp : ‖(ContinuousLinearMap.smulRight (ContinuousLinearMap.id ℝ ℂ) (linC n)).comp
      ((c n) • dWave n x)‖ ≤ ‖linC n‖ * ‖(c n) • dWave n x‖ :=
    (ContinuousLinearMap.opNorm_comp_le _ _).trans
      (mul_le_mul hφ le_rfl (norm_nonneg _) (norm_nonneg _))
  have hlin : ‖linC n‖ ≤ ‖kCLM n‖ := by
    rw [linC]
    calc ‖Complex.I • (Complex.ofRealCLM.comp (kCLM n))‖
        = ‖Complex.ofRealCLM.comp (kCLM n)‖ := by
          rw [norm_smul, Complex.norm_I, one_mul]
      _ ≤ ‖Complex.ofRealCLM‖ * ‖kCLM n‖ := ContinuousLinearMap.opNorm_comp_le _ _
      _ = ‖kCLM n‖ := by rw [Complex.ofRealCLM_norm, one_mul]
  rw [norm_smul] at hcomp
  have h1 : ‖linC n‖ ≤ 3 * (1 + kSq n) := hlin.trans (norm_kCLM_le_three n)
  have h2 : ‖dWave n x‖ ≤ 3 * (1 + kSq n) := norm_dWave n x
  calc ‖(ContinuousLinearMap.smulRight (ContinuousLinearMap.id ℝ ℂ) (linC n)).comp
        ((c n) • dWave n x)‖
      ≤ ‖linC n‖ * (‖c n‖ * ‖dWave n x‖) := hcomp
    _ ≤ (3 * (1 + kSq n)) * (‖c n‖ * (3 * (1 + kSq n))) :=
        mul_le_mul h1 (mul_le_mul_of_nonneg_left h2 (norm_nonneg _))
          (by positivity) (by linarith [kSq_nonneg n])
    _ = ‖c n‖ * (3 * (1 + kSq n)) * (3 * (1 + kSq n)) := by ring

/-- Производная ряда гладка класса `C¹`. -/
theorem contDiff_fderiv_evalCGOSeries {c : Z3 → ℂ} (hc : WeightedSummable c) :
    ContDiff ℝ 1 (fun x => ∑' n, (c n) • dWave n x) := by
  let v : ℕ → Z3 → ℝ := fun k => if k = 0 then (fun n => ‖c n‖ * (3 * (1 + kSq n)))
    else fun n => ‖c n‖ * (3 * (1 + kSq n)) * (3 * (1 + kSq n))
  have hv : ∀ k : ℕ, (k : ℕ∞) ≤ 1 → Summable (v k) := by
    intro k hk
    match k with
    | 0 => simpa [v] using summable_norm_dWave hc
    | 1 => simpa [v] using weightedSummable_kCLM_sq hc
    | k + 2 => exact absurd (natCast_le_one_iff hk) (by omega)
  have h'f : ∀ (k : ℕ) (n : Z3) (x : X), (k : ℕ∞) ≤ 1 →
      ‖iteratedFDeriv ℝ k (fun y => (c n) • dWave n y) x‖ ≤ v k n := by
    intro k n x hk
    match k with
    | 0 =>
        rw [norm_iteratedFDeriv_zero]
        have hv0 : v 0 n = ‖c n‖ * (3 * (1 + kSq n)) := by simp [v]
        rw [hv0, norm_smul]
        exact mul_le_mul_of_nonneg_left (norm_dWave n x) (norm_nonneg _)
    | 1 =>
        rw [norm_iteratedFDeriv_one]
        have hv1 : v 1 n = ‖c n‖ * (3 * (1 + kSq n)) * (3 * (1 + kSq n)) := by simp [v]
        rw [hv1, (hasFDerivAt_smul_dWave c n x).fderiv]
        exact norm_fderiv_smul_dWave_le c n x
    | k + 2 => exact absurd (natCast_le_one_iff hk) (by omega)
  exact contDiff_tsum (f := fun n (y : X) => (c n) • dWave n y) (v := v) (N := 1)
    (fun n => ((contDiff_dWave n).of_le (by simp)).const_smul (c n)) hv h'f

/-- Ряд гладок класса `C²`. -/
theorem evalCGOSeries_contDiff_two {c : Z3 → ℂ} (hc : WeightedSummable c) :
    ContDiff ℝ 2 (evalCGOSeries c) :=
  (contDiff_succ_iff_hasFDerivAt (n := 1) (f := evalCGOSeries c) (𝕜 := ℝ)).mpr
    ⟨fun x => ∑' n, (c n) • dWave n x,
      contDiff_fderiv_evalCGOSeries hc, fun x => evalCGOSeries_hasFDerivAt hc x⟩

-- ============================================================================
-- Принадлежность `L²` на ограниченной области
-- ============================================================================

/-- Ограниченная область имеет конечную меру. -/
theorem isFiniteMeasure_restrict_of_bounded {Ω : Set X} (hΩ : Bornology.IsBounded Ω) :
    IsFiniteMeasure (volume.restrict Ω) :=
  isFiniteMeasure_restrict.mpr hΩ.measure_lt_top.ne

/-- Вещественная часть ряда принадлежит `L²` на ограниченной области. -/
theorem evalCGOSeries_memLp_re {c : Z3 → ℂ} (hc : WeightedSummable c) {Ω : Set X}
    (hΩ : Bornology.IsBounded Ω) :
    MemLp (fun x => (evalCGOSeries c x).re) 2 (volume.restrict Ω) := by
  haveI := isFiniteMeasure_restrict_of_bounded hΩ
  have hcont : Continuous fun x => (evalCGOSeries c x).re :=
    Complex.continuous_re.comp (differentiable_evalCGOSeries hc).continuous
  refine MemLp.of_bound hcont.aestronglyMeasurable (∑' n, ‖c n‖) ?_
  filter_upwards with x
  rw [Real.norm_eq_abs]
  exact (Complex.abs_re_le_norm _).trans (norm_evalCGOSeries_le (weightedSummable_norm hc) x)

/-- Мнимая часть ряда принадлежит `L²` на ограниченной области. -/
theorem evalCGOSeries_memLp_im {c : Z3 → ℂ} (hc : WeightedSummable c) {Ω : Set X}
    (hΩ : Bornology.IsBounded Ω) :
    MemLp (fun x => (evalCGOSeries c x).im) 2 (volume.restrict Ω) := by
  haveI := isFiniteMeasure_restrict_of_bounded hΩ
  have hcont : Continuous fun x => (evalCGOSeries c x).im :=
    Complex.continuous_im.comp (differentiable_evalCGOSeries hc).continuous
  refine MemLp.of_bound hcont.aestronglyMeasurable (∑' n, ‖c n‖) ?_
  filter_upwards with x
  rw [Real.norm_eq_abs]
  exact (Complex.abs_im_le_norm _).trans (norm_evalCGOSeries_le (weightedSummable_norm hc) x)

/-- Главное тождество: `(Δ + 2 ζ·∇) (∑ uₙ exp (I kₙ·x)) = ∑ fₙ exp (I kₙ·x)`,
если `uₙ = pₙ⁻¹ fₙ` и `pₙ = -|kₙ|² + 2 I ζ·kₙ` — CGO-символ. -/
theorem laplaceC_evalCGOSeries_add_grad (τ : ℝ) (hτ : 1 ≤ τ) {f : Z3 → ℂ}
    (hf : WeightedSummable f) (x : X) :
    laplaceC (evalCGOSeries fun n => (cgoSymbol τ n)⁻¹ * f n) x
        + 2 * (∑ i : Fin 3,
            zetaCGO τ i * partialC i (evalCGOSeries fun n => (cgoSymbol τ n)⁻¹ * f n) x)
      = evalCGOSeries f x := by
  set u : Z3 → ℂ := fun n => (cgoSymbol τ n)⁻¹ * f n with hu_def
  have hu : WeightedSummable u := weightedSummable_cgoInverse τ hτ hf
  have hun : ∀ n, u n = (cgoSymbol τ n)⁻¹ * f n := fun n => by rw [hu_def]
  rw [laplaceC_evalCGOSeries hu x, sum_grad_partialC hu τ x]
  rw [← tsum_mul_left]
  rw [← Summable.tsum_add (summable_laplace_term hu x) ((summable_grad_tsum hu τ x).mul_left 2)]
  refine (tsum_congr fun n => ?_).trans rfl
  have hp : cgoSymbol τ n ≠ 0 := cgoSymbol_ne_zero τ hτ n
  have hsym : cgoSymbol τ n
      = -((kSq n : ℂ)) + 2 * Complex.I * cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ)) := by
    rw [cgoSymbol, sum_kVec_sq_complex]
  calc - u n * cgoWave n x * (kSq n : ℂ)
        + 2 * (u n * cgoWave n x * Complex.I *
            cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ)))
      = u n * cgoWave n x *
          (-((kSq n : ℂ)) + 2 * Complex.I * cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))) := by
        ring
    _ = u n * cgoWave n x * cgoSymbol τ n := by rw [hsym]
    _ = f n * cgoWave n x := by
        rw [hun]
        calc ((cgoSymbol τ n)⁻¹ * f n) * cgoWave n x * cgoSymbol τ n
            = f n * cgoWave n x * ((cgoSymbol τ n)⁻¹ * cgoSymbol τ n) := by ring
          _ = f n * cgoWave n x := by rw [inv_mul_cancel₀ hp, mul_one]

end

end Tev.L01.Continuum.Calderon
