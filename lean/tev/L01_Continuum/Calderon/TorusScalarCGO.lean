import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.CGO_Estimates
import tev.L01_Continuum.Calderon.TorusCGOInvertibility
import tev.L01_Continuum.Calderon.TorusCGOSolver
import tev.L01_Continuum.Calderon.TorusFourierBridge

/-!
# Фаза C.4g: скалярный CGO-конвейер (предел остатков и инъективность Фурье)

Связка между плоскими волнами `exp (I k·x)` и преобразованием Фурье на `ℝ³`:

* `cgoWaveMod` — плоская волна `exp (I k·x)` для произвольного `k : Fin 3 → ℝ`,
  с единичным модулем и непрерывностью;
* `integral_cgoWaveMod_eq_fourier` — интеграл `∫ f x · exp (I k·x)` совпадает со
  значением преобразования Фурье в точке `-(1/2π) • k`;
* `cgo_orthogonality_limit` — если интегральное тождество с остатками `r₁, r₂`
  порядка `C/τ` обращается в нуль при всех `τ`, то обращается в нуль и главный
  интеграл (предел `τ → ∞`);
* `scalar_cgo_uniqueness` — инъективность: если `∫ δq · exp (I k·x) = 0` для всех
  `k`, то `δq = 0` (для гладкой финитной `δq`);
* связь с `TorusFourierBridge` и `TorusCGOInvertibility`: остаток решения
  `evalCGOSeries ((cgoSymbol τ n)⁻¹ * f n)` имеет `L²`-норму `O(1/τ)`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.haveILetI false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators ENNReal Topology
open scoped FourierTransform
open scoped InnerProduct RealInnerProductSpace
open scoped Real

-- ============================================================================
-- 1. Плоская CGO-волна `exp (I k·x)`
-- ============================================================================

/-- Плоская волна `exp (I k·x)` для произвольного волнового вектора `k : Fin 3 → ℝ`. -/
def cgoWaveMod (k : Fin 3 → ℝ) (x : X) : ℂ :=
  Complex.exp (Complex.I * ((∑ i, k i * x i : ℝ) : ℂ))

/-- Модуль плоской волны равен единице. -/
theorem norm_cgoWaveMod (k : Fin 3 → ℝ) (x : X) : ‖cgoWaveMod k x‖ = 1 := by
  rw [cgoWaveMod, mul_comm, Complex.norm_exp_ofReal_mul_I]

/-- Плоская волна непрерывна. -/
theorem continuous_cgoWaveMod (k : Fin 3 → ℝ) : Continuous (cgoWaveMod k) := by
  unfold cgoWaveMod
  fun_prop

/-- Плоская волна `cgoWaveMod` совпадает с `cgoWave` для решёточного `k = kVec n`. -/
theorem cgoWaveMod_kVec (n : Z3) (x : X) : cgoWaveMod (kVec n) x = cgoWave n x := rfl

/-- Скалярное произведение в `ℝ³` как сумма произведений координат:
`⟪x, k⟫ = ∑ i, k i * x i`. -/
theorem inner_eq_sum_mul (x k : X) : ⟪x, k⟫ = ∑ i, k i * x i := by
  have h := EuclideanSpace.inner_eq_star_dotProduct x k
  simpa [dotProduct, Pi.star_apply] using h

-- ============================================================================
-- 2. Связь с преобразованием Фурье
-- ============================================================================

/-- Точка Фурье `-(1/2π) • k` как элемент `X`. -/
def fourierPoint (k : Fin 3 → ℝ) : X := WithLp.toLp 2 fun i => -(1 / (2 * π)) * k i

@[simp] theorem fourierPoint_apply (k : Fin 3 → ℝ) (i : Fin 3) :
    fourierPoint k i = -(1 / (2 * π)) * k i := by
  simp [fourierPoint]

/-- Скалярное произведение с точкой Фурье: `⟪x, -(1/2π) • k⟫ = -(1/2π) ∑ kᵢ xᵢ`. -/
theorem inner_fourierPoint (x : X) (k : Fin 3 → ℝ) :
    ⟪x, fourierPoint k⟫ = -(1 / (2 * π)) * (∑ i, k i * x i) := by
  rw [inner_eq_sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by rw [fourierPoint_apply]; ring

/-- Плоская волна как характер Фурье в точке `fourierPoint k`. -/
theorem cgoWaveMod_eq_fourierChar (k : Fin 3 → ℝ) (x : X) :
    cgoWaveMod k x = (Real.fourierChar (-⟪x, fourierPoint k⟫) : ℂ) := by
  have harg : (2 * π * (-⟪x, fourierPoint k⟫) : ℝ) = ∑ i, k i * x i := by
    rw [inner_fourierPoint]
    have hπ : (π : ℝ) ≠ 0 := Real.pi_ne_zero
    field_simp
  rw [cgoWaveMod, mul_comm, Real.fourierChar_apply, harg]

/-- Интеграл `∫ f x · exp (I k·x)` есть преобразование Фурье `𝓕 f` в точке
`fourierPoint k`. -/
theorem integral_cgoWaveMod_eq_fourier (f : X → ℂ) (k : Fin 3 → ℝ) :
    ∫ x, f x * cgoWaveMod k x = 𝓕 f (fourierPoint k) := by
  rw [Real.fourier_eq]
  apply integral_congr_ae
  filter_upwards with x
  rw [cgoWaveMod_eq_fourierChar, Circle.smul_def, mul_comm, smul_eq_mul]

/-- Точка Фурье пробегает всё `X`: для любого `w` найдётся `k` с `fourierPoint k = w`. -/
theorem fourierPoint_surjective : Function.Surjective (fourierPoint : (Fin 3 → ℝ) → X) := by
  intro w
  refine ⟨fun i => -(2 * π) * w i, ?_⟩
  ext i
  rw [fourierPoint_apply]
  have hπ : (π : ℝ) ≠ 0 := Real.pi_ne_zero
  field_simp

-- ============================================================================
-- 2'. Оценки в L²: из `eLpNorm` и Гёльдера
-- ============================================================================

/-- Из оценки `eLpNorm g 2 ≤ ofReal c` следует `(∫ ‖g‖²)^{1/2} ≤ c`. -/
lemma rpow_half_integral_norm_sq_le_of_eLpNorm_le {μ : Measure X} {g : X → ℂ} {c : ℝ}
    (hg : MemLp g 2 μ) (hc : 0 ≤ c)
    (h : eLpNorm g 2 μ ≤ ENNReal.ofReal c) :
    (∫ x, ‖g x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) ≤ c := by
  have h2 : (2 : ℝ≥0∞) ≠ 0 := by norm_num
  have h2' : (2 : ℝ≥0∞) ≠ ∞ := by norm_num
  rw [hg.eLpNorm_eq_integral_rpow_norm h2 h2'] at h
  norm_num at h
  exact (ENNReal.ofReal_le_ofReal_iff hc).mp h

/-- Неравенство Гёльдера для интеграла произведения норм двух `L²`-функций. -/
lemma integral_norm_mul_le {μ : Measure X} {g h : X → ℂ}
    (hg : MemLp g 2 μ) (hh : MemLp h 2 μ) :
    ∫ x, ‖g x‖ * ‖h x‖ ∂μ ≤
      (∫ x, ‖g x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) *
        (∫ x, ‖h x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) := by
  have hpq : (2 : ℝ).HolderConjugate 2 :=
    Real.holderConjugate_iff.mpr ⟨by norm_num, by norm_num⟩
  have hg' : MemLp g (ENNReal.ofReal 2) μ := by simpa using hg
  have hh' : MemLp h (ENNReal.ofReal 2) μ := by simpa using hh
  have hmain := integral_mul_norm_le_Lp_mul_Lq (μ := μ) hpq hg' hh'
  simpa [Real.rpow_two, one_div] using hmain

/-- Оценка нормы главного интеграла через остатки. Требует `L²`-оценок на
`f, r₁, r₂`, равномерной оценки `‖r₂‖ ≤ C` и интегрального тождества. -/
lemma norm_main_integral_le
    (μ : Measure X) [IsFiniteMeasure μ] (f w r₁ r₂ : X → ℂ) (C : ℝ)
    (hf : MemLp f 2 μ) (hwc : Continuous w) (hw : ∀ x, ‖w x‖ = 1)
    (hr₁ : MemLp r₁ 2 μ) (hr₂ : MemLp r₂ 2 μ)
    (hr₂bd : ∀ᵐ x ∂μ, ‖r₂ x‖ ≤ C) (hC : 0 ≤ C)
    (hId : ∫ x, f x * w x * (1 + r₁ x) * (1 + r₂ x) ∂μ = 0) :
    ‖∫ x, f x * w x ∂μ‖ ≤
      (∫ x, ‖f x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) * (2 + C) *
        ((∫ x, ‖r₁ x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) +
         (∫ x, ‖r₂ x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ)) := by
  have hwc_meas : AEStronglyMeasurable w μ := hwc.aestronglyMeasurable
  have hfw_mem : MemLp (fun x => f x * w x) 2 μ :=
    hf.congr_norm (hf.aestronglyMeasurable.mul hwc_meas) <| by
      filter_upwards with x
      rw [norm_mul, hw x, mul_one]
  have hfw_int : Integrable (fun x => f x * w x) μ :=
    MemLp.integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2) hfw_mem
  have hfw_r₁_int : Integrable (fun x => f x * w x * r₁ x) μ :=
    MemLp.integrable_mul hfw_mem hr₁
  have hfw_r₂_int : Integrable (fun x => f x * w x * r₂ x) μ :=
    MemLp.integrable_mul hfw_mem hr₂
  have hfw_r₁_r₂_int : Integrable (fun x => f x * w x * r₁ x * r₂ x) μ := by
    refine (hfw_r₁_int.norm.const_mul C).mono' ?_ ?_
    · exact ((hfw_mem.aestronglyMeasurable.mul hr₁.aestronglyMeasurable).mul
        hr₂.aestronglyMeasurable)
    · filter_upwards [hr₂bd] with x hx
      rw [norm_mul]
      calc ‖f x * w x * r₁ x‖ * ‖r₂ x‖ ≤ ‖f x * w x * r₁ x‖ * C :=
            mul_le_mul_of_nonneg_left hx (norm_nonneg _)
        _ = C * ‖f x * w x * r₁ x‖ := by ring
  have hF_int : Integrable (fun x => f x * w x * (1 + r₁ x) * (1 + r₂ x)) μ := by
    have heq : (fun x => f x * w x * (1 + r₁ x) * (1 + r₂ x))
        = fun x => f x * w x + f x * w x * r₁ x + f x * w x * r₂ x
            + f x * w x * r₁ x * r₂ x := by
      funext x; ring
    rw [heq]
    exact ((hfw_int.add hfw_r₁_int).add hfw_r₂_int).add hfw_r₁_r₂_int
  have hEq : ∫ x, f x * w x ∂μ
      = ∫ x, (f x * w x - f x * w x * (1 + r₁ x) * (1 + r₂ x)) ∂μ := by
    rw [integral_sub hfw_int hF_int, hId, sub_zero]
  have hfr₁_int : Integrable (fun x => f x * r₁ x) μ := MemLp.integrable_mul hf hr₁
  have hfr₂_int : Integrable (fun x => f x * r₂ x) μ := MemLp.integrable_mul hf hr₂
  have hnorm₁_int : Integrable (fun x => ‖f x‖ * ‖r₁ x‖) μ := by
    have h := hfr₁_int.norm
    simpa only [norm_mul] using h
  have hnorm₂_int : Integrable (fun x => ‖f x‖ * ‖r₂ x‖) μ := by
    have h := hfr₂_int.norm
    simpa only [norm_mul] using h
  have hg_int : Integrable (fun x => ‖f x‖ * (2 + C) * (‖r₁ x‖ + ‖r₂ x‖)) μ := by
    have h := (hnorm₁_int.add hnorm₂_int).const_mul (2 + C)
    refine h.congr ?_
    filter_upwards with x
    simp only [Pi.add_apply]
    ring
  have hpt : ∀ᵐ x ∂μ, ‖f x * w x - f x * w x * (1 + r₁ x) * (1 + r₂ x)‖
      ≤ ‖f x‖ * (2 + C) * (‖r₁ x‖ + ‖r₂ x‖) := by
    filter_upwards [hr₂bd] with x hx
    have htri : ‖r₁ x + r₂ x + r₁ x * r₂ x‖
        ≤ ‖r₁ x‖ + ‖r₂ x‖ + ‖r₁ x‖ * ‖r₂ x‖ := by
      have h1 : ‖r₁ x + r₂ x + r₁ x * r₂ x‖
          ≤ ‖r₁ x + r₂ x‖ + ‖r₁ x * r₂ x‖ := norm_add_le _ _
      have h2 : ‖r₁ x + r₂ x‖ ≤ ‖r₁ x‖ + ‖r₂ x‖ := norm_add_le _ _
      rw [norm_mul] at h1
      linarith
    have htri' : ‖r₁ x + r₂ x + r₁ x * r₂ x‖
        ≤ (2 + C) * (‖r₁ x‖ + ‖r₂ x‖) := by
      have hxr : ‖r₁ x‖ * ‖r₂ x‖ ≤ ‖r₁ x‖ * C :=
        mul_le_mul_of_nonneg_left hx (norm_nonneg _)
      have h1C : (1 : ℝ) ≤ 2 + C := by linarith
      nlinarith [norm_nonneg (r₁ x), norm_nonneg (r₂ x)]
    calc ‖f x * w x - f x * w x * (1 + r₁ x) * (1 + r₂ x)‖
        = ‖f x‖ * ‖r₁ x + r₂ x + r₁ x * r₂ x‖ := by
          rw [show f x * w x - f x * w x * (1 + r₁ x) * (1 + r₂ x)
              = -(f x * w x * (r₁ x + r₂ x + r₁ x * r₂ x)) by ring]
          rw [norm_neg, norm_mul, norm_mul, hw x, mul_one]
      _ ≤ ‖f x‖ * ((2 + C) * (‖r₁ x‖ + ‖r₂ x‖)) :=
          mul_le_mul_of_nonneg_left htri' (norm_nonneg _)
      _ = ‖f x‖ * (2 + C) * (‖r₁ x‖ + ‖r₂ x‖) := by ring
  have hdiff_int : Integrable
      (fun x => ‖f x * w x - f x * w x * (1 + r₁ x) * (1 + r₂ x)‖) μ :=
    hg_int.mono'
      (((hf.aestronglyMeasurable.mul hwc_meas).sub
        (((hf.aestronglyMeasurable.mul hwc_meas).mul
          (aestronglyMeasurable_const.add hr₁.aestronglyMeasurable)).mul
          (aestronglyMeasurable_const.add hr₂.aestronglyMeasurable))).norm)
      (by simpa only [norm_norm] using hpt)
  have hstep : ‖∫ x, f x * w x ∂μ‖
      ≤ ∫ x, ‖f x‖ * (2 + C) * (‖r₁ x‖ + ‖r₂ x‖) ∂μ := by
    calc ‖∫ x, f x * w x ∂μ‖
        = ‖∫ x, (f x * w x - f x * w x * (1 + r₁ x) * (1 + r₂ x)) ∂μ‖ := by
          rw [hEq]
      _ ≤ ∫ x, ‖f x * w x - f x * w x * (1 + r₁ x) * (1 + r₂ x)‖ ∂μ :=
          norm_integral_le_integral_norm _
      _ ≤ ∫ x, ‖f x‖ * (2 + C) * (‖r₁ x‖ + ‖r₂ x‖) ∂μ :=
          integral_mono_ae hdiff_int hg_int hpt
  have hI₁ : ∫ x, ‖f x‖ * ‖r₁ x‖ ∂μ
      ≤ (∫ x, ‖f x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) * (∫ x, ‖r₁ x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) :=
    integral_norm_mul_le hf hr₁
  have hI₂ : ∫ x, ‖f x‖ * ‖r₂ x‖ ∂μ
      ≤ (∫ x, ‖f x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) * (∫ x, ‖r₂ x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) :=
    integral_norm_mul_le hf hr₂
  have hnorm_int : ∫ x, ‖f x‖ * (2 + C) * (‖r₁ x‖ + ‖r₂ x‖) ∂μ
      = (2 + C) * (∫ x, ‖f x‖ * ‖r₁ x‖ ∂μ + ∫ x, ‖f x‖ * ‖r₂ x‖ ∂μ) := by
    rw [← integral_add hnorm₁_int hnorm₂_int, ← integral_const_mul]
    apply integral_congr_ae
    filter_upwards with x
    ring
  refine hstep.trans ?_
  rw [hnorm_int]
  calc (2 + C) * (∫ x, ‖f x‖ * ‖r₁ x‖ ∂μ + ∫ x, ‖f x‖ * ‖r₂ x‖ ∂μ)
      ≤ (2 + C) * ((∫ x, ‖f x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) *
            (∫ x, ‖r₁ x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ)
          + (∫ x, ‖f x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) * (∫ x, ‖r₂ x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ)) := by
        apply mul_le_mul_of_nonneg_left _ (by linarith)
        linarith [hI₁, hI₂]
    _ = (∫ x, ‖f x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) * (2 + C) *
        ((∫ x, ‖r₁ x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) +
         (∫ x, ‖r₂ x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ)) := by ring

/-- Предел остатков: если интегральное тождество с остатками порядка `C/τ`
выполняется при всех `τ ≥ τ₀`, то главный интеграл равен нулю. -/
theorem cgo_orthogonality_limit
    (Ω : Set X) (hΩb : Bornology.IsBounded Ω)
    (δq : X → ℝ) (k : Fin 3 → ℝ)
    (r₁ r₂ : ℝ → X → ℂ) (C τ₀ : ℝ) (hC : 0 ≤ C)
    (hδq : MemLp (fun x => (δq x : ℂ)) 2 (volume.restrict Ω))
    (hr₁ : ∀ τ, τ₀ ≤ τ → MemLp (r₁ τ) 2 (volume.restrict Ω))
    (hr₁b : ∀ τ, τ₀ ≤ τ →
      eLpNorm (r₁ τ) 2 (volume.restrict Ω) ≤ ENNReal.ofReal (C / τ))
    (hr₂ : ∀ τ, τ₀ ≤ τ → MemLp (r₂ τ) 2 (volume.restrict Ω))
    (hr₂b : ∀ τ, τ₀ ≤ τ →
      eLpNorm (r₂ τ) 2 (volume.restrict Ω) ≤ ENNReal.ofReal (C / τ))
    (hr₂bd : ∀ τ, τ₀ ≤ τ → ∀ᵐ x ∂(volume.restrict Ω), ‖r₂ τ x‖ ≤ C / τ)
    (hId : ∀ τ, τ₀ ≤ τ →
      ∫ x in Ω, (δq x : ℂ) * cgoWaveMod k x * (1 + r₁ τ x) * (1 + r₂ τ x) = 0) :
    ∫ x in Ω, (δq x : ℂ) * cgoWaveMod k x = 0 := by
  haveI := isFiniteMeasure_restrict_of_bounded hΩb
  let μ : Measure X := volume.restrict Ω
  let f : X → ℂ := fun x => (δq x : ℂ)
  let w : X → ℂ := cgoWaveMod k
  have hwc : Continuous w := continuous_cgoWaveMod k
  have hw : ∀ x, ‖w x‖ = 1 := norm_cgoWaveMod k
  set A : ℝ := (∫ x, ‖f x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) with hA
  have hA0 : 0 ≤ A := Real.rpow_nonneg (integral_nonneg fun x => by positivity) _
  have hRlim : Tendsto (fun τ : ℝ => A * (2 + C / τ) * (C / τ + C / τ)) atTop (𝓝 0) := by
    have h1 : Tendsto (fun τ : ℝ => C / τ) atTop (𝓝 0) := by
      simpa [div_eq_mul_inv] using tendsto_inv_atTop_zero.const_mul C
    have h2 : Tendsto (fun τ : ℝ => A * (2 + C / τ)) atTop (𝓝 (A * 2)) := by
      simpa using tendsto_const_nhds.mul (tendsto_const_nhds.add h1)
    have h3 : Tendsto (fun τ : ℝ => C / τ + C / τ) atTop (𝓝 0) := by
      simpa using h1.add h1
    simpa using h2.mul h3
  have hevent : ∀ᶠ τ in atTop, ‖∫ x, f x * w x ∂μ‖ ≤ A * (2 + C / τ) * (C / τ + C / τ) := by
    apply eventually_atTop.mpr
    refine ⟨max τ₀ 1, fun τ hτ => ?_⟩
    have hτ' : τ₀ ≤ τ := le_trans (le_max_left _ _) hτ
    have hτ1 : 1 ≤ τ := le_trans (le_max_right _ _) hτ
    have hτ0 : 0 < τ := by linarith
    have hCτ : 0 ≤ C / τ := div_nonneg hC hτ0.le
    have hmain := norm_main_integral_le μ f w (r₁ τ) (r₂ τ) (C / τ) hδq hwc hw
      (hr₁ τ hτ') (hr₂ τ hτ') (hr₂bd τ hτ') hCτ (hId τ hτ')
    have hB₁ : (∫ x, ‖r₁ τ x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) ≤ C / τ :=
      rpow_half_integral_norm_sq_le_of_eLpNorm_le (hr₁ τ hτ') hCτ (hr₁b τ hτ')
    have hB₂ : (∫ x, ‖r₂ τ x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) ≤ C / τ :=
      rpow_half_integral_norm_sq_le_of_eLpNorm_le (hr₂ τ hτ') hCτ (hr₂b τ hτ')
    have h2C : (0 : ℝ) ≤ 2 + C / τ := by linarith
    have hsum : (∫ x, ‖r₁ τ x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ)
        + (∫ x, ‖r₂ τ x‖ ^ 2 ∂μ) ^ (1 / 2 : ℝ) ≤ C / τ + C / τ := by
      linarith [hB₁, hB₂]
    exact hmain.trans (mul_le_mul_of_nonneg_left hsum (mul_nonneg hA0 h2C))
  have hle : ‖∫ x, f x * w x ∂μ‖ ≤ 0 :=
    le_of_tendsto_of_tendsto tendsto_const_nhds hRlim hevent
  have hzero : ‖∫ x, f x * w x ∂μ‖ = 0 := le_antisymm hle (norm_nonneg _)
  exact norm_eq_zero.mp hzero

-- ============================================================================
-- 3. Инъективность преобразования Фурье
-- ============================================================================

/-- Обращение Фурье: непрерывная интегрируемая функция с интегрируемым
преобразованием Фурье восстанавливается из него. -/
theorem eq_fourierInv_fourier (f : X → ℂ) (hf : Continuous f)
    (hint : Integrable f) (hFint : Integrable (𝓕 f)) : f = 𝓕⁻ (𝓕 f) :=
  (hf.fourierInv_fourier_eq hint hFint).symm

/-- Если преобразование Фурье непрерывной интегрируемой функции с интегрируемым
преобразованием Фурье равно нулю, то функция равна нулю. -/
theorem eq_zero_of_fourier_eq_zero (f : X → ℂ) (hf : Continuous f)
    (hint : Integrable f) (hFint : Integrable (𝓕 f)) (h0 : 𝓕 f = 0) : f = 0 := by
  rw [eq_fourierInv_fourier f hf hint hFint, h0]
  funext x
  rw [Real.fourierInv_eq]
  simp

/-- Инъективность Фурье для плоских волн: если все интегралы
`∫ x ∈ Ω, δq x · exp (I k·x)` равны нулю и `δq` гладка с компактным носителем в `Ω`,
то `δq = 0` на `Ω`. -/
theorem scalar_cgo_uniqueness
    (Ω : Set X) (δq : X → ℝ)
    (hδq : ContDiff ℝ (⊤ : ℕ∞) δq) (hsupp : HasCompactSupport δq)
    (hsub : Function.support δq ⊆ Ω)
    (horth : ∀ k : Fin 3 → ℝ, ∫ x in Ω, (δq x : ℂ) * cgoWaveMod k x = 0) :
    ∀ x ∈ Ω, δq x = 0 := by
  let f : X → ℂ := fun x => (δq x : ℂ)
  have hcont : Continuous f := Complex.continuous_ofReal.comp hδq.continuous
  have hsuppf : HasCompactSupport f :=
    hsupp.comp_left (g := fun r : ℝ => (r : ℂ)) (by simp)
  have hint : Integrable f := hcont.integrable_of_hasCompactSupport hsuppf
  have hF : ∀ w : X, 𝓕 f w = 0 := by
    intro w
    obtain ⟨k, hk⟩ := fourierPoint_surjective w
    rw [← hk, ← integral_cgoWaveMod_eq_fourier f k]
    have hzero : ∀ x, x ∉ Ω → f x * cgoWaveMod k x = 0 := by
      intro x hx
      have h0 : δq x = 0 := by
        by_contra h
        exact hx (hsub (Function.mem_support.mpr h))
      simp [f, h0]
    calc ∫ x, f x * cgoWaveMod k x
        = ∫ x in Ω, f x * cgoWaveMod k x :=
          (setIntegral_eq_integral_of_forall_compl_eq_zero hzero).symm
      _ = 0 := horth k
  have hFint : Integrable (𝓕 f) := by
    have hFzero : 𝓕 f = (0 : X → ℂ) := funext hF
    rw [hFzero]
    exact integrable_zero X ℂ volume
  have hf0 : f = 0 := eq_zero_of_fourier_eq_zero f hcont hint hFint (funext hF)
  intro x _
  have hx : f x = 0 := by rw [hf0]; rfl
  exact Complex.ofReal_eq_zero.mp hx

-- ============================================================================
-- 4. Связь с `TorusFourierBridge` и `TorusCGOInvertibility`
-- ============================================================================

/-- Остаток CGO-решения: ряд с коэффициентами `pₙ⁻¹ fₙ`, где `pₙ = cgoSymbol τ n`. -/
def cgoRemainder (τ : ℝ) (f : Z3 → ℂ) (x : X) : ℂ :=
  evalCGOSeries (fun n => (cgoSymbol τ n)⁻¹ * f n) x

/-- Остаток решает уравнение `(Δ + 2 ζ·∇) r = ∑ fₙ exp (I kₙ·x)`. -/
theorem cgoRemainder_laplace_add_grad (τ : ℝ) (hτ : 1 ≤ τ) {f : Z3 → ℂ}
    (hf : WeightedSummable f) (x : X) :
    laplaceC (cgoRemainder τ f) x
        + 2 * (∑ i : Fin 3, zetaCGO τ i * partialC i (cgoRemainder τ f) x)
      = evalCGOSeries f x :=
  laplaceC_evalCGOSeries_add_grad τ hτ hf x

/-- `L²`-оценка остатка на ограниченной области: его `eLpNorm` не превосходит
`(объём Ω)^{1/2} · τ⁻¹ · ∑ ‖fₙ‖`. Множитель `τ⁻¹` даёт та же оценка обратного
символа `‖pₙ⁻¹‖ ≤ τ⁻¹`, что и в `cgoInverseOp_norm_le`. -/
theorem cgoRemainder_eLpNorm_le (τ : ℝ) (hτ : 1 ≤ τ) {f : Z3 → ℂ}
    (hf : WeightedSummable f) (Ω : Set X) :
    eLpNorm (cgoRemainder τ f) 2 (volume.restrict Ω) ≤
      (volume.restrict Ω) Set.univ ^ (1 / 2 : ℝ) *
        ENNReal.ofReal (τ⁻¹ * ∑' n, ‖f n‖) := by
  have hu : WeightedSummable (fun n => (cgoSymbol τ n)⁻¹ * f n) :=
    weightedSummable_cgoInverse τ hτ hf
  have hS : Summable fun n => ‖f n‖ := weightedSummable_norm hf
  have hSτ : Summable fun n => ‖(cgoSymbol τ n)⁻¹ * f n‖ := weightedSummable_norm hu
  have hM : (∑' n, ‖(cgoSymbol τ n)⁻¹ * f n‖) ≤ τ⁻¹ * (∑' n, ‖f n‖) := by
    rw [← tsum_mul_left]
    exact Summable.tsum_le_tsum
      (fun n => by
        rw [norm_mul]
        exact mul_le_mul_of_nonneg_right (norm_inv_cgoSymbol_le τ hτ n) (norm_nonneg _))
      hSτ (hS.mul_left τ⁻¹)
  have hpoint : ∀ x, ‖cgoRemainder τ f x‖ ≤ τ⁻¹ * (∑' n, ‖f n‖) := by
    intro x
    exact (norm_evalCGOSeries_le hSτ x).trans hM
  have hmeas : AEStronglyMeasurable (cgoRemainder τ f) (volume.restrict Ω) :=
    (differentiable_evalCGOSeries hu).continuous.aestronglyMeasurable
  have hbound := eLpNorm_le_of_ae_bound (μ := volume.restrict Ω) (p := 2) hmeas
    (Eventually.of_forall hpoint)
  simpa [one_div] using hbound

end

end Tev.L01.Continuum.Calderon
