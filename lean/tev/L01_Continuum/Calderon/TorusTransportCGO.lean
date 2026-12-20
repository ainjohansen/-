import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.CGO_Estimates
import tev.L01_Continuum.Calderon.TorusCGOInvertibility
import tev.L01_Continuum.Calderon.TorusCGOSolver
import tev.L01_Continuum.Calderon.TorusFourierBridge
import tev.L01_Continuum.Calderon.TorusDbarTransport

/-!
# Фаза C.4f: транспортное сопряжение CGO-оператора с дрейфом

Здесь соединены обращение `∂̄` из `TorusDbarTransport.lean` и CGO-анзац для
эллиптического оператора с дрейфом первого порядка
`L u = Δu + 2 b·∇u + q u` на торе.

Построены:

* `linPhase`, `expPhase` — линейная фаза `ζ(τ)·x` и экспоненциальный анзац
  `exp (ζ(τ)·x + ψ(x))`;
* `driftLaplacianC` — комплексный оператор с дрейфом `Δu + 2 b·∇u + q u`;
* правила произведения `partialC_mul`, `laplaceC_mul` для `partialC` и `laplaceC`;
* `partialC_expPhase`, `laplaceC_expPhase` — производные экспоненциального анзаца;
* `driftLaplacianC_expPhase_conjugation` — точное тождество сопряжения
  `exp (-ζ·x - ψ) L (exp (ζ·x + ψ) w) = Δw + 2 ζ·∇w + 2 (∇ψ + b)·∇w + q_eff w`
  (в коэффициент при `w` входит `∑ ζᵢ² = 0` для изотропного `ζ`);
* `cgo_transport_cancels_tau_drift` — сокращение `O(τ)`-члена при
  `ψ = ∂̄⁻¹ (-(b₀ + i b₁))` через `dbar_evalCGOSeries_eq`;
* `gradient_drift_reduces_to_shifted_laplacian` — сведение градиентного дрейфа
  `b = -∇φ` при `ψ = φ` к сдвинутому лапласиану `Δ + 2 ζ·∇ + q_eff`.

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
-- Линейная фаза и экспоненциальный анзац
-- ============================================================================

/-- Линейная CGO-фаза `ζ(τ)·x = ∑ ζᵢ xᵢ`. -/
def linPhase (τ : ℝ) (x : X) : ℂ := ∑ i : Fin 3, zetaCGO τ i * (x i : ℂ)

/-- Экспоненциальный CGO-анзац `exp (ζ(τ)·x + ψ(x))`. -/
def expPhase (τ : ℝ) (ψ : X → ℂ) (x : X) : ℂ :=
  Complex.exp (∑ i : Fin 3, zetaCGO τ i * (x i : ℂ) + ψ x)

/-- Комплексный оператор с дрейфом `L u = Δu + 2 b·∇u + q u`. -/
def driftLaplacianC (b : X → Fin 3 → ℂ) (q : X → ℂ) (u : X → ℂ) (x : X) : ℂ :=
  laplaceC u x + 2 * (∑ i : Fin 3, b x i * partialC i u x) + q x * u x

/-- `expPhase` как экспонента `linPhase + ψ`. -/
theorem expPhase_eq_exp (τ : ℝ) (ψ : X → ℂ) :
    expPhase τ ψ = fun x => Complex.exp (linPhase τ x + ψ x) := rfl

/-- Значение линейной фазы на координатном векторе: `ζ·eᵢ = ζᵢ`. -/
theorem linPhase_coordVector (τ : ℝ) (i : Fin 3) :
    linPhase τ (coordVector i) = zetaCGO τ i := by
  rw [linPhase, Finset.sum_eq_single i]
  · simp [coordVector]
  · intro j _ hji
    simp [coordVector, hji]
  · intro hi
    exact absurd (Finset.mem_univ i) hi

/-- Линейная фаза как непрерывное линейное отображение. -/
def linPhaseCLM (τ : ℝ) : X →L[ℝ] ℂ :=
  ∑ i : Fin 3, zetaCGO τ i • (Complex.ofRealCLM.comp (EuclideanSpace.proj i))

/-- `linPhaseCLM` совпадает с `linPhase` как функция. -/
theorem linPhaseCLM_apply (τ : ℝ) (x : X) : linPhaseCLM τ x = linPhase τ x := by
  simp [linPhaseCLM, linPhase, smul_eq_mul]

/-- Производная линейной фазы. -/
theorem hasFDerivAt_linPhase (τ : ℝ) (x : X) :
    HasFDerivAt (linPhase τ) (linPhaseCLM τ) x := by
  have h : HasFDerivAt (fun y => linPhaseCLM τ y) (linPhaseCLM τ) x :=
    (linPhaseCLM τ).hasFDerivAt
  rwa [show (fun y => linPhaseCLM τ y) = linPhase τ from funext (linPhaseCLM_apply τ)] at h

/-- Частная производная линейной фазы: `∂ᵢ (ζ·x) = ζᵢ`. -/
theorem partialC_linPhase (τ : ℝ) (i : Fin 3) (x : X) :
    partialC i (linPhase τ) x = zetaCGO τ i := by
  rw [partialC, (hasFDerivAt_linPhase τ x).fderiv, linPhaseCLM_apply, linPhase_coordVector]

/-- Линейная фаза гладкая. -/
theorem contDiff_linPhase (τ : ℝ) : ContDiff ℝ 2 (linPhase τ) := by
  rw [show linPhase τ = fun x => linPhaseCLM τ x from funext (linPhaseCLM_apply τ)]
  exact (linPhaseCLM τ).contDiff

/-- Экспоненциальный анзац гладок класса `C²`, если `ψ` гладкая. -/
theorem contDiff_expPhase (τ : ℝ) {ψ : X → ℂ} (hψ : ContDiff ℝ 2 ψ) :
    ContDiff ℝ 2 (expPhase τ ψ) := by
  rw [expPhase_eq_exp]
  exact ((contDiff_linPhase τ).add hψ).cexp

/-- Экспонента никогда не обращается в нуль. -/
theorem expPhase_ne_zero (τ : ℝ) (ψ : X → ℂ) (x : X) : expPhase τ ψ x ≠ 0 := by
  rw [expPhase]
  exact Complex.exp_ne_zero _

-- ============================================================================
-- Основные правила: частная производная экспоненциального анзаца
-- ============================================================================

/-- Частная производная экспоненциального анзаца:
`∂ᵢ exp (ζ·x + ψ) = exp (ζ·x + ψ) · (ζᵢ + ∂ᵢψ)`. -/
theorem partialC_expPhase (τ : ℝ) {ψ : X → ℂ} (hψ : ContDiff ℝ 2 ψ) (i : Fin 3) (x : X) :
    partialC i (expPhase τ ψ) x
      = expPhase τ ψ x * (zetaCGO τ i + partialC i ψ x) := by
  have hψd : DifferentiableAt ℝ ψ x := (hψ.differentiable (by norm_num)) x
  have hsum : HasFDerivAt (fun y => linPhase τ y + ψ y)
      (linPhaseCLM τ + fderiv ℝ ψ x) x :=
    (hasFDerivAt_linPhase τ x).add hψd.hasFDerivAt
  have hexp : HasFDerivAt (expPhase τ ψ)
      (expPhase τ ψ x • (linPhaseCLM τ + fderiv ℝ ψ x)) x := hsum.cexp
  rw [partialC, hexp.fderiv]
  simp only [smul_apply, add_apply, smul_eq_mul,
    linPhaseCLM_apply, linPhase_coordVector, partialC]

-- ============================================================================
-- Правила произведения для `partialC` и `laplaceC`
-- ============================================================================

/-- Частная производная произведения. -/
theorem partialC_mul {f g : X → ℂ} {x : X} (hf : DifferentiableAt ℝ f x)
    (hg : DifferentiableAt ℝ g x) (i : Fin 3) :
    partialC i (fun y => f y * g y) x = partialC i f x * g x + f x * partialC i g x := by
  rw [partialC, fderiv_fun_mul hf hg]
  simp only [add_apply, smul_apply, smul_eq_mul, partialC]
  ring

/-- Частная производная от `y ↦ a + g y`. -/
theorem partialC_const_add (a : ℂ) {g : X → ℂ} {x : X} (hg : DifferentiableAt ℝ g x)
    (i : Fin 3) : partialC i (fun y => a + g y) x = partialC i g x := by
  rw [partialC, (hg.hasFDerivAt.const_add a).fderiv]
  simp [partialC]

/-- Частная производная от `y ↦ a * g y`. -/
theorem partialC_const_mul (a : ℂ) {g : X → ℂ} {x : X} (hg : DifferentiableAt ℝ g x)
    (i : Fin 3) : partialC i (fun y => a * g y) x = a * partialC i g x := by
  rw [partialC, (hg.hasFDerivAt.const_mul a).fderiv]
  simp [partialC]

/-- Для `C²`-функции `u` функция `y ↦ ∂ᵢu(y)` дифференцируема. -/
theorem differentiable_partialC {u : X → ℂ} (hu : ContDiff ℝ 2 u) (i : Fin 3) :
    Differentiable ℝ fun y => partialC i u y := by
  have h1 : ContDiff ℝ 1 (fderiv ℝ u) := hu.fderiv_right (m := 1) (by norm_num)
  exact (h1.differentiable (by norm_num)).clm_apply (differentiable_const _)

/-- Лапласиан произведения: `Δ (f g) = (Δf) g + 2 ∑ ∂ᵢf ∂ᵢg + f (Δg)`. -/
theorem laplaceC_mul {f g : X → ℂ} (hf : ContDiff ℝ 2 f) (hg : ContDiff ℝ 2 g) (x : X) :
    laplaceC (fun y => f y * g y) x
      = laplaceC f x * g x + 2 * (∑ i : Fin 3, partialC i f x * partialC i g x)
        + f x * laplaceC g x := by
  have hdf : Differentiable ℝ f := hf.differentiable (by norm_num)
  have hdg : Differentiable ℝ g := hg.differentiable (by norm_num)
  have hd2f : ∀ i : Fin 3, Differentiable ℝ fun y => partialC i f y :=
    fun i => differentiable_partialC hf i
  have hd2g : ∀ i : Fin 3, Differentiable ℝ fun y => partialC i g y :=
    fun i => differentiable_partialC hg i
  have hA : ∑ i : Fin 3, fderiv ℝ (fun y => partialC i f y * g y) x (coordVector i)
      = laplaceC f x * g x + ∑ i : Fin 3, partialC i f x * partialC i g x := by
    rw [laplaceC, Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [fderiv_fun_mul (hd2f i x) (hdg x)]
    simp only [add_apply, smul_apply, smul_eq_mul, partialC]
    ring
  have hB : ∑ i : Fin 3, fderiv ℝ (fun y => f y * partialC i g y) x (coordVector i)
      = f x * laplaceC g x + ∑ i : Fin 3, partialC i f x * partialC i g x := by
    rw [laplaceC, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [fderiv_fun_mul (hdf x) (hd2g i x)]
    simp only [add_apply, smul_apply, smul_eq_mul, partialC]
    ring
  rw [laplaceC]
  calc ∑ i : Fin 3, fderiv ℝ (fun y => partialC i (fun z => f z * g z) y) x (coordVector i)
      = ∑ i : Fin 3, (fderiv ℝ (fun y => partialC i f y * g y) x (coordVector i)
          + fderiv ℝ (fun y => f y * partialC i g y) x (coordVector i)) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        have hfun : (fun y => partialC i (fun z => f z * g z) y)
            = fun y => partialC i f y * g y + f y * partialC i g y := by
          funext y
          exact partialC_mul (hdf y) (hdg y) i
        rw [hfun,
          show fderiv ℝ (fun y => partialC i f y * g y + f y * partialC i g y) x
              = fderiv ℝ (fun y => partialC i f y * g y) x
                + fderiv ℝ (fun y => f y * partialC i g y) x
            from fderiv_fun_add ((hd2f i x).mul (hdg x)) ((hdf x).mul (hd2g i x))]
        simp only [add_apply]
    _ = ∑ i : Fin 3, fderiv ℝ (fun y => partialC i f y * g y) x (coordVector i)
          + ∑ i : Fin 3, fderiv ℝ (fun y => f y * partialC i g y) x (coordVector i) :=
        Finset.sum_add_distrib
    _ = (laplaceC f x * g x + ∑ i : Fin 3, partialC i f x * partialC i g x)
          + (f x * laplaceC g x + ∑ i : Fin 3, partialC i f x * partialC i g x) := by
        rw [hA, hB]
    _ = laplaceC f x * g x + 2 * (∑ i : Fin 3, partialC i f x * partialC i g x)
          + f x * laplaceC g x := by
        ring

-- ============================================================================
-- Вторая производная экспоненциального анзаца и его лапласиан
-- ============================================================================

/-- Вторая частная производная экспоненциального анзаца вдоль `eᵢ`. -/
theorem partialC2_expPhase (τ : ℝ) {ψ : X → ℂ} (hψ : ContDiff ℝ 2 ψ) (i : Fin 3) (x : X) :
    fderiv ℝ (fun y => partialC i (expPhase τ ψ) y) x (coordVector i)
      = expPhase τ ψ x *
          ((zetaCGO τ i + partialC i ψ x) ^ 2
            + fderiv ℝ (fun y => partialC i ψ y) x (coordVector i)) := by
  have hE : DifferentiableAt ℝ (expPhase τ ψ) x :=
    ((contDiff_expPhase τ hψ).differentiable (by norm_num)) x
  have hg : DifferentiableAt ℝ (fun y => zetaCGO τ i + partialC i ψ y) x :=
    (differentiable_partialC hψ i x).const_add _
  have hfun : (fun y => partialC i (expPhase τ ψ) y)
      = fun y => expPhase τ ψ y * (zetaCGO τ i + partialC i ψ y) := by
    funext y
    exact partialC_expPhase τ hψ i y
  rw [hfun, fderiv_fun_mul hE hg]
  simp only [add_apply, smul_apply, smul_eq_mul]
  rw [fderiv_const_add]
  have hE' : fderiv ℝ (expPhase τ ψ) x (coordVector i)
      = expPhase τ ψ x * (zetaCGO τ i + partialC i ψ x) := partialC_expPhase τ hψ i x
  rw [hE']
  ring

/-- Лапласиан экспоненциального анзаца:
`Δ exp (ζ·x + ψ) = exp (ζ·x + ψ) · (Δψ + ∑ (ζᵢ + ∂ᵢψ)²)`. -/
theorem laplaceC_expPhase (τ : ℝ) {ψ : X → ℂ} (hψ : ContDiff ℝ 2 ψ) (x : X) :
    laplaceC (expPhase τ ψ) x
      = expPhase τ ψ x *
          (laplaceC ψ x + ∑ i : Fin 3, (zetaCGO τ i + partialC i ψ x) ^ 2) := by
  have hterm : ∀ i : Fin 3,
      fderiv ℝ (fun y => partialC i (expPhase τ ψ) y) x (coordVector i)
        = expPhase τ ψ x * ((zetaCGO τ i + partialC i ψ x) ^ 2
            + fderiv ℝ (fun y => partialC i ψ y) x (coordVector i)) :=
    fun i => partialC2_expPhase τ hψ i x
  rw [laplaceC]
  simp only [hterm]
  rw [← Finset.mul_sum]
  congr 1
  rw [Finset.sum_add_distrib]
  exact add_comm _ _

-- ============================================================================
-- Тождество сопряжения экспоненциальным анзацем
-- ============================================================================

/-- При изотропном `ζ` (`∑ ζᵢ² = 0`): `∑ (ζᵢ + pᵢ)² = ∑ pᵢ² + 2 ∑ ζᵢ pᵢ`. -/
theorem sum_sq_zeta_add (τ : ℝ) (hζ : IsotropicCGO (zetaCGO τ)) (p : Fin 3 → ℂ) :
    ∑ i : Fin 3, (zetaCGO τ i + p i) ^ 2
      = ∑ i : Fin 3, p i ^ 2 + 2 * ∑ i : Fin 3, zetaCGO τ i * p i := by
  have hz : ∑ i : Fin 3, zetaCGO τ i ^ 2 = 0 := hζ.1
  calc ∑ i : Fin 3, (zetaCGO τ i + p i) ^ 2
      = ∑ i : Fin 3, (p i ^ 2 + 2 * (zetaCGO τ i * p i) + zetaCGO τ i ^ 2) := by
        exact Finset.sum_congr rfl fun i _ => by ring
    _ = ∑ i : Fin 3, p i ^ 2 + 2 * ∑ i : Fin 3, zetaCGO τ i * p i
          + ∑ i : Fin 3, zetaCGO τ i ^ 2 := by
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    _ = ∑ i : Fin 3, p i ^ 2 + 2 * ∑ i : Fin 3, zetaCGO τ i * p i := by
        rw [hz]
        ring

/-- Тождество сопряжения экспоненциальным анзацем:
`e^{-ζ·x-ψ} L_{b,q} (e^{ζ·x+ψ} w) = Δw + 2ζ·∇w + 2(∇ψ+b)·∇w + q_eff w`,
где в коэффициент при `w` входит `∑ ζᵢ² = 0` (изотропность `ζ`). -/
theorem driftLaplacianC_expPhase_conjugation
    (τ : ℝ) (hζ : IsotropicCGO (zetaCGO τ))
    {ψ w : X → ℂ} (hψ : ContDiff ℝ 2 ψ) (hw : ContDiff ℝ 2 w)
    (b : X → Fin 3 → ℂ) (q : X → ℂ) (x : X) :
    driftLaplacianC b q (fun y => expPhase τ ψ y * w y) x
      = expPhase τ ψ x *
          (laplaceC w x
            + 2 * (∑ i : Fin 3, zetaCGO τ i * partialC i w x)
            + 2 * (∑ i : Fin 3, (partialC i ψ x + b x i) * partialC i w x)
            + (2 * (∑ i : Fin 3, zetaCGO τ i * (partialC i ψ x + b x i))
                + (laplaceC ψ x + ∑ i : Fin 3, (partialC i ψ x) ^ 2
                  + 2 * (∑ i : Fin 3, b x i * partialC i ψ x) + q x)) * w x) := by
  have hE2 : ContDiff ℝ 2 (expPhase τ ψ) := contDiff_expPhase τ hψ
  have hEd : Differentiable ℝ (expPhase τ ψ) := hE2.differentiable (by norm_num)
  have hwd : Differentiable ℝ w := hw.differentiable (by norm_num)
  -- лапласиан произведения
  have hlap : laplaceC (fun y => expPhase τ ψ y * w y) x
      = expPhase τ ψ x * (laplaceC w x
          + 2 * (∑ i : Fin 3, (zetaCGO τ i + partialC i ψ x) * partialC i w x)
          + (laplaceC ψ x + ∑ i : Fin 3, (zetaCGO τ i + partialC i ψ x) ^ 2) * w x) := by
    rw [laplaceC_mul hE2 hw x, laplaceC_expPhase τ hψ x]
    have hsum : ∑ i : Fin 3, partialC i (expPhase τ ψ) x * partialC i w x
        = expPhase τ ψ x *
            ∑ i : Fin 3, (zetaCGO τ i + partialC i ψ x) * partialC i w x := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by
        rw [partialC_expPhase τ hψ i x]
        ring
    rw [hsum]
    ring
  -- член с дрейфом
  have hterm : ∀ i : Fin 3,
      b x i * partialC i (fun y => expPhase τ ψ y * w y) x
        = expPhase τ ψ x * (b x i * ((zetaCGO τ i + partialC i ψ x) * w x)
            + b x i * partialC i w x) := by
    intro i
    rw [partialC_mul (hEd x) (hwd x), partialC_expPhase τ hψ i x]
    ring
  have hdrift : 2 * (∑ i : Fin 3, b x i * partialC i (fun y => expPhase τ ψ y * w y) x)
      = expPhase τ ψ x * (2 * ((∑ i : Fin 3, b x i * (zetaCGO τ i + partialC i ψ x)) * w x
          + ∑ i : Fin 3, b x i * partialC i w x)) := by
    have h1 : ∑ i : Fin 3, b x i * partialC i (fun y => expPhase τ ψ y * w y) x
        = expPhase τ ψ x * ((∑ i : Fin 3, b x i * (zetaCGO τ i + partialC i ψ x)) * w x
            + ∑ i : Fin 3, b x i * partialC i w x) := by
      calc ∑ i : Fin 3, b x i * partialC i (fun y => expPhase τ ψ y * w y) x
          = ∑ i : Fin 3, expPhase τ ψ x *
              (b x i * ((zetaCGO τ i + partialC i ψ x) * w x) + b x i * partialC i w x) :=
            Finset.sum_congr rfl fun i _ => hterm i
        _ = expPhase τ ψ x * ∑ i : Fin 3,
              (b x i * ((zetaCGO τ i + partialC i ψ x) * w x) + b x i * partialC i w x) := by
            rw [Finset.mul_sum]
        _ = expPhase τ ψ x * ((∑ i : Fin 3, b x i * (zetaCGO τ i + partialC i ψ x)) * w x
              + ∑ i : Fin 3, b x i * partialC i w x) := by
            congr 1
            rw [Finset.sum_add_distrib]
            congr 1
            · rw [show ∑ i : Fin 3, b x i * ((zetaCGO τ i + partialC i ψ x) * w x)
                  = ∑ i : Fin 3, (b x i * (zetaCGO τ i + partialC i ψ x)) * w x
                  from Finset.sum_congr rfl fun i _ => by ring]
              rw [Finset.sum_mul]
    rw [h1]
    ring
  rw [driftLaplacianC, hlap, hdrift]
  have hfactor : expPhase τ ψ x * (laplaceC w x
        + 2 * (∑ i : Fin 3, (zetaCGO τ i + partialC i ψ x) * partialC i w x)
        + (laplaceC ψ x + ∑ i : Fin 3, (zetaCGO τ i + partialC i ψ x) ^ 2) * w x)
      + expPhase τ ψ x * (2 * ((∑ i : Fin 3, b x i * (zetaCGO τ i + partialC i ψ x)) * w x
          + ∑ i : Fin 3, b x i * partialC i w x))
      + q x * (expPhase τ ψ x * w x)
      = expPhase τ ψ x *
          (laplaceC w x
            + 2 * (∑ i : Fin 3, (zetaCGO τ i + partialC i ψ x) * partialC i w x)
            + (laplaceC ψ x + ∑ i : Fin 3, (zetaCGO τ i + partialC i ψ x) ^ 2) * w x
            + 2 * ((∑ i : Fin 3, b x i * (zetaCGO τ i + partialC i ψ x)) * w x
              + ∑ i : Fin 3, b x i * partialC i w x)
            + q x * w x) := by
    ring
  rw [hfactor]
  congr 1
  have hsq : ∑ i : Fin 3, (zetaCGO τ i + partialC i ψ x) ^ 2
      = ∑ i : Fin 3, (partialC i ψ x) ^ 2
        + 2 * ∑ i : Fin 3, zetaCGO τ i * partialC i ψ x :=
    sum_sq_zeta_add τ hζ fun i => partialC i ψ x
  have hzp : ∑ i : Fin 3, (zetaCGO τ i + partialC i ψ x) * partialC i w x
      = (∑ i : Fin 3, zetaCGO τ i * partialC i w x)
        + ∑ i : Fin 3, partialC i ψ x * partialC i w x := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hpb : ∑ i : Fin 3, (partialC i ψ x + b x i) * partialC i w x
      = (∑ i : Fin 3, partialC i ψ x * partialC i w x)
        + ∑ i : Fin 3, b x i * partialC i w x := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hzb : ∑ i : Fin 3, zetaCGO τ i * (partialC i ψ x + b x i)
      = (∑ i : Fin 3, zetaCGO τ i * partialC i ψ x)
        + ∑ i : Fin 3, zetaCGO τ i * b x i := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hbz : ∑ i : Fin 3, b x i * (zetaCGO τ i + partialC i ψ x)
      = (∑ i : Fin 3, zetaCGO τ i * b x i)
        + ∑ i : Fin 3, b x i * partialC i ψ x := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hsq, hzp, hpb, hzb, hbz]
  ring

-- ============================================================================
-- Сокращение `O(τ)`-члена переноса через `∂̄⁻¹`
-- ============================================================================

/-- Весовое пространство замкнуто относительно `c ↦ -(b₀ + i b₁)`. -/
theorem weightedSummable_neg_add {b₀ b₁ : Z3 → ℂ} (hb0 : WeightedSummable b₀)
    (hb1 : WeightedSummable b₁) :
    WeightedSummable fun n => - (b₀ n + Complex.I * b₁ n) := by
  unfold WeightedSummable at hb0 hb1 ⊢
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) (hb0.add hb1)
  calc (1 + kSq n) ^ 2 * ‖- (b₀ n + Complex.I * b₁ n)‖
      = (1 + kSq n) ^ 2 * ‖b₀ n + Complex.I * b₁ n‖ := by rw [norm_neg]
    _ ≤ (1 + kSq n) ^ 2 * (‖b₀ n‖ + ‖b₁ n‖) := by
        gcongr
        calc ‖b₀ n + Complex.I * b₁ n‖ ≤ ‖b₀ n‖ + ‖Complex.I * b₁ n‖ := norm_add_le _ _
          _ = ‖b₀ n‖ + ‖b₁ n‖ := by rw [norm_mul, Complex.norm_I, one_mul]
    _ = (1 + kSq n) ^ 2 * ‖b₀ n‖ + (1 + kSq n) ^ 2 * ‖b₁ n‖ := by ring

/-- Линейность ряда по коэффициентам: `∑ (-(b₀ + i b₁))ₙ eₙ = -(∑ b₀ₙ eₙ + i ∑ b₁ₙ eₙ)`. -/
theorem evalCGOSeries_neg_add {b₀ b₁ : Z3 → ℂ} (hb0 : WeightedSummable b₀)
    (hb1 : WeightedSummable b₁) (x : X) :
    evalCGOSeries (fun n => - (b₀ n + Complex.I * b₁ n)) x
      = - (evalCGOSeries b₀ x + Complex.I * evalCGOSeries b₁ x) := by
  have h0 : Summable fun n => b₀ n * cgoWave n x := summable_term (weightedSummable_norm hb0) x
  have h1 : Summable fun n => b₁ n * cgoWave n x := summable_term (weightedSummable_norm hb1) x
  calc evalCGOSeries (fun n => - (b₀ n + Complex.I * b₁ n)) x
      = ∑' n, (-(b₀ n * cgoWave n x) + -(Complex.I * (b₁ n * cgoWave n x))) := by
        rw [evalCGOSeries]
        exact tsum_congr fun n => by ring
    _ = (∑' n, -(b₀ n * cgoWave n x)) + ∑' n, -(Complex.I * (b₁ n * cgoWave n x)) :=
        h0.neg.tsum_add ((h1.mul_left Complex.I).neg)
    _ = - (evalCGOSeries b₀ x + Complex.I * evalCGOSeries b₁ x) := by
        rw [tsum_neg, tsum_neg, tsum_mul_left]
        unfold evalCGOSeries
        ring

/-- Сокращение `O(τ)`-члена: для `ψ = ∂̄⁻¹ (-(b₀ + i b₁))` и дрейфа
`b = (b₀, b₁, ·)` сумма `∑ ζᵢ (∂ᵢψ + bᵢ)` тождественно равна нулю. -/
theorem cgo_transport_cancels_tau_drift (τ : ℝ)
    {b₀ b₁ : Z3 → ℂ} (hb0 : WeightedSummable b₀) (hb1 : WeightedSummable b₁)
    (b : X → Fin 3 → ℂ) (hb0' : ∀ x, b x 0 = evalCGOSeries b₀ x)
    (hb1' : ∀ x, b x 1 = evalCGOSeries b₁ x) (x : X) :
    ∑ i : Fin 3, zetaCGO τ i *
        (partialC i (evalCGOSeries (dbarInverseCoeff (fun n => - (b₀ n + Complex.I * b₁ n)))) x
          + b x i) = 0 := by
  have hc : WeightedSummable fun n => - (b₀ n + Complex.I * b₁ n) :=
    weightedSummable_neg_add hb0 hb1
  have hψ := zeta_grad_evalCGOSeries_eq hc τ x
  have hlin := evalCGOSeries_neg_add hb0 hb1 x
  have hsplit : ∑ i : Fin 3, zetaCGO τ i *
        (partialC i (evalCGOSeries (dbarInverseCoeff (fun n => - (b₀ n + Complex.I * b₁ n)))) x
          + b x i)
      = (∑ i : Fin 3, zetaCGO τ i *
          partialC i (evalCGOSeries (dbarInverseCoeff (fun n => - (b₀ n + Complex.I * b₁ n)))) x)
        + ∑ i : Fin 3, zetaCGO τ i * b x i := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hb : ∑ i : Fin 3, zetaCGO τ i * b x i
      = (τ : ℂ) * b x 0 + Complex.I * (τ : ℂ) * b x 1 := by
    rw [Fin.sum_univ_three]
    simp only [zetaCGO_zero, zetaCGO_one, zetaCGO_two, zero_mul, add_zero]
  rw [hsplit, hψ, hb, hb0' x, hb1' x, hlin]
  ring

-- ============================================================================
-- Градиентный дрейф: сведение к сдвинутому лапласиану
-- ============================================================================

/-- Градиентный дрейф `b = -∇φ` при интегрирующем множителе `ψ = φ` убирает все
члены первого порядка по `∇w`: остаётся `Δw + 2 ζ·∇w + q_eff w`, где
`q_eff = q + Δφ - ∑ (∂ᵢφ)²`.

Замечание: в черновике задания `q_eff` был записан со знаком минус перед
`laplaceC φ`; общее тождество сопряжения даёт плюс, поскольку коэффициент при `w`
равен `Δφ + |∇Φ|² + 2 b·∇Φ + q` с `∇Φ = ζ + ∇φ` и `b = -∇φ`. -/
theorem gradient_drift_reduces_to_shifted_laplacian
    (τ : ℝ) (hζ : IsotropicCGO (zetaCGO τ)) {φ w : X → ℂ}
    (hφ : ContDiff ℝ 2 φ) (hw : ContDiff ℝ 2 w) (q : X → ℂ) (x : X) :
    driftLaplacianC (fun y i => - partialC i φ y) q (fun y => expPhase τ φ y * w y) x
      = expPhase τ φ x *
          (laplaceC w x + 2 * (∑ i : Fin 3, zetaCGO τ i * partialC i w x)
            + (q x + laplaceC φ x - ∑ i : Fin 3, (partialC i φ x) ^ 2) * w x) := by
  rw [driftLaplacianC_expPhase_conjugation τ hζ hφ hw (fun y i => - partialC i φ y) q x]
  have hmid : ∑ i : Fin 3,
      (partialC i φ x + (fun y i => - partialC i φ y) x i) * partialC i w x = 0 := by
    simp
  have hzeta : ∑ i : Fin 3,
      zetaCGO τ i * (partialC i φ x + (fun y i => - partialC i φ y) x i) = 0 := by
    simp
  have hneg : ∑ i : Fin 3, (fun y i => - partialC i φ y) x i * partialC i φ x
      = - ∑ i : Fin 3, (partialC i φ x) ^ 2 := by
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun i _ => by simp; ring
  rw [hmid, hzeta, hneg]
  ring

end

end Tev.L01.Continuum.Calderon
