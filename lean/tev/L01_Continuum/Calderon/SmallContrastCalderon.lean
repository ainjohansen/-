import Mathlib
import tev.L01_Continuum.Calderon.ComplexAlessandrini
import tev.L01_Continuum.Calderon.LamePotentialSystem
import tev.L01_Continuum.Calderon.LamePotentialMatrixForm
import tev.L01_Continuum.Calderon.LinearizedCalderonCGO
import tev.L01_Continuum.Calderon.TorusTransportCGO
import tev.L01_Continuum.Calderon.GlobalDbarTransport

/-!
# Фаза C.4k: единственность Кальдерона при малом контрасте

Здесь собираются три части плана `O4 / O2` для малого контраста:

1. **CGO-решения для каждого модуля**: если пара `(v, φ)` решает потенциальную
   систему `PotentialSystemPhi = 0`, `PotentialSystemV = 0` из
   `LamePotentialSystem.lean`, то `U = ⟨μ^{-1/2} v + ∇φ⟩` является комплексным
   слабым решением `WeakSolutionC Ω K G U`
   (`weakSolutionC_of_potential_system`).
2. **Подстановка в тождество Алессандрини**: разность комплексных энергий двух
   модулей равна интегралу от `complexAlessandriniIntegrand`
   (`defect_eq_energy_diff`), и если операторы `DN` совпадают, то
   интеграл-дефект обращается в нуль (`defect_eq_zero_of_dn_eq`) --- готовый мост
   `ComplexAlessandrini.complex_alessandrini_zero_of_dn_eq`.
3. **Поляризация и восстановление**: обнуление дефекта для всех пар слабых
   решений даёт `horth` линеаризованной формы
   (`linearizedAlessandrini_eq_zero_of_defect_zero`), после чего
   `linearized_calderon_cgo_uniqueness` даёт `K₁ = K₂` и `G₁ = G₂` на `Ω`
   (`small_contrast_calderon_uniqueness`).

Дополнительно (шаги 5--6): `wAntiS 3`-интерфейс `C³`-машинерии и мост
«быстро убывающие коэффициенты → `H¹_ℂ` → `WeakSolutionC`»:
`WAAll` (веса всех порядков) даёт `C^∞`-гладкость CGO-ряда
(`contDiff_top_of_WAAll`), конечный вес `s` --- только `C^s` (`contDiff_of_WA`),
а `weakSolutionC_of_WA4All_divStress_zero` замыкает мост при `divStress = 0`.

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
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators ENNReal Topology

-- ============================================================================
-- Шаг 0: CGO-сопряжение 4×4-матричной системы Ламэ (L2.1)
-- ============================================================================

/-- Лапласиан CGO-экспоненты: `Δ exp(ζ·x) = (∑ ζᵢ²) exp(ζ·x)`. -/
theorem laplaceC_expCGO (ζ : C3) (x : X) :
    laplaceC (expCGO ζ) x = (∑ i : Fin 3, ζ i ^ 2) * expCGO ζ x := by
  rw [laplaceC]
  have hterm : ∀ i : Fin 3,
      fderiv ℝ (fun y => partialC i (expCGO ζ) y) x (coordVector i)
        = expCGO ζ x * ζ i ^ 2 := by
    intro i
    have hfun : (fun y => partialC i (expCGO ζ) y) = fun y => expCGO ζ y * ζ i := by
      funext y
      rw [partialC, fderiv_expCGO_coord]
    rw [hfun]
    rw [show (fun y => expCGO ζ y * ζ i) = fun y => ζ i * expCGO ζ y from by
      funext y; ring]
    rw [fderiv_const_mul ((hasFDerivAt_expCGO ζ x).differentiableAt)]
    simp only [smul_apply, smul_eq_mul, fderiv_expCGO_coord]
    ring
  rw [Finset.sum_congr rfl (fun i _ => hterm i), ← Finset.mul_sum, mul_comm]

/-- Частная производная произведения CGO-экспоненты на амплитуду. -/
theorem partialC_expCGO_mul (ζ : C3) {w : X → ℂ} {x : X}
    (hw : DifferentiableAt ℝ w x) (i : Fin 3) :
    partialC i (fun y => expCGO ζ y * w y) x
      = expCGO ζ x * (ζ i * w x + partialC i w x) := by
  rw [partialC_mul ((hasFDerivAt_expCGO ζ x).differentiableAt) hw i,
    partialC, fderiv_expCGO_coord]
  ring

/-- Лапласиан произведения CGO-экспоненты на амплитуду. -/
theorem laplaceC_expCGO_mul (ζ : C3) {w : X → ℂ} (hw : ContDiff ℝ 2 w) (x : X) :
    laplaceC (fun y => expCGO ζ y * w y) x
      = expCGO ζ x * (laplaceC w x
          + 2 * (∑ i : Fin 3, ζ i * partialC i w x)
          + (∑ i : Fin 3, ζ i ^ 2) * w x) := by
  rw [laplaceC_mul ((contDiff_expCGO ζ).of_le (by norm_num)) hw x, laplaceC_expCGO]
  have hsum : ∑ i : Fin 3, partialC i (expCGO ζ) x * partialC i w x
      = expCGO ζ x * ∑ i : Fin 3, ζ i * partialC i w x := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by
      rw [partialC, fderiv_expCGO_coord]; ring
  rw [hsum]
  ring

/-- Перестановка сумм для `A₁·ζ`: `∑ⱼ (∑ᵢ Aᵢⱼ ζᵢ) wⱼ = ∑ᵢ ∑ⱼ Aᵢⱼ ζᵢ wⱼ`. -/
theorem sum_A_zeta_swap (A : Fin 3 → Fin 4 → ℂ) (w : Fin 4 → ℂ) :
    ∑ j : Fin 4, (∑ i : Fin 3, A i j) * w j = ∑ i : Fin 3, ∑ j : Fin 4, A i j * w j := by
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]

/-- **L2.1: сопряжение CGO-экспонентой.**

Подстановка `W y = exp(ζ·y) • w y` переводит 4×4-матричное уравнение Ламэ
`ΔW_k + ∑ᵢ∑ⱼ A₁(i,k,j) ∂ᵢWⱼ + ∑ⱼ M₀(k,j) Wⱼ = 0` в уравнение на амплитуду
`(Δ + 2ζ·∇ + A₁·∇ + (A₁·ζ + M₀)) w = 0` для изотропного `ζ` (`∑ ζᵢ² = 0`). -/
theorem lame_matrix4_exp_conjugation
    (lam mu : X → ℝ) (ζ : C3) (hζ : IsotropicCGO ζ)
    (w : X → Fin 4 → ℂ) (hw : ∀ j, ContDiff ℝ 2 (fun y => w y j)) (x : X) (k : Fin 4) :
    laplaceC (fun y => expCGO ζ y * w y k) x
      + ∑ i : Fin 3, ∑ j : Fin 4,
          (lameA1 lam mu i k j x : ℂ) * partialC i (fun y => expCGO ζ y * w y j) x
      + ∑ j : Fin 4, (lameM0 lam mu k j x : ℂ) * (expCGO ζ x * w x j)
    = expCGO ζ x *
      (laplaceC (fun y => w y k) x
        + 2 * (∑ i : Fin 3, ζ i * partialC i (fun y => w y k) x)
        + ∑ i : Fin 3, ∑ j : Fin 4,
            (lameA1 lam mu i k j x : ℂ) * partialC i (fun y => w y j) x
        + ∑ j : Fin 4,
            (∑ i : Fin 3, (lameA1 lam mu i k j x : ℂ) * ζ i
              + (lameM0 lam mu k j x : ℂ)) * w x j) := by
  have hwj : ∀ j, DifferentiableAt ℝ (fun y => w y j) x :=
    fun j => ((hw j).differentiable (by norm_num)).differentiableAt
  have hlap := laplaceC_expCGO_mul ζ (hw k) x
  have hA : ∑ i : Fin 3, ∑ j : Fin 4,
        (lameA1 lam mu i k j x : ℂ) * partialC i (fun y => expCGO ζ y * w y j) x
      = expCGO ζ x *
          ((∑ i : Fin 3, ∑ j : Fin 4, (lameA1 lam mu i k j x : ℂ) * ζ i * w x j)
            + ∑ i : Fin 3, ∑ j : Fin 4,
                (lameA1 lam mu i k j x : ℂ) * partialC i (fun y => w y j) x) := by
    have hstep : ∀ i : Fin 3, ∑ j : Fin 4,
          (lameA1 lam mu i k j x : ℂ) * partialC i (fun y => expCGO ζ y * w y j) x
        = expCGO ζ x * ((∑ j : Fin 4, (lameA1 lam mu i k j x : ℂ) * ζ i * w x j)
            + ∑ j : Fin 4, (lameA1 lam mu i k j x : ℂ) * partialC i (fun y => w y j) x) := by
      intro i
      have hterm : ∀ j : Fin 4,
          (lameA1 lam mu i k j x : ℂ) * partialC i (fun y => expCGO ζ y * w y j) x
            = expCGO ζ x * ((lameA1 lam mu i k j x : ℂ)
                * (ζ i * w x j + partialC i (fun y => w y j) x)) := by
        intro j
        rw [partialC_expCGO_mul ζ (hwj j) i]
        ring
      simp_rw [hterm]
      rw [← Finset.mul_sum]
      congr 1
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    simp_rw [hstep]
    rw [← Finset.mul_sum, Finset.sum_add_distrib]
  have hM : ∑ j : Fin 4, (lameM0 lam mu k j x : ℂ) * (expCGO ζ x * w x j)
      = expCGO ζ x * ∑ j : Fin 4, (lameM0 lam mu k j x : ℂ) * w x j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hswap : ∑ j : Fin 4,
        (∑ i : Fin 3, (lameA1 lam mu i k j x : ℂ) * ζ i
          + (lameM0 lam mu k j x : ℂ)) * w x j
      = (∑ i : Fin 3, ∑ j : Fin 4, (lameA1 lam mu i k j x : ℂ) * ζ i * w x j)
        + ∑ j : Fin 4, (lameM0 lam mu k j x : ℂ) * w x j := by
    have hsplit : ∀ j : Fin 4,
        (∑ i : Fin 3, (lameA1 lam mu i k j x : ℂ) * ζ i
          + (lameM0 lam mu k j x : ℂ)) * w x j
        = ((∑ i : Fin 3, (lameA1 lam mu i k j x : ℂ) * ζ i) * w x j)
          + (lameM0 lam mu k j x : ℂ) * w x j := by
      intro j; ring
    simp_rw [hsplit]
    rw [Finset.sum_add_distrib, sum_A_zeta_swap]
  rw [hlap, hA, hM, hswap, hζ.1]
  ring

/-- **L2.1 (форма уравнения).** При изотропном `ζ` обнуление сопряжённой
4×4-системы эквивалентно обнулению амплитудного уравнения
`(Δ + 2ζ·∇ + A₁·∇ + (A₁·ζ + M₀)) w = 0`. -/
theorem lame_matrix4_exp_conjugation_eq_zero
    (lam mu : X → ℝ) (ζ : C3) (hζ : IsotropicCGO ζ)
    (w : X → Fin 4 → ℂ) (hw : ∀ j, ContDiff ℝ 2 (fun y => w y j)) (x : X) :
    (∀ k : Fin 4, laplaceC (fun y => expCGO ζ y * w y k) x
      + ∑ i : Fin 3, ∑ j : Fin 4,
          (lameA1 lam mu i k j x : ℂ) * partialC i (fun y => expCGO ζ y * w y j) x
      + ∑ j : Fin 4, (lameM0 lam mu k j x : ℂ) * (expCGO ζ x * w x j) = 0) ↔
    (∀ k : Fin 4, laplaceC (fun y => w y k) x
      + 2 * (∑ i : Fin 3, ζ i * partialC i (fun y => w y k) x)
      + ∑ i : Fin 3, ∑ j : Fin 4,
          (lameA1 lam mu i k j x : ℂ) * partialC i (fun y => w y j) x
      + ∑ j : Fin 4,
          (∑ i : Fin 3, (lameA1 lam mu i k j x : ℂ) * ζ i
            + (lameM0 lam mu k j x : ℂ)) * w x j = 0) := by
  have he : expCGO ζ x ≠ 0 := Complex.exp_ne_zero _
  constructor
  · intro h k
    have hk := lame_matrix4_exp_conjugation lam mu ζ hζ w hw x k
    rw [h k] at hk
    exact (mul_eq_zero.mp hk.symm).resolve_left he
  · intro h k
    have hk := lame_matrix4_exp_conjugation lam mu ζ hζ w hw x k
    rw [h k, mul_zero] at hk
    exact hk

-- ============================================================================
-- Шаг 0': аффинный рескейлинг ограниченной области внутрь шара (L2.3)
-- ============================================================================

/-- **Масштаб в шар.** Для ограниченной `Ω` существует гомотетия `x ↦ s • x`
(`s > 0`), сжимающая `Ω` в `Metric.ball 0 (π/2)`. -/
theorem domain_rescale_into_ball (Ω : Set X) (hΩ : Bornology.IsBounded Ω) :
    ∃ s : ℝ, 0 < s ∧ ∀ x ∈ Ω, s • x ∈ Metric.ball (0 : X) (Real.pi / 2) := by
  obtain ⟨R, hR⟩ := hΩ.subset_closedBall (0 : X)
  have hR0 : (0 : ℝ) ≤ max R 0 := le_max_right R 0
  have hden : (0 : ℝ) < max R 0 + 1 := by linarith
  refine ⟨Real.pi / (2 * (max R 0 + 1)),
    div_pos Real.pi_pos (by linarith), ?_⟩
  intro x hx
  have hs : 0 < Real.pi / (2 * (max R 0 + 1)) :=
    div_pos Real.pi_pos (by linarith)
  rw [Metric.mem_ball, dist_zero_right, norm_smul, Real.norm_eq_abs, abs_of_pos hs]
  have hx' := hR hx
  rw [Metric.mem_closedBall, dist_zero_right] at hx'
  have hxR : ‖x‖ ≤ max R 0 := hx'.trans (le_max_left R 0)
  have hsm : (Real.pi / (2 * (max R 0 + 1))) * (max R 0 + 1) = Real.pi / 2 := by
    field_simp
  have hlt : (Real.pi / (2 * (max R 0 + 1))) * max R 0 < Real.pi / 2 := by
    rw [← hsm]
    exact mul_lt_mul_of_pos_left (by linarith) hs
  exact lt_of_le_of_lt (mul_le_mul_of_nonneg_left hxR hs.le) hlt

/-- **Масштаб в куб `Q_pi`.** Для ограниченной `Ω` существует гомотетия `x ↦ s • x`
(`s > 0`), сжимающая `Ω` в `Q_pi = {x | ∀ i, |xᵢ| < π}`. -/
theorem domain_rescale_into_Q_pi (Ω : Set X) (hΩ : Bornology.IsBounded Ω) :
    ∃ s : ℝ, 0 < s ∧ ∀ x ∈ Ω, s • x ∈ Q_pi := by
  obtain ⟨s, hs, hsub⟩ := domain_rescale_into_ball Ω hΩ
  exact ⟨s, hs, fun x hx => ball_subset_Q_pi (hsub x hx)⟩

-- ============================================================================
-- Шаг 1: CGO-решения через потенциальную систему
-- ============================================================================

/-- **Комплексное CGO-решение из потенциальной системы.** Если две пары
`(v₁, φ₁)` и `(v₂, φ₂)` решают потенциальную систему для `(K₀, G₀)`, то
комплексное поле `U = ⟨μ^{-1/2} v₁ + ∇φ₁, μ^{-1/2} v₂ + ∇φ₂⟩` является
комплексным слабым решением `WeakSolutionC Ω K₀ G₀ U`. -/
theorem weakSolutionC_of_potential_system
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0)
    (hKtop : ContDiff ℝ (⊤ : ℕ∞) (lamFromBulk K0 G0))
    (hGtop : ContDiff ℝ (⊤ : ℕ∞) G0) (hGpos : ∀ y, 0 < G0 y)
    (v₁ : X → V) (φ₁ : X → ℝ) (v₂ : X → V) (φ₂ : X → ℝ)
    (hv₁ : ContDiff ℝ (⊤ : ℕ∞) v₁) (hφ₁ : ContDiff ℝ (⊤ : ℕ∞) φ₁)
    (hv₂ : ContDiff ℝ (⊤ : ℕ∞) v₂) (hφ₂ : ContDiff ℝ (⊤ : ℕ∞) φ₂)
    (hPhi₁ : ∀ y ∈ Ω, PotentialSystemPhi (lamFromBulk K0 G0) G0 v₁ φ₁ y = 0)
    (hV₁ : ∀ y ∈ Ω, PotentialSystemV (lamFromBulk K0 G0) G0 v₁ φ₁ y = 0)
    (hPhi₂ : ∀ y ∈ Ω, PotentialSystemPhi (lamFromBulk K0 G0) G0 v₂ φ₂ y = 0)
    (hV₂ : ∀ y ∈ Ω, PotentialSystemV (lamFromBulk K0 G0) G0 v₂ φ₂ y = 0)
    (hu₁ : MemLp (fun y => muInvSqrt G0 y • v₁ y + gradS φ₁ y) 2 (volume.restrict Ω))
    (hu₁d : ∀ i, MemLp (coordDeriv (fun y => muInvSqrt G0 y • v₁ y + gradS φ₁ y) i) 2
      (volume.restrict Ω))
    (hu₂ : MemLp (fun y => muInvSqrt G0 y • v₂ y + gradS φ₂ y) 2 (volume.restrict Ω))
    (hu₂d : ∀ i, MemLp (coordDeriv (fun y => muInvSqrt G0 y • v₂ y + gradS φ₂ y) i) 2
      (volume.restrict Ω)) :
    WeakSolutionC Ω K0 G0
      ⟨⟨⟨hu₁.toLp _, fun i => (hu₁d i).toLp _⟩,
          subset_closure ⟨_,
            hu₁, hu₁d,
            (((hGtop.rpow_const_of_ne (fun y => ne_of_gt (hGpos y)))).smul hv₁).add
              (contDiff_gradS_top φ₁ hφ₁),
            rfl, rfl⟩⟩,
        ⟨⟨hu₂.toLp _, fun i => (hu₂d i).toLp _⟩,
          subset_closure ⟨_,
            hu₂, hu₂d,
            (((hGtop.rpow_const_of_ne (fun y => ne_of_gt (hGpos y)))).smul hv₂).add
              (contDiff_gradS_top φ₂ hφ₂),
            rfl, rfl⟩⟩⟩ :=
  ⟨weakSolution_of_potential_system Ω hΩ K0 G0 hKG hKtop hGtop hGpos
      v₁ φ₁ hv₁ hφ₁ hPhi₁ hV₁ hu₁ hu₁d,
    weakSolution_of_potential_system Ω hΩ K0 G0 hKG hKtop hGtop hGpos
      v₂ φ₂ hv₂ hφ₂ hPhi₂ hV₂ hu₂ hu₂d⟩

-- ============================================================================
-- Шаг 2: тождество Алессандрини и обнуление дефекта при равенстве DN
-- ============================================================================

/-- **Дефект как разность энергий**: для двух модулей `(K₁,G₁)`, `(K₂,G₂)` и
`U₁ U₂ : H1C Ω` разность комплексных энергий равна интегралу от
`complexAlessandriniIntegrand`. -/
theorem defect_eq_energy_diff
    (Ω : Set X) (hΩ : Domain Ω)
    (K1 G1 K2 G2 : X → ℝ) (h1 : Admissible Ω K1 G1) (h2 : Admissible Ω K2 G2)
    (U1 U2 : H1C Ω) :
    complexEnergy Ω K1 G1 U1 U2 - complexEnergy Ω K2 G2 U1 U2 =
      ∫ x, complexAlessandriniIntegrand Ω K1 G1 K2 G2 U1 U2 x
        ∂(volume.restrict Ω) :=
  complex_alessandrini_identity Ω hΩ K1 G1 K2 G2 h1 h2 U1 U2

/-- Энергия симметрична по паре полей. -/
theorem energy_symm (Ω : Set X) (K G : X → ℝ) (u v : H1 Ω) :
    energy Ω K G u v = energy Ω K G v u := by
  simp only [energy]
  congr 1
  ext x
  have hs : ∑ i, ∑ j, strain Ω v x i j * strain Ω u x i j
      = ∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j :=
    Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => mul_comm _ _
  rw [hs]
  ring

/-- **Обнуление дефекта.** Если у двух модулей совпадают комплексные энергии на
паре полей, интеграл-дефект обращается в нуль. -/
theorem defect_eq_zero_of_energy_eq
    (Ω : Set X) (hΩ : Domain Ω)
    (K1 G1 K2 G2 : X → ℝ) (h1 : Admissible Ω K1 G1) (h2 : Admissible Ω K2 G2)
    (U1 U2 : H1C Ω)
    (hE : complexEnergy Ω K1 G1 U1 U2 = complexEnergy Ω K2 G2 U1 U2) :
    ∫ x, complexAlessandriniIntegrand Ω K1 G1 K2 G2 U1 U2 x
      ∂(volume.restrict Ω) = 0 := by
  rw [← defect_eq_energy_diff Ω hΩ K1 G1 K2 G2 h1 h2 U1 U2, hE, sub_self]

/-- **Обнуление дефекта при равенстве DN.** Если `U₁` и `U₂` --- комплексные
слабые решения для `(K₁,G₁)` и `(K₂,G₂)`, а комплексные `DN`-операторы совпадают,
то интеграл-дефект равен нулю (готовый мост
`ComplexAlessandrini.complex_alessandrini_zero_of_dn_eq`). -/
theorem defect_eq_zero_of_dn_eq
    (Ω : Set X) (hΩ : Domain Ω)
    (K1 G1 K2 G2 : X → ℝ) (h1 : Admissible Ω K1 G1) (h2 : Admissible Ω K2 G2)
    (hDN : DN Ω K1 G1 = DN Ω K2 G2)
    (U1 U2 : H1C Ω)
    (hU1 : WeakSolutionC Ω K1 G1 U1) (hU2 : WeakSolutionC Ω K2 G2 U2) :
    ∫ x, complexAlessandriniIntegrand Ω K1 G1 K2 G2 U1 U2 x
      ∂(volume.restrict Ω) = 0 :=
  complex_alessandrini_zero_of_dn_eq Ω hΩ K1 G1 K2 G2 h1 h2 hDN U1 U2 hU1 hU2

-- ============================================================================
-- Шаг 3: поляризация и восстановление коэффициентов
-- ============================================================================

/-- **От обнуления дефекта к `horth`.** Если интеграл-дефект обращается в нуль
для всех пар комплексных слабых решений двух модулей, то линеаризованная форма
Алессандрини с `δK = K₁ - K₂`, `δG = G₁ - G₂` обращается в нуль на всех парах
однородных CGO-решений. -/
theorem linearizedAlessandrini_eq_zero_of_defect_zero
    (Ω : Set X)
    (K1 G1 K2 G2 : X → ℝ)
    (hdefect : ∀ U1 U2 : H1C Ω, WeakSolutionC Ω K1 G1 U1 →
      WeakSolutionC Ω K2 G2 U2 →
      ∫ x, complexAlessandriniIntegrand Ω K1 G1 K2 G2 U1 U2 x
        ∂(volume.restrict Ω) = 0) :
    ∀ U1 U2 : H1C Ω, WeakSolutionC Ω K1 G1 U1 → WeakSolutionC Ω K2 G2 U2 →
      linearizedAlessandrini Ω (fun x => K1 x - K2 x) (fun x => G1 x - G2 x) U1 U2 = 0 := by
  intro U1 U2 hU1 hU2
  rw [linearizedAlessandrini_eq_complexAlessandrini_of_sub Ω K1 G1 K2 G2
    (fun x => K1 x - K2 x) (fun x => G1 x - G2 x) (fun _ => rfl) (fun _ => rfl) U1 U2]
  exact hdefect U1 U2 hU1 hU2

/-- **Единственность Кальдерона при малом контрасте.** Пусть `(K₁,G₁)` и
`(K₂,G₂)` — допустимые модули, разность `(δK, δG) = (K₁-K₂, G₁-G₂)` гладка,
финитна и сосредоточена в `Ω`, и линеаризованная форма Алессандрини обращается
в нуль на всех парах CGO-решений постоянного фона `(K₀, G₀)` (эта гипотеза —
результат поляризации CGO-решений двух модулей, см.
`linearizedAlessandrini_eq_zero_of_defect_zero`). Тогда `K₁ = K₂` и `G₁ = G₂`
на `Ω`. -/
theorem small_contrast_calderon_uniqueness
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0)
    (K1 G1 K2 G2 : X → ℝ)
    (hδK : ContDiff ℝ (⊤ : ℕ∞) (fun x => K1 x - K2 x))
    (hδG : ContDiff ℝ (⊤ : ℕ∞) (fun x => G1 x - G2 x))
    (hδKsupp : HasCompactSupport (fun x => K1 x - K2 x))
    (hδGsupp : HasCompactSupport (fun x => G1 x - G2 x))
    (hδKsub : Function.support (fun x => K1 x - K2 x) ⊆ Ω)
    (hδGsub : Function.support (fun x => G1 x - G2 x) ⊆ Ω)
    (horth : ∀ U1 U2 : H1C Ω, WeakSolutionC Ω (fun _ => K0) (fun _ => G0) U1 →
      WeakSolutionC Ω (fun _ => K0) (fun _ => G0) U2 →
      linearizedAlessandrini Ω (fun x => K1 x - K2 x) (fun x => G1 x - G2 x) U1 U2 = 0) :
    ∀ x ∈ Ω, K1 x = K2 x ∧ G1 x = G2 x := by
  have h := linearized_calderon_cgo_uniqueness Ω hΩ K0 G0 hK hG
    (fun x => K1 x - K2 x) (fun x => G1 x - G2 x) hδK hδG hδKsupp hδGsupp hδKsub hδGsub
    horth
  intro x hx
  obtain ⟨h1, h2⟩ := h x hx
  exact ⟨sub_eq_zero.mp h1, sub_eq_zero.mp h2⟩

-- ============================================================================
-- Шаг 4: предел tau -> infinity (ВКБ-цепочка) и снятие horth
-- ============================================================================

/-- Данные поперечной CGO-пробы: два изотропных направления `zeta1, zeta2`
с суммой `I k` и общий поперечный вектор `a`. Это ровно данные, которые
строит `exists_cgo_data` и которые нужны для поперечной поляризации. -/
structure ScaledTransverseData where
  k : Fin 3 → ℝ
  hk : k ≠ 0
  a : C3
  ζ₁ : C3
  ζ₂ : C3
  hζ₁ : IsotropicCGO ζ₁
  hζ₂ : IsotropicCGO ζ₂
  hsum : ∀ i, ζ₁ i + ζ₂ i = Complex.I * (k i : ℂ)
  ha₁ : cgoDot a ζ₁ = 0
  ha₂ : cgoDot a ζ₂ = 0
  ha_sq : ∑ i, a i ^ 2 = ((∑ i, k i ^ 2 : ℝ) : ℂ)

/-- Данные продольной пробы Папковича--Нейбера: пара изотропных направлений
с суммой `I k`; вектор `a` и калибровка `b` восстанавливаются из `zeta`. -/
structure ScaledPapkovichData where
  k : Fin 3 → ℝ
  hk : k ≠ 0
  ζ₁ : C3
  ζ₂ : C3
  hζ₁ : IsotropicCGO ζ₁
  hζ₂ : IsotropicCGO ζ₂
  hsum : ∀ i, ζ₁ i + ζ₂ i = Complex.I * (k i : ℂ)

/-- **ВКБ-предел для пары фоновых CGO-решений.** Существует семейство
нелинейных CGO-решений `U1(tau), U2(tau)` двух модулей с `tau -> infinity`,
для которого нормированный интеграл Алессандрини сходится к линеаризованной
форме на фоновой паре `u1, u2`:

`tau^(-2) * integral_Omega A(K1,G1,K2,G2; U1(tau), U2(tau)) -> L(dK, dG; u1, u2)`.

Именно эта сходимость получается из ВКБ-цепочки: амплитуда имеет вид
`W_lead + R3` с `R3 = O(tau^(-3))`, поэтому члены `tau^2 * R3 = O(tau^(-1))`
исчезают в пределе. -/
def WKBLimit (Ω : Set X) (K1 G1 K2 G2 : X → ℝ) (u₁ u₂ : H1C Ω) : Prop :=
  ∃ (τ : ℕ → ℝ) (U₁ U₂ : ℕ → H1C Ω),
    Tendsto τ atTop atTop ∧
    (∀ n, WeakSolutionC Ω K1 G1 (U₁ n)) ∧
    (∀ n, WeakSolutionC Ω K2 G2 (U₂ n)) ∧
    Tendsto (fun n =>
      (∫ x, complexAlessandriniIntegrand Ω K1 G1 K2 G2 (U₁ n) (U₂ n) x
        ∂(volume.restrict Ω)) / (τ n) ^ 2) atTop
      (𝓝 (linearizedAlessandrini Ω (fun x => K1 x - K2 x) (fun x => G1 x - G2 x) u₁ u₂))

/-- **Интерфейс ВКБ-предела** `exists_scaled_potential_cgo`: для каждой
поперечной и каждой продольной CGO-пробы существует масштабированное семейство
CGO-решений обоих модулей с пределом `WKBLimit`.

Это единственная гипотеза, остающаяся от полной ВКБ-сшивки
(`LamePotentialMatrixForm` + `WKBTransportChain` + `blockTriangular_dbar_transport_wa`);
всё, что идёт после неё (предел, двухэтапное восстановление `G1 = G2`,
затем `K1 = K2`), доказано ниже без дополнительных предположений. -/
def exists_scaled_potential_cgo (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ)
    (K1 G1 K2 G2 : X → ℝ) : Prop :=
  (∀ P : ScaledTransverseData, WKBLimit Ω K1 G1 K2 G2
      (transverseH1C Ω hΩ P.ζ₁ P.a) (transverseH1C Ω hΩ P.ζ₂ P.a)) ∧
  (∀ P : ScaledPapkovichData, WKBLimit Ω K1 G1 K2 G2
      (papkovichH1C Ω hΩ P.ζ₁ (fun i => star (P.ζ₁ i))
        (papkovichB K0 G0 (fun i => star (P.ζ₁ i))))
      (papkovichH1C Ω hΩ P.ζ₂ (fun i => star (P.ζ₂ i))
        (papkovichB K0 G0 (fun i => star (P.ζ₂ i)))))

/-- Подынтегральное выражение Алессандрини при совпадающих модулях равно нулю. -/
lemma complexAlessandriniIntegrand_self (Ω : Set X) (K G : X → ℝ)
    (u₁ u₂ : H1C Ω) (x : X) :
    complexAlessandriniIntegrand Ω K G K G u₁ u₂ x = 0 := by
  simp only [complexAlessandriniIntegrand, alessandriniDefectIntegrand]
  apply Complex.ext <;> simp

/-- Линеаризованная форма Алессандрини с нулевым возмущением равна нулю. -/
lemma linearizedAlessandrini_self (Ω : Set X) (K G : X → ℝ) (u₁ u₂ : H1C Ω) :
    linearizedAlessandrini Ω (fun x => K x - K x) (fun x => G x - G x) u₁ u₂ = 0 := by
  rw [linearizedAlessandrini_eq_integral]
  have hfun : (fun x => linearizedAlessandriniIntegrand Ω (fun x => K x - K x)
      (fun x => G x - G x) u₁ u₂ x) = fun _ => (0 : ℂ) := by
    funext x
    simp only [linearizedAlessandriniIntegrand]
    simp
  rw [hfun]
  simp

/-- **Невырожденность интерфейса**: при совпадающих модулях `WKBLimit`
выполнен (интеграл Алессандрини тождественно нулевой, предел тривиален). -/
lemma WKBLimit_self (Ω : Set X) (K G : X → ℝ) (u₁ u₂ : H1C Ω)
    (h₁ : WeakSolutionC Ω K G u₁) (h₂ : WeakSolutionC Ω K G u₂) :
    WKBLimit Ω K G K G u₁ u₂ := by
  refine ⟨fun n => (n : ℝ) + 1, fun _ => u₁, fun _ => u₂, ?_,
    fun _ => h₁, fun _ => h₂, ?_⟩
  · exact tendsto_atTop_add_const_right _ 1 tendsto_natCast_atTop_atTop
  · have hL : linearizedAlessandrini Ω (fun x => K x - K x) (fun x => G x - G x)
        u₁ u₂ = 0 := linearizedAlessandrini_self Ω K G u₁ u₂
    rw [hL]
    have hI : (∫ x, complexAlessandriniIntegrand Ω K G K G u₁ u₂ x
        ∂(volume.restrict Ω)) = 0 := by
      have hfun : (fun x => complexAlessandriniIntegrand Ω K G K G u₁ u₂ x)
          = fun _ => (0 : ℂ) := by
        funext x
        exact complexAlessandriniIntegrand_self Ω K G u₁ u₂ x
      rw [hfun]
      simp
    simp only [hI, zero_div]
    exact tendsto_const_nhds

/-- **Интерфейс не пуст**: в случае отсутствия контраста (`K1 = K2 = K0`,
`G1 = G2 = G0`) `exists_scaled_potential_cgo` выполнен. -/
theorem exists_scaled_potential_cgo_self
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0) :
    exists_scaled_potential_cgo Ω hΩ K0 G0 (fun _ => K0) (fun _ => G0)
      (fun _ => K0) (fun _ => G0) := by
  constructor
  · intro P
    exact WKBLimit_self Ω _ _ _ _
      ((constant_lame_transverse_cgo K0 G0 hK hG P.ζ₁ P.a P.hζ₁ P.ha₁ Ω hΩ).2.2.1)
      ((constant_lame_transverse_cgo K0 G0 hK hG P.ζ₂ P.a P.hζ₂ P.ha₂ Ω hΩ).2.2.1)
  · intro P
    have hcal₁ : 2 * (G0 : ℂ) * cgoDot (papkovichB K0 G0 (fun i => star (P.ζ₁ i))) P.ζ₁
        + (((K0 - 2 * G0 / 3) + G0 : ℝ) : ℂ)
          * (cgoDot (fun i => star (P.ζ₁ i)) P.ζ₁
            + cgoDot (papkovichB K0 G0 (fun i => star (P.ζ₁ i))) P.ζ₁) = 0 :=
      papkovichB_calibration K0 G0 hK hG P.ζ₁ (fun i => star (P.ζ₁ i))
    have hcal₂ : 2 * (G0 : ℂ) * cgoDot (papkovichB K0 G0 (fun i => star (P.ζ₂ i))) P.ζ₂
        + (((K0 - 2 * G0 / 3) + G0 : ℝ) : ℂ)
          * (cgoDot (fun i => star (P.ζ₂ i)) P.ζ₂
            + cgoDot (papkovichB K0 G0 (fun i => star (P.ζ₂ i))) P.ζ₂) = 0 :=
      papkovichB_calibration K0 G0 hK hG P.ζ₂ (fun i => star (P.ζ₂ i))
    exact WKBLimit_self Ω _ _ _ _
      ((constant_lame_papkovich_cgo K0 G0 hK hG P.ζ₁ _ _
        P.hζ₁ hcal₁ Ω hΩ).2.2.1)
      ((constant_lame_papkovich_cgo K0 G0 hK hG P.ζ₂ _ _
        P.hζ₂ hcal₂ Ω hΩ).2.2.1)

/-- **Предел ВКБ обнуляет линеаризованную форму.** Если нормированные
интегралы Алессандрини вдоль масштабированного семейства сходятся к `L`,
а сами интегралы равны нулю (равенство `DN`), то `L = 0`. -/
theorem linearizedAlessandrini_eq_zero_of_WKBLimit
    (Ω : Set X) (hΩ : Domain Ω)
    (K1 G1 K2 G2 : X → ℝ) (hAdm1 : Admissible Ω K1 G1) (hAdm2 : Admissible Ω K2 G2)
    (hDN : DN Ω K1 G1 = DN Ω K2 G2)
    (u₁ u₂ : H1C Ω) (hlim : WKBLimit Ω K1 G1 K2 G2 u₁ u₂) :
    linearizedAlessandrini Ω (fun x => K1 x - K2 x) (fun x => G1 x - G2 x) u₁ u₂ = 0 := by
  obtain ⟨τ, U₁, U₂, -, hW₁, hW₂, hT⟩ := hlim
  have hzero : ∀ n, (∫ x, complexAlessandriniIntegrand Ω K1 G1 K2 G2 (U₁ n) (U₂ n) x
      ∂(volume.restrict Ω)) = 0 := fun n =>
    defect_eq_zero_of_dn_eq Ω hΩ K1 G1 K2 G2 hAdm1 hAdm2 hDN (U₁ n) (U₂ n)
      (hW₁ n) (hW₂ n)
  have hconst : Tendsto (fun n =>
      (∫ x, complexAlessandriniIntegrand Ω K1 G1 K2 G2 (U₁ n) (U₂ n) x
        ∂(volume.restrict Ω)) / (τ n) ^ 2) atTop (𝓝 0) := by
    have hfun : (fun n =>
        (∫ x, complexAlessandriniIntegrand Ω K1 G1 K2 G2 (U₁ n) (U₂ n) x
          ∂(volume.restrict Ω)) / (τ n) ^ 2) = fun _ => (0 : ℂ) := by
      funext n
      rw [hzero n]
      exact zero_div _
    rw [hfun]
    exact tendsto_const_nhds
  exact tendsto_nhds_unique hT hconst

/-- **Поперечная поляризация при ВКБ-пределе.** Из интерфейса
`exists_scaled_potential_cgo` и равенства `DN` интеграл Фурье от `G1 - G2`
обращается в нуль. -/
theorem fourierIntegral_eq_zero_of_scaled_transverse
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ)
    (K1 G1 K2 G2 : X → ℝ) (hAdm1 : Admissible Ω K1 G1) (hAdm2 : Admissible Ω K2 G2)
    (hDN : DN Ω K1 G1 = DN Ω K2 G2)
    (hscale : exists_scaled_potential_cgo Ω hΩ K0 G0 K1 G1 K2 G2)
    (k : Fin 3 → ℝ) (hk : k ≠ 0) :
    ∫ x in Ω, ((G1 x - G2 x : ℝ) : ℂ) * cgoWaveMod k x = 0 := by
  obtain ⟨a, ζ₁, ζ₂, ha_sq, haζ₁, haζ₂, hζ₁, hζ₂, hsum⟩ := exists_cgo_data k hk
  have hlim := hscale.1 ({ k := k, hk := hk, a := a, ζ₁ := ζ₁, ζ₂ := ζ₂, hζ₁ := hζ₁, hζ₂ := hζ₂, hsum := hsum, ha₁ := haζ₁, ha₂ := haζ₂, ha_sq := ha_sq } : ScaledTransverseData)
  have h0 : linearizedAlessandrini Ω (fun x => K1 x - K2 x) (fun x => G1 x - G2 x)
      (transverseH1C Ω hΩ ζ₁ a) (transverseH1C Ω hΩ ζ₂ a) = 0 :=
    linearizedAlessandrini_eq_zero_of_WKBLimit Ω hΩ K1 G1 K2 G2 hAdm1 hAdm2 hDN _ _ hlim
  rw [linearizedAlessandrini_eq_integral] at h0
  have hdiv₁ : divC Ω (transverseH1C Ω hΩ ζ₁ a) =ᵐ[volume.restrict Ω] 0 := by
    filter_upwards [divC_transverseH1C_ae Ω hΩ ζ₁ a] with x hx
    rw [hx]
    exact divVC_transverseC_eq_zero ζ₁ a x hζ₁ haζ₁
  have hdiv₂ : divC Ω (transverseH1C Ω hΩ ζ₂ a) =ᵐ[volume.restrict Ω] 0 := by
    filter_upwards [divC_transverseH1C_ae Ω hΩ ζ₂ a] with x hx
    rw [hx]
    exact divVC_transverseC_eq_zero ζ₂ a x hζ₂ haζ₂
  have hcontr := strainC_contract_transverse_ae Ω hΩ k ζ₁ ζ₂ a hsum hζ₁ hζ₂
    haζ₁ haζ₂ ha_sq
  have hInt : (fun x => linearizedAlessandriniIntegrand Ω (fun x => K1 x - K2 x)
        (fun x => G1 x - G2 x) (transverseH1C Ω hΩ ζ₁ a) (transverseH1C Ω hΩ ζ₂ a) x)
      =ᵐ[volume.restrict Ω]
      fun x => (-(((∑ i, k i ^ 2 : ℝ) : ℂ) ^ 2 / 2))
        * (((G1 x - G2 x : ℝ) : ℂ) * cgoWaveMod k x) := by
    filter_upwards [hdiv₁, hdiv₂, hcontr] with x hx1 hx2 hx3
    simp only [Pi.zero_apply] at hx1 hx2
    rw [linearizedAlessandriniIntegrand, hx1, hx2, hx3]
    ring
  rw [show ∫ x in Ω, linearizedAlessandriniIntegrand Ω (fun x => K1 x - K2 x)
        (fun x => G1 x - G2 x) (transverseH1C Ω hΩ ζ₁ a) (transverseH1C Ω hΩ ζ₂ a) x
      = ∫ x in Ω, (-(((∑ i, k i ^ 2 : ℝ) : ℂ) ^ 2 / 2))
          * (((G1 x - G2 x : ℝ) : ℂ) * cgoWaveMod k x) from integral_congr_ae hInt] at h0
  rw [integral_const_mul] at h0
  have hksq : 0 < ∑ i, k i ^ 2 := sum_sq_pos_of_ne_zero k hk
  have hC : (((∑ i, k i ^ 2 : ℝ) : ℂ) ^ 2 / 2) ≠ 0 := by
    have h1 : ((∑ i, k i ^ 2 : ℝ) : ℂ) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr (ne_of_gt hksq)
    exact div_ne_zero (pow_ne_zero 2 h1) (by norm_num)
  have hneg : (-(((∑ i, k i ^ 2 : ℝ) : ℂ) ^ 2 / 2)) ≠ 0 := neg_ne_zero.mpr hC
  exact (mul_eq_zero.mp h0).resolve_left hneg

/-- **Этап A: восстановление `G1 = G2`.** Из обращения в нуль интегралов Фурье
от `G1 - G2` и инъективности Фурье (`scalar_cgo_uniqueness`) следует
`G1 = G2` на `Omega`. -/
theorem deltaG_eq_zero_of_scaled
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ)
    (K1 G1 K2 G2 : X → ℝ) (hAdm1 : Admissible Ω K1 G1) (hAdm2 : Admissible Ω K2 G2)
    (hDN : DN Ω K1 G1 = DN Ω K2 G2)
    (hscale : exists_scaled_potential_cgo Ω hΩ K0 G0 K1 G1 K2 G2)
    (hδG : ContDiff ℝ (⊤ : ℕ∞) (fun x => G1 x - G2 x))
    (hδGsupp : HasCompactSupport (fun x => G1 x - G2 x))
    (hδGsub : Function.support (fun x => G1 x - G2 x) ⊆ Ω) :
    ∀ x ∈ Ω, G1 x - G2 x = 0 := by
  have hint : Integrable (fun x => ((G1 x - G2 x : ℝ) : ℂ)) (volume.restrict Ω) := by
    have hcont : Continuous fun x => ((G1 x - G2 x : ℝ) : ℂ) :=
      Complex.continuous_ofReal.comp hδG.continuous
    have hsupp : HasCompactSupport fun x => ((G1 x - G2 x : ℝ) : ℂ) :=
      hδGsupp.comp_left (g := fun r : ℝ => (r : ℂ)) (by simp)
    exact (hcont.integrable_of_hasCompactSupport hsupp).mono_measure Measure.restrict_le_self
  have hFcont : Continuous fun k : Fin 3 → ℝ =>
      ∫ x in Ω, ((G1 x - G2 x : ℝ) : ℂ) * cgoWaveMod k x :=
    continuous_fourierIntegral Ω (fun x => G1 x - G2 x) hint
  have hall : ∀ k : Fin 3 → ℝ,
      ∫ x in Ω, ((G1 x - G2 x : ℝ) : ℂ) * cgoWaveMod k x = 0 := by
    intro k
    rcases eq_or_ne k 0 with rfl | hk
    · exact eq_zero_of_forall_ne_zero hFcont fun k hk =>
        fourierIntegral_eq_zero_of_scaled_transverse Ω hΩ K0 G0 K1 G1 K2 G2
          hAdm1 hAdm2 hDN hscale k hk
    · exact fourierIntegral_eq_zero_of_scaled_transverse Ω hΩ K0 G0 K1 G1 K2 G2
        hAdm1 hAdm2 hDN hscale k hk
  exact scalar_cgo_uniqueness Ω (fun x => G1 x - G2 x) hδG hδGsupp hδGsub hall

/-- **Продольная поляризация при ВКБ-пределе.** При уже доказанном `G1 = G2`
интеграл Фурье от `K1 - K2` обращается в нуль. -/
theorem fourierIntegral_eq_zero_of_scaled_papkovich
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0)
    (K1 G1 K2 G2 : X → ℝ) (hAdm1 : Admissible Ω K1 G1) (hAdm2 : Admissible Ω K2 G2)
    (hDN : DN Ω K1 G1 = DN Ω K2 G2)
    (hscale : exists_scaled_potential_cgo Ω hΩ K0 G0 K1 G1 K2 G2)
    (hδG : ∀ x ∈ Ω, G1 x - G2 x = 0)
    (k : Fin 3 → ℝ) (hk : k ≠ 0) :
    ∫ x in Ω, ((K1 x - K2 x : ℝ) : ℂ) * cgoWaveMod k x = 0 := by
  obtain ⟨-, ζ₁, ζ₂, -, -, -, hζ₁, hζ₂, hsum⟩ := exists_cgo_data k hk
  let a₁ : C3 := fun i => star (ζ₁ i)
  let a₂ : C3 := fun i => star (ζ₂ i)
  let b₁ : C3 := papkovichB K0 G0 a₁
  let b₂ : C3 := papkovichB K0 G0 a₂
  have hcal₁ : 2 * (G0 : ℂ) * cgoDot b₁ ζ₁
      + (((K0 - 2 * G0 / 3) + G0 : ℝ) : ℂ) * (cgoDot a₁ ζ₁ + cgoDot b₁ ζ₁) = 0 :=
    papkovichB_calibration K0 G0 hK hG ζ₁ a₁
  have hcal₂ : 2 * (G0 : ℂ) * cgoDot b₂ ζ₂
      + (((K0 - 2 * G0 / 3) + G0 : ℝ) : ℂ) * (cgoDot a₂ ζ₂ + cgoDot b₂ ζ₂) = 0 :=
    papkovichB_calibration K0 G0 hK hG ζ₂ a₂
  have hlim := hscale.2 ({ k := k, hk := hk, ζ₁ := ζ₁, ζ₂ := ζ₂, hζ₁ := hζ₁, hζ₂ := hζ₂, hsum := hsum } : ScaledPapkovichData)
  have h0 : linearizedAlessandrini Ω (fun x => K1 x - K2 x) (fun x => G1 x - G2 x)
      (papkovichH1C Ω hΩ ζ₁ a₁ b₁) (papkovichH1C Ω hΩ ζ₂ a₂ b₂) = 0 :=
    linearizedAlessandrini_eq_zero_of_WKBLimit Ω hΩ K1 G1 K2 G2 hAdm1 hAdm2 hDN _ _ hlim
  rw [linearizedAlessandrini_eq_integral] at h0
  let c₁ : ℂ := (2 * (G0 : ℂ) / (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ)) * cgoDot a₁ ζ₁
  let c₂ : ℂ := (2 * (G0 : ℂ) / (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ)) * cgoDot a₂ ζ₂
  have hden : (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (by linarith)
  have ha₁ : cgoDot a₁ ζ₁ ≠ 0 := by
    rw [show cgoDot a₁ ζ₁ = (((∑ i, ‖ζ₁ i‖ ^ 2) : ℝ) : ℂ) from cgoDot_conj_self ζ₁]
    exact Complex.ofReal_ne_zero.mpr (ne_of_gt (sum_norm_sq_pos ζ₁ hζ₁.2))
  have ha₂ : cgoDot a₂ ζ₂ ≠ 0 := by
    rw [show cgoDot a₂ ζ₂ = (((∑ i, ‖ζ₂ i‖ ^ 2) : ℝ) : ℂ) from cgoDot_conj_self ζ₂]
    exact Complex.ofReal_ne_zero.mpr (ne_of_gt (sum_norm_sq_pos ζ₂ hζ₂.2))
  have hc₁ : c₁ ≠ 0 := by
    apply mul_ne_zero (div_ne_zero ?_ hden) ha₁
    exact mul_ne_zero (by norm_num) (Complex.ofReal_ne_zero.mpr (ne_of_gt hG))
  have hc₂ : c₂ ≠ 0 := by
    apply mul_ne_zero (div_ne_zero ?_ hden) ha₂
    exact mul_ne_zero (by norm_num) (Complex.ofReal_ne_zero.mpr (ne_of_gt hG))
  have hdiv₁ : divC Ω (papkovichH1C Ω hΩ ζ₁ a₁ b₁)
      =ᵐ[volume.restrict Ω] fun x => c₁ * expCGO ζ₁ x := by
    filter_upwards [divC_papkovichH1C_ae Ω hΩ ζ₁ a₁ b₁] with x hx
    rw [hx, divVC_papkovichC_eq K0 G0 hK hG ζ₁ a₁ b₁ hζ₁ hcal₁ x]
  have hdiv₂ : divC Ω (papkovichH1C Ω hΩ ζ₂ a₂ b₂)
      =ᵐ[volume.restrict Ω] fun x => c₂ * expCGO ζ₂ x := by
    filter_upwards [divC_papkovichH1C_ae Ω hΩ ζ₂ a₂ b₂] with x hx
    rw [hx, divVC_papkovichC_eq K0 G0 hK hG ζ₂ a₂ b₂ hζ₂ hcal₂ x]
  have hInt : (fun x => linearizedAlessandriniIntegrand Ω (fun x => K1 x - K2 x)
        (fun x => G1 x - G2 x)
        (papkovichH1C Ω hΩ ζ₁ a₁ b₁) (papkovichH1C Ω hΩ ζ₂ a₂ b₂) x)
      =ᵐ[volume.restrict Ω]
      fun x => ((K1 x - K2 x : ℝ) : ℂ) * (c₁ * c₂ * cgoWaveMod k x) := by
    filter_upwards [hdiv₁, hdiv₂, ae_restrict_mem hΩ.1.measurableSet] with x hx1 hx2 hxΩ
    have hsub : G1 x - G2 x = 0 := hδG x hxΩ
    rw [linearizedAlessandriniIntegrand, hx1, hx2, hsub]
    have hexp : expCGO ζ₁ x * expCGO ζ₂ x = cgoWaveMod k x :=
      expCGO_mul_eq_cgoWaveMod k ζ₁ ζ₂ hsum x
    rw [mul_assoc]
    rw [show c₁ * expCGO ζ₁ x * (c₂ * expCGO ζ₂ x) = c₁ * c₂ * cgoWaveMod k x by
      rw [← hexp]
      ring]
    simp only [Complex.ofReal_zero, zero_mul, mul_zero, add_zero]
    ring
  rw [show ∫ x in Ω, linearizedAlessandriniIntegrand Ω (fun x => K1 x - K2 x)
        (fun x => G1 x - G2 x)
        (papkovichH1C Ω hΩ ζ₁ a₁ b₁) (papkovichH1C Ω hΩ ζ₂ a₂ b₂) x
      = ∫ x in Ω, ((K1 x - K2 x : ℝ) : ℂ) * (c₁ * c₂ * cgoWaveMod k x) from
        integral_congr_ae hInt] at h0
  have hrearr : ∫ x in Ω, ((K1 x - K2 x : ℝ) : ℂ) * (c₁ * c₂ * cgoWaveMod k x)
      = (c₁ * c₂) * ∫ x in Ω, ((K1 x - K2 x : ℝ) : ℂ) * cgoWaveMod k x := by
    rw [show (fun x => ((K1 x - K2 x : ℝ) : ℂ) * (c₁ * c₂ * cgoWaveMod k x))
        = fun x => (c₁ * c₂) * (((K1 x - K2 x : ℝ) : ℂ) * cgoWaveMod k x) from by
      funext x
      ring]
    rw [integral_const_mul]
  rw [hrearr] at h0
  exact (mul_eq_zero.mp h0).resolve_left (mul_ne_zero hc₁ hc₂)

/-- **Этап B: восстановление `K1 = K2`.** При уже доказанном `G1 = G2`
обращение в нуль интегралов Фурье от `K1 - K2` даёт `K1 = K2` на `Omega`. -/
theorem deltaK_eq_zero_of_scaled
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0)
    (K1 G1 K2 G2 : X → ℝ) (hAdm1 : Admissible Ω K1 G1) (hAdm2 : Admissible Ω K2 G2)
    (hDN : DN Ω K1 G1 = DN Ω K2 G2)
    (hscale : exists_scaled_potential_cgo Ω hΩ K0 G0 K1 G1 K2 G2)
    (hδG : ∀ x ∈ Ω, G1 x - G2 x = 0)
    (hδK : ContDiff ℝ (⊤ : ℕ∞) (fun x => K1 x - K2 x))
    (hδKsupp : HasCompactSupport (fun x => K1 x - K2 x))
    (hδKsub : Function.support (fun x => K1 x - K2 x) ⊆ Ω) :
    ∀ x ∈ Ω, K1 x - K2 x = 0 := by
  have hint : Integrable (fun x => ((K1 x - K2 x : ℝ) : ℂ)) (volume.restrict Ω) := by
    have hcont : Continuous fun x => ((K1 x - K2 x : ℝ) : ℂ) :=
      Complex.continuous_ofReal.comp hδK.continuous
    have hsupp : HasCompactSupport fun x => ((K1 x - K2 x : ℝ) : ℂ) :=
      hδKsupp.comp_left (g := fun r : ℝ => (r : ℂ)) (by simp)
    exact (hcont.integrable_of_hasCompactSupport hsupp).mono_measure Measure.restrict_le_self
  have hFcont : Continuous fun k : Fin 3 → ℝ =>
      ∫ x in Ω, ((K1 x - K2 x : ℝ) : ℂ) * cgoWaveMod k x :=
    continuous_fourierIntegral Ω (fun x => K1 x - K2 x) hint
  have hall : ∀ k : Fin 3 → ℝ,
      ∫ x in Ω, ((K1 x - K2 x : ℝ) : ℂ) * cgoWaveMod k x = 0 := by
    intro k
    rcases eq_or_ne k 0 with rfl | hk
    · exact eq_zero_of_forall_ne_zero hFcont fun k hk =>
        fourierIntegral_eq_zero_of_scaled_papkovich Ω hΩ K0 G0 hK hG K1 G1 K2 G2
          hAdm1 hAdm2 hDN hscale hδG k hk
    · exact fourierIntegral_eq_zero_of_scaled_papkovich Ω hΩ K0 G0 hK hG K1 G1 K2 G2
        hAdm1 hAdm2 hDN hscale hδG k hk
  exact scalar_cgo_uniqueness Ω (fun x => K1 x - K2 x) hδK hδKsupp hδKsub hall

/-- **Снятие `horth`.** Из интерфейса ВКБ-предела и равенства `DN`
линеаризованная форма Алессандрини обращается в нуль на всех парах слабых
решений однородного фона `(K0, G0)`. -/
theorem horth_of_exists_scaled_potential_cgo
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0)
    (K1 G1 K2 G2 : X → ℝ) (hAdm1 : Admissible Ω K1 G1) (hAdm2 : Admissible Ω K2 G2)
    (hDN : DN Ω K1 G1 = DN Ω K2 G2)
    (hscale : exists_scaled_potential_cgo Ω hΩ K0 G0 K1 G1 K2 G2)
    (hδK : ContDiff ℝ (⊤ : ℕ∞) (fun x => K1 x - K2 x))
    (hδG : ContDiff ℝ (⊤ : ℕ∞) (fun x => G1 x - G2 x))
    (hδKsupp : HasCompactSupport (fun x => K1 x - K2 x))
    (hδGsupp : HasCompactSupport (fun x => G1 x - G2 x))
    (hδKsub : Function.support (fun x => K1 x - K2 x) ⊆ Ω)
    (hδGsub : Function.support (fun x => G1 x - G2 x) ⊆ Ω) :
    ∀ u₁ u₂ : H1C Ω, WeakSolutionC Ω (fun _ => K0) (fun _ => G0) u₁ →
      WeakSolutionC Ω (fun _ => K0) (fun _ => G0) u₂ →
      linearizedAlessandrini Ω (fun x => K1 x - K2 x) (fun x => G1 x - G2 x) u₁ u₂ = 0 := by
  have hG0 : ∀ x ∈ Ω, G1 x - G2 x = 0 :=
    deltaG_eq_zero_of_scaled Ω hΩ K0 G0 K1 G1 K2 G2 hAdm1 hAdm2 hDN hscale
      hδG hδGsupp hδGsub
  have hK0 : ∀ x ∈ Ω, K1 x - K2 x = 0 :=
    deltaK_eq_zero_of_scaled Ω hΩ K0 G0 hK hG K1 G1 K2 G2 hAdm1 hAdm2 hDN hscale hG0
      hδK hδKsupp hδKsub
  intro u₁ u₂ _ _
  rw [linearizedAlessandrini_eq_integral]
  have hzero : (fun x => linearizedAlessandriniIntegrand Ω (fun x => K1 x - K2 x)
      (fun x => G1 x - G2 x) u₁ u₂ x) =ᵐ[volume.restrict Ω] (0 : X → ℂ) := by
    filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
    have hk := hK0 x hx
    have hg := hG0 x hx
    simp only [linearizedAlessandriniIntegrand, hk, hg, Pi.zero_apply,
      Complex.ofReal_zero]
    ring
  rw [integral_congr_ae hzero]
  simp

/-- **Единственность Кальдерона при малом контрасте без `horth`.**
Та же теорема, что `small_contrast_calderon_uniqueness`, но гипотеза `horth`
заменена на содержательное равенство `DN` и интерфейс ВКБ-предела
`exists_scaled_potential_cgo`. -/
theorem small_contrast_calderon_uniqueness_of_scaled
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0)
    (K1 G1 K2 G2 : X → ℝ) (hAdm1 : Admissible Ω K1 G1) (hAdm2 : Admissible Ω K2 G2)
    (hDN : DN Ω K1 G1 = DN Ω K2 G2)
    (hscale : exists_scaled_potential_cgo Ω hΩ K0 G0 K1 G1 K2 G2)
    (hδK : ContDiff ℝ (⊤ : ℕ∞) (fun x => K1 x - K2 x))
    (hδG : ContDiff ℝ (⊤ : ℕ∞) (fun x => G1 x - G2 x))
    (hδKsupp : HasCompactSupport (fun x => K1 x - K2 x))
    (hδGsupp : HasCompactSupport (fun x => G1 x - G2 x))
    (hδKsub : Function.support (fun x => K1 x - K2 x) ⊆ Ω)
    (hδGsub : Function.support (fun x => G1 x - G2 x) ⊆ Ω) :
    ∀ x ∈ Ω, K1 x = K2 x ∧ G1 x = G2 x :=
  small_contrast_calderon_uniqueness Ω hΩ K0 G0 hK hG K1 G1 K2 G2 hδK hδG
    hδKsupp hδGsupp hδKsub hδGsub
    (horth_of_exists_scaled_potential_cgo Ω hΩ K0 G0 hK hG K1 G1 K2 G2 hAdm1 hAdm2
      hDN hscale hδK hδG hδKsupp hδGsupp hδKsub hδGsub)

-- ============================================================================
-- Шаг 0'': рескейлинг области и коэффициентов (L2b)
-- ============================================================================

open scoped Pointwise

/-- Гомотетия `x ↦ s • x` как гомеоморфизм (при `s ≠ 0`). -/
def rescaleHomeomorph (s : ℝ) (hs : s ≠ 0) : X ≃ₜ X where
  toFun := fun x => s • x
  invFun := fun x => s⁻¹ • x
  left_inv := fun x => by
    change s⁻¹ • (s • x) = x
    rw [smul_smul, inv_mul_cancel₀ hs, one_smul]
  right_inv := fun x => by
    change s • (s⁻¹ • x) = x
    rw [smul_smul, mul_inv_cancel₀ hs, one_smul]
  continuous_toFun := continuous_const_smul s
  continuous_invFun := continuous_const_smul s⁻¹

@[simp] theorem rescaleHomeomorph_apply (s : ℝ) (hs : s ≠ 0) (x : X) :
    rescaleHomeomorph s hs x = s • x := rfl

@[simp] theorem rescaleHomeomorph_symm_apply (s : ℝ) (hs : s ≠ 0) (x : X) :
    (rescaleHomeomorph s hs).symm x = s⁻¹ • x := rfl

/-- Рескейлинг множества: `rescaleSet s Ω = s • Ω`. -/
def rescaleSet (s : ℝ) (Ω : Set X) : Set X := s • Ω

/-- Рескейлинг коэффициента: `rescaleCoeff s K x = K (s⁻¹ • x)`. -/
def rescaleCoeff (s : ℝ) (K : X → ℝ) : X → ℝ := fun x => K (s⁻¹ • x)

/-- Растяжение поля: `rescaleFun s f x = f (s • x)`. -/
def rescaleFun (s : ℝ) (f : X → V) : X → V := fun x => f (s • x)

theorem mem_rescaleSet {s : ℝ} (hs : s ≠ 0) {Ω : Set X} {x : X} :
    x ∈ rescaleSet s Ω ↔ s⁻¹ • x ∈ Ω := by
  rw [rescaleSet, Set.mem_smul_set_iff_inv_smul_mem₀ hs]

theorem rescaleCoeff_apply (s : ℝ) (K : X → ℝ) (x : X) :
    rescaleCoeff s K x = K (s⁻¹ • x) := rfl

theorem rescaleCoeff_smul {s : ℝ} (hs : s ≠ 0) (K : X → ℝ) (x : X) :
    rescaleCoeff s K (s • x) = K x := by
  rw [rescaleCoeff, inv_smul_smul₀ hs]

theorem rescaleFun_apply (s : ℝ) (f : X → V) (x : X) :
    rescaleFun s f x = f (s • x) := rfl

theorem image_rescaleHomeomorph (s : ℝ) (hs : s ≠ 0) (Ω : Set X) :
    (rescaleHomeomorph s hs) '' Ω = rescaleSet s Ω := by
  rw [rescaleSet, ← image_smul]
  rfl

theorem isOpen_rescaleSet {s : ℝ} (hs : s ≠ 0) {Ω : Set X} :
    IsOpen (rescaleSet s Ω) ↔ IsOpen Ω := by
  rw [← image_rescaleHomeomorph s hs]
  exact (rescaleHomeomorph s hs).isOpen_image

theorem isConnected_rescaleSet {s : ℝ} (hs : s ≠ 0) {Ω : Set X} :
    IsConnected (rescaleSet s Ω) ↔ IsConnected Ω := by
  rw [← image_rescaleHomeomorph s hs]
  exact (rescaleHomeomorph s hs).isConnected_image

theorem closure_rescaleSet {s : ℝ} (hs : s ≠ 0) (Ω : Set X) :
    closure (rescaleSet s Ω) = rescaleSet s (closure Ω) := by
  rw [← image_rescaleHomeomorph s hs, ← image_rescaleHomeomorph s hs (closure Ω)]
  exact ((rescaleHomeomorph s hs).image_closure Ω).symm

theorem frontier_rescaleSet {s : ℝ} (hs : s ≠ 0) (Ω : Set X) :
    frontier (rescaleSet s Ω) = rescaleSet s (frontier Ω) := by
  rw [← image_rescaleHomeomorph s hs, ← image_rescaleHomeomorph s hs (frontier Ω)]
  exact ((rescaleHomeomorph s hs).image_frontier Ω).symm

theorem isBounded_rescaleSet {s : ℝ} (hs : s ≠ 0) {Ω : Set X} :
    Bornology.IsBounded (rescaleSet s Ω) ↔ Bornology.IsBounded Ω := by
  constructor
  · intro h
    obtain ⟨R, hR⟩ := h.subset_closedBall (0 : X)
    refine Metric.isBounded_iff_subset_closedBall (0 : X) |>.mpr ⟨|s⁻¹| * R, ?_⟩
    intro x hx
    have hmem : s • x ∈ rescaleSet s Ω := ⟨x, hx, rfl⟩
    have hnorm := hR hmem
    rw [Metric.mem_closedBall, dist_zero_right] at hnorm ⊢
    calc
      ‖x‖ = ‖s⁻¹ • (s • x)‖ := by rw [inv_smul_smul₀ hs]
      _ = |s⁻¹| * ‖s • x‖ := norm_smul _ _
      _ ≤ |s⁻¹| * R := mul_le_mul_of_nonneg_left hnorm (abs_nonneg _)
  · intro h
    obtain ⟨R, hR⟩ := h.subset_closedBall (0 : X)
    refine Metric.isBounded_iff_subset_closedBall (0 : X) |>.mpr ⟨|s| * R, ?_⟩
    rintro _ ⟨x, hx, rfl⟩
    have hnorm := hR hx
    rw [Metric.mem_closedBall, dist_zero_right] at hnorm ⊢
    calc
      ‖s • x‖ = |s| * ‖x‖ := norm_smul _ _
      _ ≤ |s| * R := mul_le_mul_of_nonneg_left hnorm (abs_nonneg _)

/-- `SmoothBoundary` сохраняется при гомотетии: карта `e` заменяется на
`e ∘ (s⁻¹ • ·)`. -/
theorem smoothBoundary_rescaleSet {s : ℝ} (hs : s ≠ 0) {Ω : Set X}
    (hΩ : SmoothBoundary Ω) : SmoothBoundary (rescaleSet s Ω) := by
  intro x' hx'
  rw [frontier_rescaleSet hs] at hx'
  obtain ⟨x, hx, rfl⟩ := hx'
  obtain ⟨e, hxsrc, heCD, hesymmCD, he0, hsign⟩ := hΩ x hx
  let ρ : OpenPartialHomeomorph X X :=
    (rescaleHomeomorph s hs).symm.toOpenPartialHomeomorph
  let e' : OpenPartialHomeomorph X X := ρ.trans e
  have hρ : ∀ y, ρ y = s⁻¹ • y := fun y => rfl
  have hρsymm : ∀ y, ρ.symm y = s • y := fun y => rfl
  have he' : ∀ y, e' y = e (s⁻¹ • y) := fun y => rfl
  have hsource : s • x ∈ e'.source := by
    change s • x ∈ ρ.source ∩ ρ ⁻¹' e.source
    refine ⟨Set.mem_univ _, ?_⟩
    rw [Set.mem_preimage]
    have h2 : ρ (s • x) = x := by rw [hρ, inv_smul_smul₀ hs]
    rw [h2]
    exact hxsrc
  refine ⟨e', hsource, ?_, ?_, ?_, ?_⟩
  · -- гладкость `e'` на `e'.source`
    have h1 : ContDiffOn ℝ (⊤ : ℕ∞) (fun y : X => s⁻¹ • y) (Set.univ : Set X) :=
      (contDiff_const_smul (𝕜 := ℝ) (n := (⊤ : ℕ∞)) s⁻¹).contDiffOn (s := Set.univ)
    have h1' : ContDiffOn ℝ (⊤ : ℕ∞) (fun y : X => s⁻¹ • y) e'.source :=
      h1.mono (Set.subset_univ _)
    have hmap : MapsTo (fun y : X => s⁻¹ • y) e'.source e.source := by
      intro y hy
      exact hy.2
    have hcomp := heCD.comp h1' hmap
    convert hcomp using 2
    funext y
    rw [he' y]
    rfl
  · -- гладкость обратной карты на `e'.target`
    have h1 : ContDiffOn ℝ (⊤ : ℕ∞) (fun y : X => s • y) (Set.univ : Set X) :=
      (contDiff_const_smul (𝕜 := ℝ) (n := (⊤ : ℕ∞)) s).contDiffOn (s := Set.univ)
    have htgt : e'.target = e.target := by
      change (ρ.trans e).target = e.target
      rw [OpenPartialHomeomorph.trans_target]
      simp [ρ]
    rw [htgt]
    have hcomp := h1.comp hesymmCD (fun y _ => Set.mem_univ _)
    convert hcomp using 2
    funext y
    rfl
  · -- значение в точке
    have hval : e' (s • x) 0 = e x 0 := by
      rw [he']
      have h2 : s⁻¹ • (s • x) = x := inv_smul_smul₀ hs x
      rw [h2]
    rw [hval]
    exact he0
  · -- знак
    intro y' hy'
    rw [mem_rescaleSet hs]
    have hy'pre : s⁻¹ • y' ∈ e.source := by
      have h2 : ρ y' ∈ e.source := hy'.2
      rwa [hρ] at h2
    have hval : e' y' 0 = e (s⁻¹ • y') 0 := by rw [he']
    rw [hval]
    exact hsign (s⁻¹ • y') hy'pre

/-- `Domain` сохраняется при гомотетии. -/
theorem domain_rescaleSet {s : ℝ} (hs : s ≠ 0) {Ω : Set X} (hΩ : Domain Ω) :
    Domain (rescaleSet s Ω) :=
  ⟨(isOpen_rescaleSet hs).2 hΩ.1, (isConnected_rescaleSet hs).2 hΩ.2.1,
    (isBounded_rescaleSet hs).2 hΩ.2.2.1, smoothBoundary_rescaleSet hs hΩ.2.2.2⟩

theorem smoothUpTo_rescaleCoeff {s : ℝ} (hs : s ≠ 0) {Ω : Set X} {K : X → ℝ}
    (hK : SmoothUpTo Ω K) : SmoothUpTo (rescaleSet s Ω) (rescaleCoeff s K) := by
  obtain ⟨U, hUo, hUc, hKU⟩ := hK
  refine ⟨rescaleSet s U, ?_, ?_, ?_⟩
  · rw [← image_rescaleHomeomorph s hs]
    exact (rescaleHomeomorph s hs).isOpenMap U hUo
  · intro x hx
    rw [closure_rescaleSet hs] at hx
    exact smul_set_mono hUc hx
  · have h1 : ContDiffOn ℝ (⊤ : ℕ∞) (fun y : X => s⁻¹ • y) (rescaleSet s U) :=
      (contDiff_const_smul (𝕜 := ℝ) (n := (⊤ : ℕ∞)) s⁻¹).contDiffOn
    have hmap : MapsTo (fun y : X => s⁻¹ • y) (rescaleSet s U) U := by
      intro y hy
      rw [rescaleSet, Set.mem_smul_set_iff_inv_smul_mem₀ hs] at hy
      exact hy
    have hcomp := hKU.comp h1 hmap
    change ContDiffOn ℝ (⊤ : ℕ∞) (fun y : X => K (s⁻¹ • y)) (rescaleSet s U)
    exact hcomp

/-- `Admissible` сохраняется при гомотетии (с рескейлингом коэффициентов). -/
theorem admissible_rescaleSet {s : ℝ} (hs : s ≠ 0) {Ω : Set X} {K G : X → ℝ}
    (h : Admissible Ω K G) :
    Admissible (rescaleSet s Ω) (rescaleCoeff s K) (rescaleCoeff s G) := by
  obtain ⟨hK, hG, hpos⟩ := h
  refine ⟨smoothUpTo_rescaleCoeff hs hK, smoothUpTo_rescaleCoeff hs hG, ?_⟩
  intro x hx
  rw [closure_rescaleSet hs] at hx
  rw [rescaleSet] at hx
  rw [Set.mem_smul_set_iff_inv_smul_mem₀ hs] at hx
  have hp := hpos (s⁻¹ • x) hx
  simpa [rescaleCoeff] using hp

-- ============================================================================
-- Замена переменной в интегралах Лебега при `x ↦ s • x`
-- ============================================================================

theorem finrank_real_X : Module.finrank ℝ X = 3 := by
  rw [finrank_euclideanSpace]
  simp

/-- Мера Лебега под гомотетией: `T_* volume = |s³|⁻¹ • volume`. -/
theorem map_rescale_volume (s : ℝ) (hs : s ≠ 0) :
    Measure.map (fun x : X => s • x) volume
      = ENNReal.ofReal |(s ^ Module.finrank ℝ X)⁻¹| • volume :=
  Measure.map_addHaar_smul volume hs

/-- Ограничение меры на рескейленную область через образ меры. -/
theorem volume_restrict_rescaleSet {s : ℝ} (hs : 0 < s) (Ω : Set X)
    (hΩ : MeasurableSet Ω) :
    volume.restrict (rescaleSet s Ω) =
      (ENNReal.ofReal |(s ^ Module.finrank ℝ X)⁻¹|)⁻¹
        • Measure.map (fun x : X => s • x) (volume.restrict Ω) := by
  set c : ℝ≥0∞ := ENNReal.ofReal |(s ^ Module.finrank ℝ X)⁻¹| with hcdef
  have hc0 : c ≠ 0 := by
    rw [hcdef]
    exact ne_of_gt (ENNReal.ofReal_pos.mpr
      (abs_pos.mpr (inv_ne_zero (pow_ne_zero _ hs.ne'))))
  have hctop : c ≠ ∞ := ENNReal.ofReal_ne_top
  have hmeas : Measurable (fun x : X => s • x) := measurable_const_smul s
  have hms : MeasurableSet (rescaleSet s Ω) := by
    have hpre : rescaleSet s Ω = (fun x : X => s⁻¹ • x) ⁻¹' Ω := by
      ext x
      rw [Set.mem_preimage, mem_rescaleSet hs.ne']
    rw [hpre]
    exact hΩ.preimage (measurable_const_smul s⁻¹)
  have hpre : (fun x : X => s • x) ⁻¹' (rescaleSet s Ω) = Ω := by
    ext x
    rw [Set.mem_preimage, mem_rescaleSet hs.ne', inv_smul_smul₀ hs.ne']
  calc
    volume.restrict (rescaleSet s Ω)
        = c⁻¹ • (c • volume.restrict (rescaleSet s Ω)) := by
            rw [smul_smul, ENNReal.inv_mul_cancel hc0 hctop, one_smul]
    _ = c⁻¹ • (Measure.map (fun x : X => s • x) volume).restrict (rescaleSet s Ω) := by
            rw [map_rescale_volume s hs.ne', Measure.restrict_smul]
    _ = c⁻¹ • Measure.map (fun x : X => s • x) (volume.restrict Ω) := by
            rw [Measure.restrict_map hmeas hms, hpre]

/-- `MemLp` переносится при гомотетии (замена переменной в `L²`). -/
theorem memLp_rescaleSet_iff {s : ℝ} (hs : 0 < s) {Ω : Set X} (hΩ : MeasurableSet Ω)
    {f : X → V} :
    MemLp f 2 (volume.restrict (rescaleSet s Ω)) ↔
      MemLp (rescaleFun s f) 2 (volume.restrict Ω) := by
  set c : ℝ≥0∞ := ENNReal.ofReal |(s ^ Module.finrank ℝ X)⁻¹| with hcdef
  have hc0 : c ≠ 0 := by
    rw [hcdef]
    exact ne_of_gt (ENNReal.ofReal_pos.mpr
      (abs_pos.mpr (inv_ne_zero (pow_ne_zero _ hs.ne'))))
  have hctop : c ≠ ∞ := ENNReal.ofReal_ne_top
  have hT : Measurable (fun x : X => s • x) := measurable_const_smul s
  have hmp : MeasurePreserving (fun x : X => s • x) (volume.restrict Ω)
      (Measure.map (fun x : X => s • x) (volume.restrict Ω)) :=
    hT.measurePreserving _
  have hEmb : MeasurableEmbedding (fun x : X => s • x) :=
    (rescaleHomeomorph s hs.ne').toMeasurableEquiv.measurableEmbedding
  rw [volume_restrict_rescaleSet hs Ω hΩ]
  constructor
  · intro hf
    have hf' : MemLp f 2 (Measure.map (fun x : X => s • x) (volume.restrict Ω)) := by
      have h := hf.smul_measure (c := c) hctop
      rwa [smul_smul, ENNReal.mul_inv_cancel hc0 hctop, one_smul] at h
    have h2 := hf'.comp_measurePreserving hmp
    change MemLp (fun x : X => f (s • x)) 2 (volume.restrict Ω)
    exact h2
  · intro hf
    have hfae : AEStronglyMeasurable (fun x : X => f (s • x)) (volume.restrict Ω) :=
      hf.aestronglyMeasurable
    have hae : AEStronglyMeasurable f
        (Measure.map (fun x : X => s • x) (volume.restrict Ω)) :=
      (hmp.aestronglyMeasurable_comp_iff hEmb).mp hfae
    have heq : eLpNorm f 2 (Measure.map (fun x : X => s • x) (volume.restrict Ω))
        = eLpNorm (fun x : X => f (s • x)) 2 (volume.restrict Ω) :=
      (eLpNorm_comp_measurePreserving hae hmp).symm
    have hf' : MemLp f 2 (Measure.map (fun x : X => s • x) (volume.restrict Ω)) := by
      rw [memLp_iff] at hf ⊢
      rw [heq]
      exact hf
    exact hf'.smul_measure (c := c⁻¹) (ENNReal.inv_ne_top.mpr hc0)

/-- Обратная форма: `MemLp` на исходной области переносится на рескейленную
с обратным растяжением `s⁻¹`. -/
theorem memLp_rescaleSet_inv_iff {s : ℝ} (hs : 0 < s) {Ω : Set X} (hΩ : MeasurableSet Ω)
    {f : X → V} :
    MemLp f 2 (volume.restrict Ω) ↔
      MemLp (rescaleFun s⁻¹ f) 2 (volume.restrict (rescaleSet s Ω)) := by
  have hset : rescaleSet s⁻¹ (rescaleSet s Ω) = Ω := by
    ext x
    rw [rescaleSet, rescaleSet]
    rw [Set.mem_smul_set_iff_inv_smul_mem₀ (inv_ne_zero hs.ne'),
      Set.mem_smul_set_iff_inv_smul_mem₀ hs.ne']
    simp [smul_smul, inv_mul_cancel₀ hs.ne']
  have hms : MeasurableSet (rescaleSet s Ω) := by
    have hpre : rescaleSet s Ω = (fun x : X => s⁻¹ • x) ⁻¹' Ω := by
      ext x
      rw [Set.mem_preimage, mem_rescaleSet hs.ne']
    rw [hpre]
    exact hΩ.preimage (measurable_const_smul s⁻¹)
  have h := memLp_rescaleSet_iff (s := s⁻¹) (inv_pos.mpr hs) (Ω := rescaleSet s Ω) hms
    (f := f)
  rwa [hset] at h

/-- Носитель при рескейлинге: если `tsupport f ⊆ Ω`, то носитель обратного
растяжения лежит в `s • Ω`. -/
theorem tsupport_rescaleFun_inv_subset {s : ℝ} (hs : s ≠ 0) {f : X → V} {Ω : Set X}
    (hsub : tsupport f ⊆ Ω) :
    tsupport (rescaleFun s⁻¹ f) ⊆ rescaleSet s Ω := by
  have hsupp : Function.support (rescaleFun s⁻¹ f) = rescaleSet s (Function.support f) := by
    ext x
    rw [Function.mem_support, rescaleFun_apply, mem_rescaleSet hs, Function.mem_support]
  calc
    tsupport (rescaleFun s⁻¹ f) = closure (rescaleSet s (Function.support f)) := by
      rw [tsupport, hsupp]
    _ = rescaleSet s (closure (Function.support f)) := closure_rescaleSet hs _
    _ = rescaleSet s (tsupport f) := rfl
    _ ⊆ rescaleSet s Ω := smul_set_mono hsub

-- ============================================================================
-- Перенос вывода единственности с нормированной области
-- ============================================================================

/-- Геометрическая часть: если фиксированная область `Ω₀` содержит шар
`ball 0 (π/2)`, то любая ограниченная `Ω` гомотетией вкладывается в `Ω₀`. -/
theorem exists_rescaleSet_subset_of_contains_ball {Ω₀ : Set X}
    (hball : Metric.ball (0 : X) (Real.pi / 2) ⊆ Ω₀) {Ω : Set X}
    (hΩ : Bornology.IsBounded Ω) :
    ∃ s : ℝ, 0 < s ∧ rescaleSet s Ω ⊆ Ω₀ := by
  obtain ⟨s, hs, hsub⟩ := domain_rescale_into_ball Ω hΩ
  exact ⟨s, hs, fun x hx => by
    obtain ⟨y, hy, rfl⟩ := hx
    exact hball (hsub y hy)⟩

/-- **Перенос единственности Кальдерона с нормированной области на произвольную.**

Геометрия области обрабатывается безусловно: для ограниченной `Ω` находится
`s > 0` с `s • Ω ⊆ Ω₀` (см. `domain_rescale_into_ball`), а `Domain` и
`Admissible` переносятся гомотетией (`domain_rescaleSet`, `admissible_rescaleSet`).

Остаются две условные части:
* `hfixed` --- единственность на **одной фиксированной** нормированной области
  `Ω₀` (в текущем срезе это в точности то, что даёт
  `small_contrast_calderon_uniqueness_of_scaled` при наличии
  `exists_scaled_potential_cgo` на `Ω₀`);
* `hDNrescale` --- мост для `DN`: из равенства `DN` на `Ω` найти `s > 0`
  с `s • Ω ⊆ Ω₀`, получить равенство `DN` на `Ω₀` для рескейлированных
  коэффициентов и `exists_scaled_potential_cgo` на `Ω₀`. Это чисто аналитический
  перенос (следы `H¹`, корректность `dirichletSolution`), не геометрический:
  именно он пока не формализован в срезе.

Именно `hDNrescale` --- точный остаток: перенос `DN` и `exists_scaled_potential_cgo`
с произвольной `Ω` на фиксированную нормированную `Ω₀`. -/
theorem small_contrast_calderon_uniqueness_any_domain_of_scaled
    (K0 G0 : ℝ) (Ω₀ : Set X) (hΩ₀ : Domain Ω₀)
    (hfixed : ∀ (K1 G1 K2 G2 : X → ℝ),
      DN Ω₀ K1 G1 = DN Ω₀ K2 G2 →
      exists_scaled_potential_cgo Ω₀ hΩ₀ K0 G0 K1 G1 K2 G2 →
      ∀ x ∈ Ω₀, K1 x = K2 x ∧ G1 x = G2 x)
    (hDNrescale : ∀ (Ω : Set X) (K1 G1 K2 G2 : X → ℝ),
      DN Ω K1 G1 = DN Ω K2 G2 →
      ∃ s : ℝ, 0 < s ∧ rescaleSet s Ω ⊆ Ω₀ ∧
        DN Ω₀ (rescaleCoeff s K1) (rescaleCoeff s G1) =
          DN Ω₀ (rescaleCoeff s K2) (rescaleCoeff s G2) ∧
        exists_scaled_potential_cgo Ω₀ hΩ₀ K0 G0
          (rescaleCoeff s K1) (rescaleCoeff s G1) (rescaleCoeff s K2) (rescaleCoeff s G2))
    (Ω : Set X) (_hΩ : Domain Ω) (K1 G1 K2 G2 : X → ℝ)
    (hDN : DN Ω K1 G1 = DN Ω K2 G2) :
    ∀ x ∈ Ω, K1 x = K2 x ∧ G1 x = G2 x := by
  obtain ⟨s, hs, hsubΩ, hDN', hsc⟩ := hDNrescale Ω K1 G1 K2 G2 hDN
  have huniq := hfixed (rescaleCoeff s K1) (rescaleCoeff s G1)
    (rescaleCoeff s K2) (rescaleCoeff s G2) hDN' hsc
  intro x hx
  have hx' := hsubΩ ⟨x, hx, rfl⟩
  obtain ⟨h1, h2⟩ := huniq (s • x) hx'
  rw [rescaleCoeff_smul hs.ne' K1 x, rescaleCoeff_smul hs.ne' K2 x] at h1
  rw [rescaleCoeff_smul hs.ne' G1 x, rescaleCoeff_smul hs.ne' G2 x] at h2
  exact ⟨h1, h2⟩
-- ============================================================================
-- L2b-мост: Lp при скалярном умножении меры
-- ============================================================================

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {α : Type*} [MeasurableSpace α] {μ : Measure α}

theorem qmp_id_smul (c : ℝ≥0∞) :
    QuasiMeasurePreserving (id : α → α) (c • μ) μ :=
  ⟨aemeasurable_id, by
    simpa only [Measure.map_id] using Measure.smul_absolutelyContinuous (μ := μ) (c := c)⟩

theorem qmp_id_smul_of_ne_zero (c : ℝ≥0∞) (hc : c ≠ 0) :
    QuasiMeasurePreserving (id : α → α) μ (c • μ) :=
  ⟨aemeasurable_id, by
    simpa only [Measure.map_id] using Measure.absolutelyContinuous_smul (μ := μ) hc⟩

omit [NormedSpace ℝ E] in
private theorem memLp_lpSmulToFun (c : ℝ≥0∞) (hc : c ≠ ∞) (F : Lp E 2 μ) :
    MemLp ((F.1.compQuasiMeasurePreserving id (qmp_id_smul (μ := μ) c) :
      α →ₘ[c • μ] E) : α → E) 2 (c • μ) :=
  (show MemLp (F : α → E) 2 (c • μ) from
    (show MemLp (F : α → E) 2 μ from F.2).smul_measure hc).ae_eq
    (AEEqFun.coeFn_compQuasiMeasurePreserving F.1 (qmp_id_smul (μ := μ) c)).symm

/-- Каноническое отображение `Lp E 2 μ → Lp E 2 (c • μ)` (тот же класс). -/
def lpSmulTo (c : ℝ≥0∞) (hc : c ≠ ∞) : Lp E 2 μ → Lp E 2 (c • μ) :=
  fun F => (memLp_lpSmulToFun (E := E) (μ := μ) c hc F).toLp _

omit [NormedSpace ℝ E] in
theorem lpSmulTo_apply_ae (c : ℝ≥0∞) (hc : c ≠ ∞) (F : Lp E 2 μ) :
    (lpSmulTo (E := E) (μ := μ) c hc F : α → E) =ᵐ[c • μ] (F : α → E) := by
  rw [lpSmulTo]
  filter_upwards [MemLp.coeFn_toLp (memLp_lpSmulToFun (E := E) (μ := μ) c hc F),
    AEEqFun.coeFn_compQuasiMeasurePreserving F.1 (qmp_id_smul (μ := μ) c)] with x h1 h2
  rw [h1, h2]
  simp

omit [NormedSpace ℝ E] in
private theorem memLp_lpSmulFromFun (c : ℝ≥0∞) (hc0 : c ≠ 0) (hc : c ≠ ∞)
    (F : Lp E 2 (c • μ)) :
    MemLp ((F.1.compQuasiMeasurePreserving id (qmp_id_smul_of_ne_zero (μ := μ) c hc0) :
      α →ₘ[μ] E) : α → E) 2 μ :=
  (show MemLp (F : α → E) 2 μ from by
    have h0 : MemLp (F : α → E) 2 (c⁻¹ • (c • μ)) :=
      (show MemLp (F : α → E) 2 (c • μ) from F.2).smul_measure (ENNReal.inv_ne_top.mpr hc0)
    rwa [smul_smul, ENNReal.inv_mul_cancel hc0 hc, one_smul] at h0).ae_eq
    (AEEqFun.coeFn_compQuasiMeasurePreserving F.1
      (qmp_id_smul_of_ne_zero (μ := μ) c hc0)).symm

/-- Каноническое отображение `Lp E 2 (c • μ) → Lp E 2 μ` (тот же класс). -/
def lpSmulFrom (c : ℝ≥0∞) (hc0 : c ≠ 0) (hc : c ≠ ∞) : Lp E 2 (c • μ) → Lp E 2 μ :=
  fun F => (memLp_lpSmulFromFun (E := E) (μ := μ) c hc0 hc F).toLp _

omit [NormedSpace ℝ E] in
theorem lpSmulFrom_apply_ae (c : ℝ≥0∞) (hc0 : c ≠ 0) (hc : c ≠ ∞)
    (F : Lp E 2 (c • μ)) :
    (lpSmulFrom (E := E) (μ := μ) c hc0 hc F : α → E) =ᵐ[μ] (F : α → E) := by
  rw [lpSmulFrom]
  filter_upwards [MemLp.coeFn_toLp (memLp_lpSmulFromFun (E := E) (μ := μ) c hc0 hc F),
    AEEqFun.coeFn_compQuasiMeasurePreserving F.1
      (qmp_id_smul_of_ne_zero (μ := μ) c hc0)] with x h1 h2
  rw [h1, h2]
  simp

omit [NormedSpace ℝ E] in
theorem lpSmulFrom_lpSmulTo (c : ℝ≥0∞) (hc0 : c ≠ 0) (hc : c ≠ ∞) (F : Lp E 2 μ) :
    lpSmulFrom (E := E) (μ := μ) c hc0 hc (lpSmulTo (E := E) (μ := μ) c hc F) = F := by
  apply Lp.ext
  filter_upwards [lpSmulFrom_apply_ae c hc0 hc (lpSmulTo c hc F),
    (Measure.ae_ennreal_smul_measure_iff (μ := μ) hc0).mp (lpSmulTo_apply_ae c hc F)]
    with x hx1 hx2
  rw [hx1, hx2]

omit [NormedSpace ℝ E] in
theorem lpSmulTo_lpSmulFrom (c : ℝ≥0∞) (hc0 : c ≠ 0) (hc : c ≠ ∞)
    (F : Lp E 2 (c • μ)) :
    lpSmulTo (E := E) (μ := μ) c hc (lpSmulFrom (E := E) (μ := μ) c hc0 hc F) = F := by
  apply Lp.ext
  filter_upwards [lpSmulTo_apply_ae c hc (lpSmulFrom c hc0 hc F),
    Measure.ae_smul_measure (lpSmulFrom_apply_ae c hc0 hc F) c] with x hx1 hx2
  rw [hx1, hx2]

omit [NormedSpace ℝ E] in
theorem lpSmulTo_add (c : ℝ≥0∞) (hc : c ≠ ∞) (F G : Lp E 2 μ) :
    lpSmulTo (E := E) (μ := μ) c hc (F + G) =
      lpSmulTo (E := E) (μ := μ) c hc F + lpSmulTo (E := E) (μ := μ) c hc G := by
  apply Lp.ext
  filter_upwards [lpSmulTo_apply_ae c hc (F + G), Measure.ae_smul_measure (Lp.coeFn_add F G) c,
    Lp.coeFn_add (lpSmulTo c hc F) (lpSmulTo c hc G),
    lpSmulTo_apply_ae c hc F, lpSmulTo_apply_ae c hc G] with x h0 hFG h1 h2 h3
  rw [h0, h1, hFG]
  simp only [Pi.add_apply, h2, h3]

theorem lpSmulTo_smul (c : ℝ≥0∞) (hc : c ≠ ∞) (a : ℝ) (F : Lp E 2 μ) :
    lpSmulTo (E := E) (μ := μ) c hc (a • F) =
      a • lpSmulTo (E := E) (μ := μ) c hc F := by
  apply Lp.ext
  filter_upwards [lpSmulTo_apply_ae c hc (a • F), Measure.ae_smul_measure (Lp.coeFn_smul a F) c,
    Lp.coeFn_smul a (lpSmulTo c hc F), lpSmulTo_apply_ae c hc F] with x h0 h1 h2 h3
  rw [h0, h2]
  simp only [Pi.smul_apply, h3]
  rw [h1]
  simp only [Pi.smul_apply]

omit [NormedSpace ℝ E] in
theorem lpSmulFrom_add (c : ℝ≥0∞) (hc0 : c ≠ 0) (hc : c ≠ ∞)
    (F G : Lp E 2 (c • μ)) :
    lpSmulFrom (E := E) (μ := μ) c hc0 hc (F + G) =
      lpSmulFrom (E := E) (μ := μ) c hc0 hc F + lpSmulFrom (E := E) (μ := μ) c hc0 hc G := by
  apply Lp.ext
  filter_upwards [lpSmulFrom_apply_ae c hc0 hc (F + G),
    (Measure.ae_ennreal_smul_measure_iff (μ := μ) hc0).mp (Lp.coeFn_add F G),
    Lp.coeFn_add (lpSmulFrom c hc0 hc F) (lpSmulFrom c hc0 hc G),
    lpSmulFrom_apply_ae c hc0 hc F, lpSmulFrom_apply_ae c hc0 hc G] with x h0 hFG h1 h2 h3
  rw [h0, h1, hFG]
  simp only [Pi.add_apply, h2, h3]

theorem lpSmulFrom_smul (c : ℝ≥0∞) (hc0 : c ≠ 0) (hc : c ≠ ∞) (a : ℝ)
    (F : Lp E 2 (c • μ)) :
    lpSmulFrom (E := E) (μ := μ) c hc0 hc (a • F) =
      a • lpSmulFrom (E := E) (μ := μ) c hc0 hc F := by
  apply Lp.ext
  filter_upwards [lpSmulFrom_apply_ae c hc0 hc (a • F),
    (Measure.ae_ennreal_smul_measure_iff (μ := μ) hc0).mp (Lp.coeFn_smul a F),
    Lp.coeFn_smul a (lpSmulFrom c hc0 hc F), lpSmulFrom_apply_ae c hc0 hc F]
    with x h0 h1 h2 h3
  rw [h0, h2]
  simp only [Pi.smul_apply, h3]
  rw [h1]
  simp only [Pi.smul_apply]

-- ============================================================================
-- L2b-мост: Lp при гомотетии области
-- ============================================================================

section Rescale

theorem measurePreserving_rescale (s : ℝ) (_hs : 0 < s) (Ω : Set X) :
    MeasurePreserving (fun x : X => s • x) (volume.restrict Ω)
      (Measure.map (fun x : X => s • x) (volume.restrict Ω)) :=
  (measurable_const_smul s).measurePreserving _

theorem measurePreserving_rescale_symm (s : ℝ) (hs : 0 < s) (Ω : Set X) :
    MeasurePreserving (fun x : X => s⁻¹ • x)
      (Measure.map (fun x : X => s • x) (volume.restrict Ω)) (volume.restrict Ω) := by
  have h : Measure.map (fun x : X => s⁻¹ • x)
      (Measure.map (fun x : X => s • x) (volume.restrict Ω)) = volume.restrict Ω := by
    rw [Measure.map_map (measurable_const_smul s⁻¹) (measurable_const_smul s)]
    have hfun : (fun x : X => s⁻¹ • x) ∘ (fun x : X => s • x) = id := by
      funext x
      simp [smul_smul, inv_mul_cancel₀ hs.ne']
    rw [hfun, Measure.map_id]
  exact ⟨measurable_const_smul s⁻¹, h⟩

/-- `Lp(restrict (s•Ω)) → Lp(restrict Ω)` через `x ↦ s • x`. -/
def lpCompTo (s : ℝ) (hs : 0 < s) (Ω : Set X) :
    Lp V 2 (Measure.map (fun x : X => s • x) (volume.restrict Ω)) →+
      Lp V 2 (volume.restrict Ω) :=
  Lp.compMeasurePreserving (fun x : X => s • x) (measurePreserving_rescale s hs Ω)

/-- `Lp(restrict Ω) → Lp(restrict (s•Ω))` через `x ↦ s⁻¹ • x`. -/
def lpCompFrom (s : ℝ) (hs : 0 < s) (Ω : Set X) :
    Lp V 2 (volume.restrict Ω) →+
      Lp V 2 (Measure.map (fun x : X => s • x) (volume.restrict Ω)) :=
  Lp.compMeasurePreserving (fun x : X => s⁻¹ • x) (measurePreserving_rescale_symm s hs Ω)

theorem lpCompTo_apply_ae (s : ℝ) (hs : 0 < s) (Ω : Set X)
    (F : Lp V 2 (Measure.map (fun x : X => s • x) (volume.restrict Ω))) :
    (lpCompTo s hs Ω F : X → V) =ᵐ[volume.restrict Ω] F ∘ (fun x : X => s • x) :=
  Lp.coeFn_compMeasurePreserving F (measurePreserving_rescale s hs Ω)

theorem lpCompFrom_apply_ae (s : ℝ) (hs : 0 < s) (Ω : Set X)
    (F : Lp V 2 (volume.restrict Ω)) :
    (lpCompFrom s hs Ω F : X → V) =ᵐ[Measure.map (fun x : X => s • x) (volume.restrict Ω)]
      F ∘ (fun x : X => s⁻¹ • x) :=
  Lp.coeFn_compMeasurePreserving F (measurePreserving_rescale_symm s hs Ω)

theorem lpCompTo_lpCompFrom (s : ℝ) (hs : 0 < s) (Ω : Set X)
    (F : Lp V 2 (volume.restrict Ω)) :
    lpCompTo s hs Ω (lpCompFrom s hs Ω F) = F := by
  apply Lp.ext
  filter_upwards [
    lpCompTo_apply_ae s hs Ω (lpCompFrom s hs Ω F),
    (measurePreserving_rescale s hs Ω).quasiMeasurePreserving.ae_eq_comp
      (lpCompFrom_apply_ae s hs Ω F)] with x h1 h2
  rw [h1, h2]
  simp [smul_smul, hs.ne']

theorem lpCompFrom_lpCompTo (s : ℝ) (hs : 0 < s) (Ω : Set X)
    (F : Lp V 2 (Measure.map (fun x : X => s • x) (volume.restrict Ω))) :
    lpCompFrom s hs Ω (lpCompTo s hs Ω F) = F := by
  apply Lp.ext
  filter_upwards [
    lpCompFrom_apply_ae s hs Ω (lpCompTo s hs Ω F),
    (measurePreserving_rescale_symm s hs Ω).quasiMeasurePreserving.ae_eq_comp
      (lpCompTo_apply_ae s hs Ω F)] with x h1 h2
  rw [h1, h2]
  simp [smul_smul, hs.ne']

/-- Масштаб меры: `c s = |s³|` (обратная к коэффициенту из `map_rescale_volume`). -/
def rescaleScale (s : ℝ) : ℝ≥0∞ := (ENNReal.ofReal |(s ^ Module.finrank ℝ X)⁻¹|)⁻¹

theorem rescaleScale_ne_zero (s : ℝ) (_hs : 0 < s) : rescaleScale s ≠ 0 := by
  rw [rescaleScale]
  exact ENNReal.inv_ne_zero.mpr (ENNReal.ofReal_ne_top)

theorem rescaleScale_ne_top (s : ℝ) (hs : 0 < s) : rescaleScale s ≠ ∞ := by
  rw [rescaleScale]
  exact ENNReal.inv_ne_top.mpr (ne_of_gt (ENNReal.ofReal_pos.mpr
    (abs_pos.mpr (inv_ne_zero (pow_ne_zero _ hs.ne')))))

/-- `Lp(Ω) → Lp(s•Ω)` на явной мере `c s • (s•·)_* (volume.restrict Ω)`. -/
def lpRescaleAux (s : ℝ) (hs : 0 < s) (Ω : Set X) :
    Lp V 2 (volume.restrict Ω) ≃
      Lp V 2 (rescaleScale s • Measure.map (fun x : X => s • x) (volume.restrict Ω)) where
  toFun F := lpSmulTo (rescaleScale s) (rescaleScale_ne_top s hs) (lpCompFrom s hs Ω F)
  invFun F := lpCompTo s hs Ω (lpSmulFrom (rescaleScale s) (rescaleScale_ne_zero s hs)
    (rescaleScale_ne_top s hs) F)
  left_inv F := by
    dsimp only
    rw [lpSmulFrom_lpSmulTo, lpCompTo_lpCompFrom]
  right_inv F := by
    dsimp only
    rw [lpCompFrom_lpCompTo, lpSmulTo_lpSmulFrom]

theorem lpRescaleAux_apply_ae (s : ℝ) (hs : 0 < s) (Ω : Set X)
    (F : Lp V 2 (volume.restrict Ω)) :
    (lpRescaleAux s hs Ω F : X → V)
      =ᵐ[rescaleScale s • Measure.map (fun x : X => s • x) (volume.restrict Ω)]
      rescaleFun s⁻¹ F := by
  apply EventuallyEq.trans (lpSmulTo_apply_ae (rescaleScale s) (rescaleScale_ne_top s hs) (lpCompFrom s hs Ω F))
  exact Measure.ae_smul_measure (lpCompFrom_apply_ae s hs Ω F) _

/-- Перенос `Lp` через равенство мер. -/
def lpCast {E : Type*} [NormedAddCommGroup E] {α : Type*} [MeasurableSpace α]
    {μ ν : Measure α} (h : μ = ν) : Lp E 2 μ ≃ Lp E 2 ν where
  toFun F := h ▸ F
  invFun F := h.symm ▸ F
  left_inv F := by cases h; rfl
  right_inv F := by cases h; rfl

theorem lpCast_apply_ae {E : Type*} [NormedAddCommGroup E] {α : Type*} [MeasurableSpace α]
    {μ ν : Measure α} (h : μ = ν) (F : Lp E 2 μ) :
    (lpCast h F : α → E) =ᵐ[ν] (F : α → E) := by
  cases h
  rfl

end Rescale

theorem lpRescaleEquiv_apply_ae (s : ℝ) (hs : 0 < s) (Ω : Set X) (hΩ : MeasurableSet Ω)
    (F : Lp V 2 (volume.restrict Ω)) :
    (lpCast (μ := rescaleScale s • Measure.map (fun x : X => s • x) (volume.restrict Ω))
        (ν := volume.restrict (rescaleSet s Ω))
        (volume_restrict_rescaleSet hs Ω hΩ).symm (lpRescaleAux s hs Ω F) : X → V)
      =ᵐ[volume.restrict (rescaleSet s Ω)] rescaleFun s⁻¹ F := by
  have h := lpCast_apply_ae (μ := rescaleScale s • Measure.map (fun x : X => s • x)
      (volume.restrict Ω)) (ν := volume.restrict (rescaleSet s Ω))
      (volume_restrict_rescaleSet hs Ω hΩ).symm (lpRescaleAux s hs Ω F)
  exact h.trans ((volume_restrict_rescaleSet hs Ω hΩ).symm ▸ lpRescaleAux_apply_ae s hs Ω F)

def lpRescaleEquiv (s : ℝ) (hs : 0 < s) (Ω : Set X) (hΩ : MeasurableSet Ω) :
    Lp V 2 (volume.restrict Ω) ≃ Lp V 2 (volume.restrict (rescaleSet s Ω)) :=
  (lpRescaleAux s hs Ω).trans (lpCast (volume_restrict_rescaleSet hs Ω hΩ).symm)

/-- Умножение на ненулевой скаляр как эквивалентность `Lp`. -/
def lpSmulEquiv {α : Type*} [MeasurableSpace α] {μ : Measure α} (s : ℝ) (hs : s ≠ 0) :
    Lp V 2 μ ≃ Lp V 2 μ where
  toFun F := s • F
  invFun F := s⁻¹ • F
  left_inv F := by
    change s⁻¹ • (s • F) = F
    rw [smul_smul, inv_mul_cancel₀ hs, one_smul]
  right_inv F := by
    change s • (s⁻¹ • F) = F
    rw [smul_smul, mul_inv_cancel₀ hs, one_smul]

theorem lpRescaleEquiv_apply_ae' (s : ℝ) (hs : 0 < s) (Ω : Set X) (hΩ : MeasurableSet Ω)
    (F : Lp V 2 (volume.restrict Ω)) :
    (lpRescaleEquiv s hs Ω hΩ F : X → V)
      =ᵐ[volume.restrict (rescaleSet s Ω)] rescaleFun s⁻¹ F := by
  rw [lpRescaleEquiv, Equiv.trans_apply]
  exact lpRescaleEquiv_apply_ae s hs Ω hΩ F

/-- Эквивалентность второго компонента `Ambient`: производные переносятся
с дополнительным множителем `s⁻¹`. -/
def lpDerivEquiv (s : ℝ) (hs : 0 < s) (Ω : Set X) (hΩ : MeasurableSet Ω) :
    Lp V 2 (volume.restrict Ω) ≃ Lp V 2 (volume.restrict (rescaleSet s Ω)) :=
  (lpSmulEquiv (s⁻¹) (inv_ne_zero hs.ne')).trans (lpRescaleEquiv s hs Ω hΩ)

/-- Эквивалентность `Ambient Ω ≃ Ambient (s•Ω)`. -/
def ambientRescaleEquiv (s : ℝ) (hs : 0 < s) (Ω : Set X) (hΩ : MeasurableSet Ω) :
    Ambient Ω ≃ Ambient (rescaleSet s Ω) :=
  (lpRescaleEquiv s hs Ω hΩ).prodCongr
    (Equiv.piCongrRight fun _ : Fin 3 => lpDerivEquiv s hs Ω hΩ)

theorem ambientRescaleEquiv_fst (s : ℝ) (hs : 0 < s) (Ω : Set X) (hΩ : MeasurableSet Ω)
    (j : Ambient Ω) :
    (ambientRescaleEquiv s hs Ω hΩ j).1 = lpRescaleEquiv s hs Ω hΩ j.1 := rfl

theorem ambientRescaleEquiv_snd (s : ℝ) (hs : 0 < s) (Ω : Set X) (hΩ : MeasurableSet Ω)
    (j : Ambient Ω) (i : Fin 3) :
    (ambientRescaleEquiv s hs Ω hΩ j).2 i = lpDerivEquiv s hs Ω hΩ (j.2 i) := rfl

/-- Производная растянутого поля: `∂ᵢ(f ∘ (s⁻¹•·)) = s⁻¹ • (∂ᵢf) ∘ (s⁻¹•·)`. -/
theorem coordDeriv_rescaleFun (s : ℝ) {f : X → V} (hf : Differentiable ℝ f) (i : Fin 3) :
    coordDeriv (rescaleFun s f) i =
      rescaleFun s (fun y => s • coordDeriv f i y) := by
  funext x
  have h1 : DifferentiableAt ℝ (fun x : X => s • x) x :=
    (differentiable_id.const_smul s).differentiableAt
  have h2 : DifferentiableAt ℝ f (s • x) := hf.differentiableAt
  change (fderiv ℝ (f ∘ fun x : X => s • x) x) (coordVector i) =
    s • (fderiv ℝ f (s • x)) (coordVector i)
  conv_lhs => rw [fderiv_comp (𝕜 := ℝ) (f := fun x : X => s • x) (g := f) (x := x) h2 h1]
  have hsm : fderiv ℝ (fun x : X => s • x) x = s • ContinuousLinearMap.id ℝ X := by
    have hfun : (fun x : X => s • x) = s • (fun x : X => x) := rfl
    rw [hfun]
    have h := fderiv_const_smul (𝕜 := ℝ) (f := fun x : X => x) (x := x) differentiableAt_id s
    rw [h]
    simp
  rw [hsm]
  simp

/-- Константа масштаба нормы `Lp` при `μ ↦ c • μ` (для `p = 2`). -/
def lpSmulConst (c : ℝ≥0∞) : ℝ := (c ^ (1 / (2 : ℝ≥0∞)).toReal).toReal

theorem norm_lpCast {E : Type*} [NormedAddCommGroup E] {α : Type*} [MeasurableSpace α]
    {μ ν : Measure α} (h : μ = ν) (F : Lp E 2 μ) :
    ‖lpCast h F‖ = ‖F‖ := by
  cases h
  rfl

omit [NormedSpace ℝ E] in
theorem norm_lpSmulTo_le (c : ℝ≥0∞) (hc : c ≠ ∞) (F : Lp E 2 μ) :
    ‖lpSmulTo (E := E) (μ := μ) c hc F‖ ≤ lpSmulConst c * ‖F‖ := by
  rw [Lp.norm_def, Lp.norm_def]
  have h1 : eLpNorm (↑↑(lpSmulTo (E := E) (μ := μ) c hc F)) 2 (c • μ)
      = eLpNorm (↑↑F) 2 (c • μ) :=
    eLpNorm_congr_ae (lpSmulTo_apply_ae c hc F)
  rw [h1]
  have h2 : eLpNorm (↑↑F) 2 (c • μ)
      = c ^ (1 / (2 : ℝ≥0∞)).toReal * eLpNorm (↑↑F) 2 μ := by
    rw [eLpNorm_smul_measure_of_ne_top (p := 2) (by norm_num) _ _
      (show AEStronglyMeasurable (↑↑F) μ from
        (show MemLp (↑↑F) 2 μ from F.2).aestronglyMeasurable)]
    rfl
  rw [h2, ENNReal.toReal_mul]
  exact le_rfl

theorem lpSmulTo_sub (c : ℝ≥0∞) (hc : c ≠ ∞) (F G : Lp E 2 μ) :
    lpSmulTo (E := E) (μ := μ) c hc (F - G) =
      lpSmulTo (E := E) (μ := μ) c hc F - lpSmulTo (E := E) (μ := μ) c hc G := by
  rw [sub_eq_add_neg, sub_eq_add_neg, lpSmulTo_add, ← neg_one_smul ℝ G, lpSmulTo_smul]
  rw [neg_one_smul]

theorem dist_lpSmulTo_le (c : ℝ≥0∞) (hc : c ≠ ∞) (F G : Lp E 2 μ) :
    dist (lpSmulTo (E := E) (μ := μ) c hc F) (lpSmulTo (E := E) (μ := μ) c hc G)
      ≤ lpSmulConst c * dist F G := by
  rw [dist_eq_norm, dist_eq_norm, ← lpSmulTo_sub]
  exact norm_lpSmulTo_le c hc (F - G)

theorem lipschitzWith_lpSmulTo (c : ℝ≥0∞) (hc : c ≠ ∞) :
    LipschitzWith ⟨lpSmulConst c, ENNReal.toReal_nonneg⟩
      (lpSmulTo (E := E) (μ := μ) c hc) := by
  refine LipschitzWith.of_dist_le_mul fun F G => ?_
  change dist (lpSmulTo c hc F) (lpSmulTo c hc G) ≤ lpSmulConst c * dist F G
  exact dist_lpSmulTo_le c hc F G

theorem continuous_lpSmulTo (c : ℝ≥0∞) (hc : c ≠ ∞) :
    Continuous (lpSmulTo (E := E) (μ := μ) c hc) :=
  (lipschitzWith_lpSmulTo c hc).continuous

theorem continuous_lpCompTo (s : ℝ) (hs : 0 < s) (Ω : Set X) :
    Continuous (lpCompTo s hs Ω) :=
  (Lp.isometry_compMeasurePreserving (measurePreserving_rescale s hs Ω)).continuous

theorem continuous_lpCompFrom (s : ℝ) (hs : 0 < s) (Ω : Set X) :
    Continuous (lpCompFrom s hs Ω) :=
  (Lp.isometry_compMeasurePreserving (measurePreserving_rescale_symm s hs Ω)).continuous

theorem continuous_lpSmulEquiv {α : Type*} [MeasurableSpace α] {μ : Measure α}
    (s : ℝ) (hs : s ≠ 0) : Continuous (lpSmulEquiv (μ := μ) s hs) := by
  change Continuous fun F : Lp V 2 μ => s • F
  exact continuous_const_smul s

theorem continuous_lpCast {E : Type*} [NormedAddCommGroup E] {α : Type*} [MeasurableSpace α]
    {μ ν : Measure α} (h : μ = ν) : Continuous (lpCast (E := E) h) := by
  cases h
  exact continuous_id

theorem continuous_lpRescaleAux (s : ℝ) (hs : 0 < s) (Ω : Set X) :
    Continuous (lpRescaleAux s hs Ω) := by
  show Continuous (fun F => lpSmulTo (rescaleScale s) (rescaleScale_ne_top s hs)
    (lpCompFrom s hs Ω F))
  exact (continuous_lpSmulTo _ _).comp (continuous_lpCompFrom s hs Ω)

theorem continuous_lpRescaleEquiv (s : ℝ) (hs : 0 < s) (Ω : Set X) (hΩ : MeasurableSet Ω) :
    Continuous (lpRescaleEquiv s hs Ω hΩ) := by
  rw [lpRescaleEquiv]
  exact (continuous_lpCast _).comp (continuous_lpRescaleAux s hs Ω)

theorem continuous_lpDerivEquiv (s : ℝ) (hs : 0 < s) (Ω : Set X) (hΩ : MeasurableSet Ω) :
    Continuous (lpDerivEquiv s hs Ω hΩ) := by
  rw [lpDerivEquiv]
  exact (continuous_lpRescaleEquiv s hs Ω hΩ).comp (continuous_lpSmulEquiv _ _)

theorem continuous_ambientRescaleEquiv (s : ℝ) (hs : 0 < s) (Ω : Set X)
    (hΩ : MeasurableSet Ω) :
    Continuous (ambientRescaleEquiv s hs Ω hΩ) := by
  have h1 : Continuous (lpRescaleEquiv s hs Ω hΩ) := continuous_lpRescaleEquiv s hs Ω hΩ
  have h2 : Continuous (lpDerivEquiv s hs Ω hΩ) := continuous_lpDerivEquiv s hs Ω hΩ
  have hfun : (ambientRescaleEquiv s hs Ω hΩ : Ambient Ω → Ambient (rescaleSet s Ω))
      = fun j => ((lpRescaleEquiv s hs Ω hΩ) j.1,
          fun i => (lpDerivEquiv s hs Ω hΩ) (j.2 i)) := rfl
  rw [hfun]
  fun_prop

/-- Композиция растяжений полей: `rescaleFun s (rescaleFun t f) = rescaleFun (t * s) f`. -/
theorem rescaleFun_comp (s t : ℝ) (f : X → V) :
    rescaleFun s (rescaleFun t f) = rescaleFun (t * s) f := by
  funext x
  simp only [rescaleFun, mul_smul]

/-- Единичное растяжение: `rescaleFun 1 f = f`. -/
theorem rescaleFun_one (f : X → V) : rescaleFun 1 f = f := by
  funext x
  simp only [rescaleFun, one_smul]

/-- `MemLp` обратного растяжения на рескейленную область: из `f ∈ L²(Ω)` следует
`f ∘ (s⁻¹•·) ∈ L²(s•Ω)`. Это полуготовый перенос для `SmoothJets`. -/
theorem memLp_rescaleFun_inv {s : ℝ} (hs : 0 < s) {Ω : Set X} (hΩ : MeasurableSet Ω)
    {f : X → V} (hf : MemLp f 2 (volume.restrict Ω)) :
    MemLp (rescaleFun s⁻¹ f) 2 (volume.restrict (rescaleSet s Ω)) := by
  have hcomp : rescaleFun s (rescaleFun s⁻¹ f) = f := by
    rw [rescaleFun_comp, inv_mul_cancel₀ hs.ne', rescaleFun_one]
  rw [memLp_rescaleSet_iff hs hΩ, hcomp]
  exact hf

/-- A.e.-равенство переносится обратным растяжением: если `F =ᵐ f` на `Ω`, то
`F ∘ (s⁻¹•·) =ᵐ f ∘ (s⁻¹•·)` на `s•Ω`. -/
theorem eventuallyEq_rescaleFun_inv {s : ℝ} (hs : 0 < s) {Ω : Set X} (hΩ : MeasurableSet Ω)
    {F f : X → V} (h : F =ᵐ[volume.restrict Ω] f) :
    rescaleFun s⁻¹ F =ᵐ[volume.restrict (rescaleSet s Ω)] rescaleFun s⁻¹ f := by
  have h1 : rescaleFun s⁻¹ F =ᵐ[Measure.map (fun x : X => s • x) (volume.restrict Ω)]
      rescaleFun s⁻¹ f :=
    (measurePreserving_rescale_symm s hs Ω).quasiMeasurePreserving.ae_eq_comp h
  set c : ℝ≥0∞ := ENNReal.ofReal |(s ^ Module.finrank ℝ X)⁻¹| with hcdef
  have hc0 : c ≠ 0 := by
    rw [hcdef]
    exact ne_of_gt (ENNReal.ofReal_pos.mpr
      (abs_pos.mpr (inv_ne_zero (pow_ne_zero _ hs.ne'))))
  have hctop : c ≠ ∞ := ENNReal.ofReal_ne_top
  rw [volume_restrict_rescaleSet hs Ω hΩ]
  exact (Measure.ae_ennreal_smul_measure_iff (μ := Measure.map (fun x : X => s • x)
    (volume.restrict Ω)) (ENNReal.inv_ne_zero.mpr hctop)).mpr h1

/-- `Lp`-перенос через `rescaleFun`: `lpRescaleEquiv (f.toLp) = (f∘s⁻¹•·).toLp`. -/
theorem lpRescaleEquiv_toLp (s : ℝ) (hs : 0 < s) (Ω : Set X) (hΩ : MeasurableSet Ω)
    {f : X → V} (hf : MemLp f 2 (volume.restrict Ω)) :
    lpRescaleEquiv s hs Ω hΩ (hf.toLp f)
      = (memLp_rescaleFun_inv hs hΩ hf).toLp (rescaleFun s⁻¹ f) := by
  have hfun : (lpRescaleEquiv s hs Ω hΩ (hf.toLp f) : X → V)
      =ᵐ[volume.restrict (rescaleSet s Ω)] rescaleFun s⁻¹ f :=
    (lpRescaleEquiv_apply_ae' s hs Ω hΩ (hf.toLp f)).trans
      (eventuallyEq_rescaleFun_inv hs hΩ (MemLp.coeFn_toLp hf))
  rw [← Lp.toLp_coeFn (lpRescaleEquiv s hs Ω hΩ (hf.toLp f))
    (lpRescaleEquiv s hs Ω hΩ (hf.toLp f)).2]
  exact MemLp.toLp_congr _ _ hfun

/-- `Lp`-перенос второй компоненты `Ambient`:
`lpDerivEquiv (∂ᵢf).toLp = ((∂ᵢf)∘s⁻¹•·).toLp` с множителем `s⁻¹`. -/
theorem lpDerivEquiv_toLp (s : ℝ) (hs : 0 < s) (Ω : Set X) (hΩ : MeasurableSet Ω)
    {f : X → V} (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω)) (i : Fin 3) :
    lpDerivEquiv s hs Ω hΩ ((hd i).toLp (coordDeriv f i))
      = (memLp_rescaleFun_inv hs hΩ ((hd i).const_smul (s⁻¹))).toLp
          (rescaleFun s⁻¹ (s⁻¹ • coordDeriv f i)) := by
  rw [show lpDerivEquiv s hs Ω hΩ ((hd i).toLp (coordDeriv f i))
      = lpRescaleEquiv s hs Ω hΩ (s⁻¹ • (hd i).toLp (coordDeriv f i)) from rfl]
  rw [show (s⁻¹ : ℝ) • (hd i).toLp (coordDeriv f i)
      = ((hd i).const_smul (s⁻¹)).toLp (s⁻¹ • coordDeriv f i) from
    (MemLp.toLp_const_smul (s⁻¹) (hd i)).symm]
  rw [lpRescaleEquiv_toLp s hs Ω hΩ ((hd i).const_smul (s⁻¹))]

/-- Перенос `SmoothJets` через рескейл (прямое направление): если струя гладкая
на `Ω`, то её рескейл гладок на `s•Ω`. -/
theorem mem_SmoothJets_rescale_mp (s : ℝ) (hs : 0 < s) (Ω : Set X) (hΩ : MeasurableSet Ω)
    {u : Ambient Ω} (hu : u ∈ SmoothJets Ω) :
    ambientRescaleEquiv s hs Ω hΩ u ∈ SmoothJets (rescaleSet s Ω) := by
  obtain ⟨f, hf, hd, hfc, h1, h2⟩ := hu
  have hmem : MemLp (rescaleFun s⁻¹ f) 2 (volume.restrict (rescaleSet s Ω)) :=
    memLp_rescaleFun_inv hs hΩ hf
  have hdmem : ∀ i, MemLp (coordDeriv (rescaleFun s⁻¹ f) i) 2
      (volume.restrict (rescaleSet s Ω)) := by
    intro i
    rw [coordDeriv_rescaleFun (s := s⁻¹) (hf := hfc.differentiable (by simp))]
    exact memLp_rescaleFun_inv hs hΩ ((hd i).const_smul (s⁻¹))
  have hfc' : ContDiff ℝ (⊤ : ℕ∞) (rescaleFun s⁻¹ f) :=
    hfc.comp (contDiff_id.const_smul (s⁻¹))
  refine ⟨rescaleFun s⁻¹ f, hmem, hdmem, hfc', ?_, ?_⟩
  · rw [ambientRescaleEquiv_fst, h1]
    exact lpRescaleEquiv_toLp s hs Ω hΩ hf
  · funext i
    rw [ambientRescaleEquiv_snd, h2]
    rw [lpDerivEquiv_toLp]
    refine MemLp.toLp_congr _ _ ?_
    rw [show coordDeriv (rescaleFun s⁻¹ f) i
        = rescaleFun s⁻¹ (fun y => s⁻¹ • coordDeriv f i y) from
      coordDeriv_rescaleFun (s := s⁻¹) (hf := hfc.differentiable (by simp)) i]
    exact EventuallyEq.rfl

/-- Третья ступень семейства весов `wAntiS`: `wAntiS3 = wAntiS 3 = wAnti3`. -/
abbrev wAntiS3 : Z3 → ℝ := wAntiS 3

/-- `C³`-гладкость весового ряда в терминах семейства `wAntiS`:
если коэффициенты суммируемы с весом `wAntiS 3`, то `evalCGOSeries c ∈ C³`. -/
theorem contDiff_three_evalCGOSeries_of_wAntiS3 {c : Z3 → ℂ}
    (hc : Summable fun n => wAntiS3 n * ‖c n‖) :
    ContDiff ℝ 3 (evalCGOSeries c) :=
  contDiff_three_evalCGOSeries_of_wAnti3 (by simpa [wAntiS3] using hc)

/-- Оценка лапласиана весового ряда в терминах `wAntiS 3`:
`‖Δ (evalCGOSeries c) x‖ ≤ ∑ wAntiS 3 n ‖c n‖`. -/
theorem norm_laplaceC_eval_le_wAntiS3 {c : Z3 → ℂ}
    (hc : Summable fun n => wAntiS3 n * ‖c n‖) (x : X) :
    ‖laplaceC (evalCGOSeries c) x‖ ≤ ∑' n, wAntiS3 n * ‖c n‖ := by
  have hc' : Summable fun n => wAnti3 n * ‖c n‖ := by simpa [wAntiS3] using hc
  have h := norm_laplaceC_eval_le hc' x
  have hts : (∑' n, wAntiS3 n * ‖c n‖) = ∑' n, wAnti3 n * ‖c n‖ :=
    tsum_congr fun n => by simp [wAntiS3]
  rw [hts]
  exact h

-- ============================================================================
-- Шаг 6: мост «веса всех порядков» → `H¹` / `WeakSolutionC`
-- ============================================================================

/-- Весовая суммируемость коэффициентов всех порядков (быстрое убывание):
`c ∈ WA s` для каждого `s`. Это минимальный естественный интерфейс для
`C^∞`-гладкости: конечного веса `WA s` хватает только на `C^s`
(`contDiff_of_WA`), а `weakSolution_of_divStress_eq_zero` требует
`ContDiff ℝ ⊤`. -/
def WAAll (c : Z3 → ℂ) : Prop := ∀ s : ℕ, WA s c

/-- Мажоранта `k`-й производной слагаемого суммируема, если `c ∈ WA s`, `k ≤ s`. -/
theorem summable_iterated_majorant_of_WA {s : ℕ} {c : Z3 → ℂ} (hc : WA s c) {k : ℕ}
    (hk : k ≤ s) : Summable fun n => ‖c n‖ * (3 * (1 + kSq n)) ^ k := by
  have hpow : ∀ n : Z3, (1 + kSq n) ^ k ≤ wAntiS s n := by
    intro n
    calc (1 + kSq n) ^ k ≤ (1 + kSq n) ^ s :=
          pow_le_pow_right₀ (one_le_one_add_kSq n) hk
      _ ≤ wAntiS s n := by
          rw [wAntiS]
          exact le_mul_of_one_le_left (pow_nonneg (by linarith [kSq_nonneg n]) _)
            (one_le_pow₀ (by norm_num))
  rw [WA] at hc
  refine Summable.of_nonneg_of_le
    (fun n => mul_nonneg (norm_nonneg _) (pow_nonneg (by linarith [kSq_nonneg n]) _))
    (fun n => ?_) (hc.mul_left (3 ^ k))
  calc ‖c n‖ * (3 * (1 + kSq n)) ^ k
      = 3 ^ k * ((1 + kSq n) ^ k * ‖c n‖) := by rw [mul_pow]; ring
    _ ≤ 3 ^ k * (wAntiS s n * ‖c n‖) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_right (hpow n) (norm_nonneg _))
          (pow_nonneg (by norm_num : (0:ℝ) ≤ 3) _)

/-- Конечный вес `s` даёт ровно `C^s`-гладкость весового ряда. -/
theorem contDiff_of_WA {s : ℕ} {c : Z3 → ℂ} (hc : WA s c) :
    ContDiff ℝ s (evalCGOSeries c) := by
  refine contDiff_evalCGOSeries_of_deriv_summable (N := (s : ℕ∞)) ?_
  intro k hk
  exact summable_iterated_majorant_of_WA hc (by exact_mod_cast hk)

/-- Веса всех порядков дают `C^∞`-гладкость весового ряда. -/
theorem contDiff_top_of_WAAll {c : Z3 → ℂ} (hc : WAAll c) :
    ContDiff ℝ (⊤ : ℕ∞) (evalCGOSeries c) := by
  refine contDiff_evalCGOSeries_of_deriv_summable (N := ⊤) ?_
  intro k _
  exact summable_iterated_majorant_of_WA (hc k) le_rfl

/-- Покоординатная `C^∞`-гладкость вектора CGO-амплитуд из весов всех порядков. -/
theorem contDiff_components_of_WAAll {ι : Type*} [Fintype ι] (u : ι → WA1)
    (hAll : ∀ k, WAAll (coeff (u k))) :
    ContDiff ℝ (⊤ : ℕ∞) (fun x k => evalCGOSeries (coeff (u k)) x) :=
  contDiff_pi.mpr fun k => contDiff_top_of_WAAll (hAll k)

/-- `H¹`-элемент из `C^∞`-поля на ограниченной области: `MemLp` поля и его
координатных производных выводятся из гладкости и ограниченности `Ω`. -/
noncomputable def h1OfContDiff (Ω : Set X) (hΩ : Domain Ω) (f : X → V)
    (hf : ContDiff ℝ (⊤ : ℕ∞) f) : H1 Ω :=
  toH1 Ω f (memLp_of_contDiff_domain hΩ hf)
    (fun i => memLp_of_contDiff_domain hΩ (contDiff_coordDeriv_of_contDiff f hf i)) hf

/-- `H¹_ℂ`-элемент из `C^∞`-комплексного векторного поля (покоординатно
действительная и мнимая части). -/
noncomputable def h1COfContDiff (Ω : Set X) (hΩ : Domain Ω) (u : X → Fin 3 → ℂ)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) : H1C Ω :=
  { re := h1OfContDiff Ω hΩ (toField Complex.reCLM u) (contDiff_toField _ _ hu)
    im := h1OfContDiff Ω hΩ (toField Complex.imCLM u) (contDiff_toField _ _ hu) }

/-- **Мост в `WeakSolutionC` (минимальный интерфейс).** Для `C^∞`-поля `u` с
`divStress = 0` на `Ω` обе вещественные компоненты являются слабыми решениями.
Это ровно то, что даёт `weakSolution_of_divStress_eq_zero`; `MemLp`-гипотезы
сняты из гладкости и ограниченности области. -/
theorem weakSolutionC_of_contDiff_divStress_zero
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ) (hKG : Admissible Ω K0 G0)
    (u : X → Fin 3 → ℂ) (hu : ContDiff ℝ (⊤ : ℕ∞) u)
    (hdiv : ∀ x ∈ Ω,
      divStress (lamFromBulk K0 G0) G0 (toField Complex.reCLM u) x = 0 ∧
      divStress (lamFromBulk K0 G0) G0 (toField Complex.imCLM u) x = 0) :
    WeakSolutionC Ω K0 G0 (h1COfContDiff Ω hΩ u hu) := by
  constructor
  · exact weakSolution_of_divStress_eq_zero Ω hΩ K0 G0 hKG _
      (contDiff_toField _ _ hu) (memLp_of_contDiff_domain hΩ (contDiff_toField _ _ hu))
      (fun i => memLp_of_contDiff_domain hΩ
        (contDiff_coordDeriv_of_contDiff _ (contDiff_toField _ _ hu) i))
      (fun x hx => (hdiv x hx).1)
  · exact weakSolution_of_divStress_eq_zero Ω hΩ K0 G0 hKG _
      (contDiff_toField _ _ hu) (memLp_of_contDiff_domain hΩ (contDiff_toField _ _ hu))
      (fun i => memLp_of_contDiff_domain hΩ
        (contDiff_coordDeriv_of_contDiff _ (contDiff_toField _ _ hu) i))
      (fun x hx => (hdiv x hx).2)

/-- **Сводный мост `WA4 → WeakSolutionC`.** Все четыре компоненты потенциальной
амплитуды `(v, φ)` лежат в весовых пространствах всех порядков; тогда векторная
часть `v = (u₀, u₁, u₂)` (первые три компоненты, как в `vecOfPot`) даёт
`C^∞`-поле и принадлежит `H¹_ℂ`, а при `divStress = 0` для его действительной и
мнимой частей --- является `WeakSolutionC`. Четвёртая компонента `φ` входит в
потенциальное тождество, которое остаётся содержательной гипотезой `hdiv`. -/
theorem weakSolutionC_of_WA4All_divStress_zero
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ) (hKG : Admissible Ω K0 G0)
    (u : Fin 4 → WA1) (hAll : ∀ k, WAAll (coeff (u k)))
    (hdiv : ∀ x ∈ Ω,
      divStress (lamFromBulk K0 G0) G0
          (toField Complex.reCLM (fun x (k : Fin 3) => evalCGOSeries (coeff (u k.castSucc)) x)) x
        = 0 ∧
      divStress (lamFromBulk K0 G0) G0
          (toField Complex.imCLM (fun x (k : Fin 3) => evalCGOSeries (coeff (u k.castSucc)) x)) x
        = 0) :
    WeakSolutionC Ω K0 G0
      (h1COfContDiff Ω hΩ (fun x (k : Fin 3) => evalCGOSeries (coeff (u k.castSucc)) x)
        (contDiff_pi.mpr fun k => contDiff_top_of_WAAll (hAll k.castSucc))) :=
  weakSolutionC_of_contDiff_divStress_zero Ω hΩ K0 G0 hKG _ _ hdiv

end

end Tev.L01.Continuum.Calderon