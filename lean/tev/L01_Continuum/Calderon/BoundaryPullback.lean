import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.BoundaryAsymptotics

/-!
# Фаза C.3, шаг 2C: оттягивание граничного интеграла на карту

Здесь граничный интеграл по `Ω` переносится в координаты карты
`e : OpenPartialHomeomorph X X` из определения `SmoothBoundary`.

* `chartCylinder x₀ e δ ε₀` — координатный цилиндр около `e x₀`;
* `exists_chart_cylinder` — существование карты и радиуса, на котором
  `e.symm` гладка, а знак первой координаты отвечает за принадлежность `Ω`;
* `boundary_pullback_integral_eq` — замена переменной `x = e.symm y`;
* `boundary_pullback_localization` — повторный предел нормированного
  интеграла, дающий значение подынтегральной функции в `x₀`.

Для `boundary_pullback_localization` непрерывность и ограниченность
подынтегральной функции `pullbackF` приняты как гипотезы: `e.symm` как
частичный гомеоморфизм непрерывен лишь на `e.target`, поэтому глобальная
непрерывность `pullbackF` на `ℝ × (Fin 2 → ℝ)` требует отдельной работы
(срезки с компактным носителем в `e.target`).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

set_option linter.style.setOption false
set_option linter.flexible false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology

/-- Координатный цилиндр около `e x₀`: первая координата в `(-δ, δ)`,
две касательные — в `ε₀`-окрестности координат `e x₀`. -/
def chartCylinder (x₀ : X) (e : OpenPartialHomeomorph X X) (δ ε₀ : ℝ) : Set X :=
  {y : X | |y 0| < δ ∧ |y 1 - (e x₀) 1| < ε₀ ∧ |y 2 - (e x₀) 2| < ε₀}

/-- Определитель непрерывного линейного оператора `X → X` (через его
линейную часть). -/
def detCLM (f : X →L[ℝ] X) : ℝ := LinearMap.det f.toLinearMap

/-- **Шаг 2C, п.1.** Для области `Ω` с гладкой границей и точки `x₀` на границе
существует карта `e` и радиусы `δ, ε₀ > 0`, такие что координатный цилиндр
лежит в `e.target`, `e.symm` гладка на нём, положительность первой координаты
влечёт принадлежность `Ω`, а якобиан `e.symm` в `e x₀` невырожден. -/
theorem exists_chart_cylinder (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (hx₀ : x₀ ∈ frontier Ω) :
    ∃ (e : OpenPartialHomeomorph X X) (δ ε₀ : ℝ),
      0 < δ ∧ 0 < ε₀ ∧
      e x₀ ∈ e.target ∧ (e x₀) 0 = 0 ∧
      ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀) ∧
      chartCylinder x₀ e δ ε₀ ⊆ e.target ∧
      (∀ y ∈ chartCylinder x₀ e δ ε₀, 0 < y 0 → e.symm y ∈ Ω) ∧
      |detCLM (fderiv ℝ e.symm (e x₀))| ≠ 0 := by
  obtain ⟨e, hx₀src, he, hesymm, he0, hsign⟩ := hΩ.2.2.2 x₀ hx₀
  have ha : e x₀ ∈ e.target := e.map_source hx₀src
  obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp e.open_target (e x₀) ha
  have hsub : chartCylinder x₀ e (r / 2) (r / 2) ⊆ e.target := by
    intro y hy
    apply hball
    rw [Metric.mem_ball]
    obtain ⟨h0, h1, h2⟩ := hy
    have h0' : |y 0 - (e x₀) 0| < r / 2 := by rw [he0]; simpa using h0
    have hcoord : ∀ i : Fin 3, ‖(y - e x₀) i‖ < r / 2 := by
      intro i
      fin_cases i
      · simpa [PiLp.sub_apply, Real.norm_eq_abs] using h0'
      · simpa [PiLp.sub_apply, Real.norm_eq_abs] using h1
      · simpa [PiLp.sub_apply, Real.norm_eq_abs] using h2
    have hcoord_sq : ∀ i : Fin 3, ‖(y - e x₀) i‖ ^ 2 < (r / 2) ^ 2 := by
      intro i
      have h := hcoord i
      nlinarith [h, norm_nonneg ((y - e x₀) i), hr]
    have hsum_lt : ∑ i : Fin 3, ‖(y - e x₀) i‖ ^ 2 < r ^ 2 := by
      have hsum : ∑ i : Fin 3, ‖(y - e x₀) i‖ ^ 2 <
          ∑ _ : Fin 3, (r / 2) ^ 2 :=
        Finset.sum_lt_sum (fun i _ => (hcoord_sq i).le)
          ⟨0, Finset.mem_univ _, hcoord_sq 0⟩
      have hthree : ∑ _ : Fin 3, (r / 2) ^ 2 = 3 * (r / 2) ^ 2 := by
        simp
      rw [hthree] at hsum
      nlinarith [hsum, hr]
    have hnorm_lt : ‖y - e x₀‖ < r := by
      have hsq : ‖y - e x₀‖ ^ 2 = ∑ i : Fin 3, ‖(y - e x₀) i‖ ^ 2 :=
        PiLp.norm_sq_eq_of_L2 (fun _ : Fin 3 => ℝ) (y - e x₀)
      have hn : 0 ≤ ‖y - e x₀‖ := norm_nonneg _
      nlinarith [hsq, hsum_lt, hn, hr]
    simpa [dist_eq_norm] using hnorm_lt
  refine ⟨e, r / 2, r / 2, by positivity, by positivity, ha, he0, ?_, hsub, ?_, ?_⟩
  · exact hesymm.mono hsub
  · intro y hy hy0
    have hyt : y ∈ e.target := hsub hy
    have hys : e.symm y ∈ e.source := e.map_target hyt
    have hs := hsign (e.symm y) hys
    rw [e.right_inv hyt] at hs
    exact hs.mpr hy0
  · have hdiffsym : DifferentiableAt ℝ e x₀ :=
      (he.contDiffAt (e.open_source.mem_nhds hx₀src)).differentiableAt (by simp)
    have hdiffe : DifferentiableAt ℝ e.symm (e x₀) :=
      (hesymm.contDiffAt (e.open_target.mem_nhds ha)).differentiableAt (by simp)
    have hevent : (e.symm ∘ e) =ᶠ[𝓝 x₀] id := by
      filter_upwards [e.open_source.mem_nhds hx₀src] with y hy
      exact e.left_inv hy
    have hcomp : fderiv ℝ (e.symm ∘ e) x₀ =
        (fderiv ℝ e.symm (e x₀)).comp (fderiv ℝ e x₀) :=
      (hdiffe.hasFDerivAt.comp x₀ hdiffsym.hasFDerivAt).fderiv
    have hcomp' : (fderiv ℝ (e.symm ∘ e) x₀).toLinearMap =
        (fderiv ℝ e.symm (e x₀)).toLinearMap.comp (fderiv ℝ e x₀).toLinearMap := by
      rw [hcomp, ContinuousLinearMap.toLinearMap_comp]
    have hid' : (fderiv ℝ (e.symm ∘ e) x₀).toLinearMap = 1 := by
      rw [hevent.fderiv_eq]
      simp
      exact Module.End.one_eq_id.symm
    have hprod : LinearMap.det (fderiv ℝ e.symm (e x₀)).toLinearMap *
        LinearMap.det (fderiv ℝ e x₀).toLinearMap = 1 := by
      have h := congrArg LinearMap.det hcomp'
      rw [hid'] at h
      simpa using h.symm
    have hne : LinearMap.det (fderiv ℝ e.symm (e x₀)).toLinearMap ≠ 0 := by
      intro hz
      rw [hz, zero_mul] at hprod
      exact zero_ne_one hprod
    exact abs_ne_zero.mpr hne

lemma continuous_coord (i : Fin 3) : Continuous (fun y : X => y i) :=
  (EuclideanSpace.proj (𝕜 := ℝ) i).continuous

lemma isOpen_chartCylinder (x₀ : X) (e : OpenPartialHomeomorph X X) (δ ε₀ : ℝ) :
    IsOpen (chartCylinder x₀ e δ ε₀) := by
  have h1 : IsOpen {y : X | |y 0| < δ} := by
    have h : {y : X | |y 0| < δ} = (fun y : X => y 0) ⁻¹' Ioo (-δ) δ := by
      ext y
      simp only [Set.mem_ofPred_eq, mem_preimage, mem_Ioo, abs_lt]
    rw [h]
    exact isOpen_Ioo.preimage (continuous_coord 0)
  have h2 : IsOpen {y : X | |y 1 - (e x₀) 1| < ε₀} := by
    have h : {y : X | |y 1 - (e x₀) 1| < ε₀} =
        (fun y : X => y 1) ⁻¹' Ioo ((e x₀) 1 - ε₀) ((e x₀) 1 + ε₀) := by
      ext y
      simp only [Set.mem_ofPred_eq, mem_preimage, mem_Ioo, abs_lt]
      constructor
      · rintro ⟨h1', h2'⟩
        exact ⟨by linarith, by linarith⟩
      · rintro ⟨h1', h2'⟩
        exact ⟨by linarith, by linarith⟩
    rw [h]
    exact isOpen_Ioo.preimage (continuous_coord 1)
  have h3 : IsOpen {y : X | |y 2 - (e x₀) 2| < ε₀} := by
    have h : {y : X | |y 2 - (e x₀) 2| < ε₀} =
        (fun y : X => y 2) ⁻¹' Ioo ((e x₀) 2 - ε₀) ((e x₀) 2 + ε₀) := by
      ext y
      simp only [Set.mem_ofPred_eq, mem_preimage, mem_Ioo, abs_lt]
      constructor
      · rintro ⟨h1', h2'⟩
        exact ⟨by linarith, by linarith⟩
      · rintro ⟨h1', h2'⟩
        exact ⟨by linarith, by linarith⟩
    rw [h]
    exact isOpen_Ioo.preimage (continuous_coord 2)
  have h : chartCylinder x₀ e δ ε₀ =
      {y : X | |y 0| < δ} ∩ {y : X | |y 1 - (e x₀) 1| < ε₀} ∩
        {y : X | |y 2 - (e x₀) 2| < ε₀} := by
    ext y
    simp only [chartCylinder, Set.mem_ofPred_eq, mem_inter_iff]
    tauto
  rw [h]
  exact (h1.inter h2).inter h3

/-- **Шаг 2C, п.2.** Замена переменной `x = e.symm y` в граничном интеграле:
интеграл по `Ω` в пересечении с образом цилиндра равен интегралу по
положительной части цилиндра с якобианом `|det (fderiv e.symm y)|`. -/
theorem boundary_pullback_integral_eq
    (Ω : Set X) {x₀ : X} (e : OpenPartialHomeomorph X X) (δ ε₀ : ℝ)
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target)
    (hesymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (hsign : ∀ y ∈ chartCylinder x₀ e δ ε₀, (e.symm y ∈ Ω ↔ 0 < y 0))
    (ρ : X → ℝ) :
    ∫ x in Ω ∩ (e.symm '' chartCylinder x₀ e δ ε₀), ρ x =
      ∫ y in chartCylinder x₀ e δ ε₀ ∩ {y : X | 0 < y 0},
        ρ (e.symm y) * |(fderiv ℝ e.symm y).det| := by
  let cyl := chartCylinder x₀ e δ ε₀
  let s := cyl ∩ {y : X | 0 < y 0}
  have hcyl_open : IsOpen cyl := isOpen_chartCylinder x₀ e δ ε₀
  have hopen : IsOpen {y : X | 0 < y 0} := by
    have h : {y : X | 0 < y 0} = (fun y : X => y 0) ⁻¹' Ioi (0 : ℝ) := by
      ext y
      rfl
    rw [h]
    exact isOpen_Ioi.preimage (continuous_coord 0)
  have hs : MeasurableSet s := (hcyl_open.inter hopen).measurableSet
  have hf' : ∀ y ∈ s, HasFDerivWithinAt e.symm (fderiv ℝ e.symm y) s y := by
    intro y hy
    have hd : DifferentiableAt ℝ e.symm y :=
      (hesymm.contDiffAt (hcyl_open.mem_nhds hy.1)).differentiableAt (by simp)
    exact hd.hasFDerivAt.hasFDerivWithinAt
  have hinj : InjOn e.symm s := by
    intro a ha b hb hab
    have ha' : a ∈ e.target := htarget ha.1
    have hb' : b ∈ e.target := htarget hb.1
    calc a = e (e.symm a) := (e.right_inv ha').symm
      _ = e (e.symm b) := by rw [hab]
      _ = b := e.right_inv hb'
  have hset : Ω ∩ (e.symm '' cyl) = e.symm '' s := by
    ext x
    constructor
    · rintro ⟨hxΩ, y, hy, rfl⟩
      exact ⟨y, ⟨hy, (hsign y hy).mp hxΩ⟩, rfl⟩
    · rintro ⟨y, ⟨hy, hy0⟩, rfl⟩
      exact ⟨(hsign y hy).mpr hy0, y, hy, rfl⟩
  have hmain := MeasureTheory.integral_image_eq_integral_abs_det_fderiv_smul
    (μ := volume) (f := e.symm) (f' := fun y => fderiv ℝ e.symm y) hs hf' hinj ρ
  rw [hset, hmain]
  apply setIntegral_congr_fun hs
  intro y hy
  simp only [smul_eq_mul, ContinuousLinearMap.det]
  exact mul_comm _ _

/-- Точка `X` с координатами `(t, a + z 0, b + z 1)`. -/
def ptX (a b : ℝ) (t : ℝ) (z : Fin 2 → ℝ) : X :=
  WithLp.toLp 2 (fun i : Fin 3 =>
    if (i : ℕ) = 0 then t else if (i : ℕ) = 1 then a + z 0 else b + z 1)

@[simp] lemma ptX_apply_zero (a b t : ℝ) (z : Fin 2 → ℝ) : (ptX a b t z) 0 = t := by
  simp [ptX]

@[simp] lemma ptX_apply_one (a b t : ℝ) (z : Fin 2 → ℝ) : (ptX a b t z) 1 = a + z 0 := by
  simp [ptX]

@[simp] lemma ptX_apply_two (a b t : ℝ) (z : Fin 2 → ℝ) : (ptX a b t z) 2 = b + z 1 := by
  simp [ptX]

lemma ptX_zero_zero {a b : ℝ} {w : X} (h0 : w 0 = 0) (h1 : w 1 = a) (h2 : w 2 = b) :
    ptX a b 0 0 = w := by
  rw [WithLp.ext_iff]
  funext i
  fin_cases i <;> simp [ptX, h0, h1, h2]

/-- Подынтегральная функция в координатах карты: `ρ` и якобиан `e.symm`,
оттянутые на `(t, z) ↦ (t, a + z 0, b + z 1)`. -/
def pullbackF (x₀ : X) (e : OpenPartialHomeomorph X X) (ρ : X → ℝ) (t : ℝ)
    (z : Fin 2 → ℝ) : ℝ :=
  ρ (e.symm (ptX ((e x₀) 1) ((e x₀) 2) t z)) *
    |(fderiv ℝ e.symm (ptX ((e x₀) 1) ((e x₀) 2) t z)).det|

lemma continuous_ptX (a b : ℝ) :
    Continuous (fun p : ℝ × (Fin 2 → ℝ) => ptX a b p.1 p.2) := by
  have hinner : Continuous (fun p : ℝ × (Fin 2 → ℝ) => fun i : Fin 3 =>
      if (i : ℕ) = 0 then p.1 else if (i : ℕ) = 1 then a + p.2 0 else b + p.2 1) := by
    apply continuous_pi
    intro i
    fin_cases i <;> simp <;> fun_prop
  have h := (PiLp.continuous_toLp (p := 2) (β := fun _ : Fin 3 => ℝ)).comp hinner
  simpa [ptX, Function.comp_def] using h

/-- **Шаг 2C, п.3.** Повторный предел (`N → ∞`, затем `ε → 0⁺`) нормированного
интеграла равен `|det (fderiv e.symm (e x₀))| * ρ x₀`.

В отличие от предыдущей версии, `hF`/`hF_bd` не предполагаются: строятся
гладкая срезка `χ` с компактным носителем в `e.target`, равная `1` на
цилиндре `chartCylinder x₀ e δ ε₀`, и `G t z := χ (ptX t z) * pullbackF t z`.
Тогда `G` непрерывна и ограничена, а на окне интегрирования `G = pullbackF`.

Локальные гипотезы: `closure (chartCylinder x₀ e (2δ) (2ε₀)) ⊆ e.target`,
`ContDiffOn ℝ ⊤ e.symm e.target`, `ContinuousOn ρ e.source`. -/
theorem boundary_pullback_localization
    (Ω : Set X) (_hΩ : Domain Ω) {x₀ : X} (_hx₀ : x₀ ∈ frontier Ω)
    (e : OpenPartialHomeomorph X X) (hx₀src : x₀ ∈ e.source) (he0 : (e x₀) 0 = 0)
    (δ ε₀ : ℝ) (hδ : 0 < δ) (hε₀ : 0 < ε₀)
    (hclosure : closure (chartCylinder x₀ e (2 * δ) (2 * ε₀)) ⊆ e.target)
    (hesymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm e.target)
    (ρ : X → ℝ) (hρ : ContinuousOn ρ e.source) :
    (∀ ε : ℝ, 0 < ε → ε < ε₀ → Tendsto (fun N : ℝ =>
        ∫ t in (0 : ℝ)..δ, boundaryKernel N t *
          ∫ z : Fin 2 → ℝ, tangentWindow ε z * pullbackF x₀ e ρ t z)
      atTop (nhds (∫ z : Fin 2 → ℝ,
        tangentWindow ε z * pullbackF x₀ e ρ 0 z))) ∧
    Tendsto (fun ε : ℝ =>
        ∫ z : Fin 2 → ℝ, tangentWindow ε z * pullbackF x₀ e ρ 0 z)
      (nhdsWithin 0 (Ioi 0))
      (nhds (|(fderiv ℝ e.symm (e x₀)).det| * ρ x₀)) := by
  -- 1. Гладкая срезка с носителем в `e.target`, равная `1` на `chartCylinder x₀ e δ ε₀`.
  let b0 : ContDiffBump (0 : ℝ) := ⟨δ, 2 * δ, hδ, by linarith⟩
  let b1 : ContDiffBump (0 : ℝ) := ⟨ε₀, 2 * ε₀, hε₀, by linarith⟩
  let χ : X → ℝ := fun y => b0 (y 0) * b1 (y 1 - (e x₀) 1) * b1 (y 2 - (e x₀) 2)
  have hχ_cont : ContDiff ℝ (⊤ : ℕ∞) χ := by
    have h0 : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => b0 (y 0)) :=
      b0.contDiff.comp (by fun_prop)
    have h1 : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => b1 (y 1 - (e x₀) 1)) :=
      b1.contDiff.comp (by fun_prop)
    have h2 : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => b1 (y 2 - (e x₀) 2)) :=
      b1.contDiff.comp (by fun_prop)
    exact (h0.mul h1).mul h2
  have hχ_nonneg : ∀ y, 0 ≤ χ y := fun y =>
    mul_nonneg (mul_nonneg (b0.nonneg (x := y 0)) (b1.nonneg (x := y 1 - (e x₀) 1)))
      (b1.nonneg (x := y 2 - (e x₀) 2))
  have hχ_le_one : ∀ y, χ y ≤ 1 := by
    intro y
    have h1 : b0 (y 0) * b1 (y 1 - (e x₀) 1) ≤ 1 := by
      have := mul_le_mul (b0.le_one (x := y 0)) (b1.le_one (x := y 1 - (e x₀) 1))
        (b1.nonneg (x := y 1 - (e x₀) 1)) zero_le_one
      simpa using this
    have := mul_le_mul h1 (b1.le_one (x := y 2 - (e x₀) 2))
      (b1.nonneg (x := y 2 - (e x₀) 2)) zero_le_one
    simpa [χ] using this
  have hχ_one : ∀ y ∈ chartCylinder x₀ e δ ε₀, χ y = 1 := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := hy
    have e0 : b0 (y 0) = 1 := b0.one_of_mem_closedBall (by
      rw [Metric.mem_closedBall, Real.dist_eq, sub_zero]; exact h0.le)
    have e1 : b1 (y 1 - (e x₀) 1) = 1 := b1.one_of_mem_closedBall (by
      rw [Metric.mem_closedBall, Real.dist_eq, sub_zero]; exact h1.le)
    have e2 : b1 (y 2 - (e x₀) 2) = 1 := b1.one_of_mem_closedBall (by
      rw [Metric.mem_closedBall, Real.dist_eq, sub_zero]; exact h2.le)
    simp only [χ]
    rw [e0, e1, e2]
    norm_num
  have hχ_supp : Function.support χ ⊆ chartCylinder x₀ e (2 * δ) (2 * ε₀) := by
    intro y hy
    simp only [chartCylinder, Set.mem_ofPred_eq]
    have hb0 : b0 (y 0) ≠ 0 := fun h => hy (by simp [χ, h])
    have hb1 : b1 (y 1 - (e x₀) 1) ≠ 0 := fun h => hy (by simp [χ, h])
    have hb2 : b1 (y 2 - (e x₀) 2) ≠ 0 := fun h => hy (by simp [χ, h])
    refine ⟨?_, ?_, ?_⟩
    · have h : y 0 ∈ Function.support b0 := by simpa only [Function.mem_support] using hb0
      rw [b0.support_eq] at h
      simpa [Metric.mem_ball, Real.dist_eq, sub_zero] using h
    · have h : y 1 - (e x₀) 1 ∈ Function.support b1 := by
        simpa only [Function.mem_support] using hb1
      rw [b1.support_eq] at h
      simpa [Metric.mem_ball, Real.dist_eq, sub_zero] using h
    · have h : y 2 - (e x₀) 2 ∈ Function.support b1 := by
        simpa only [Function.mem_support] using hb2
      rw [b1.support_eq] at h
      simpa [Metric.mem_ball, Real.dist_eq, sub_zero] using h
  have hχ_tsupp : tsupport χ ⊆ e.target := (closure_mono hχ_supp).trans hclosure
  have hcyl_sub : chartCylinder x₀ e (2 * δ) (2 * ε₀) ⊆
      Metric.closedBall (e x₀) (2 * δ + 4 * ε₀) := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := hy
    rw [Metric.mem_closedBall, dist_eq_norm]
    have hnorm_le : ‖y - e x₀‖ ≤ ∑ i : Fin 3, ‖(y - e x₀) i‖ := by
      rw [PiLp.norm_eq_of_L2]
      have hsq : ∑ i : Fin 3, ‖(y - e x₀) i‖ ^ 2 ≤
          (∑ i : Fin 3, ‖(y - e x₀) i‖) ^ 2 :=
        Finset.sum_sq_le_sq_sum_of_nonneg (fun i _ => norm_nonneg _)
      calc Real.sqrt (∑ i : Fin 3, ‖(y - e x₀) i‖ ^ 2)
          ≤ Real.sqrt ((∑ i : Fin 3, ‖(y - e x₀) i‖) ^ 2) := Real.sqrt_le_sqrt hsq
        _ = ∑ i : Fin 3, ‖(y - e x₀) i‖ :=
            Real.sqrt_sq (Finset.sum_nonneg (fun i _ => norm_nonneg _))
    have hcoord : ∑ i : Fin 3, ‖(y - e x₀) i‖ ≤ 2 * δ + 2 * ε₀ + 2 * ε₀ := by
      rw [Fin.sum_univ_three]
      have hb0 : ‖(y - e x₀) 0‖ ≤ 2 * δ := by
        rw [PiLp.sub_apply, Real.norm_eq_abs, he0, sub_zero]; exact h0.le
      have hb1 : ‖(y - e x₀) 1‖ ≤ 2 * ε₀ := by
        rw [PiLp.sub_apply, Real.norm_eq_abs]; exact h1.le
      have hb2 : ‖(y - e x₀) 2‖ ≤ 2 * ε₀ := by
        rw [PiLp.sub_apply, Real.norm_eq_abs]; exact h2.le
      linarith
    linarith
  have hKcomp : IsCompact (closure (chartCylinder x₀ e (2 * δ) (2 * ε₀))) :=
    (isCompact_closedBall (e x₀) (2 * δ + 4 * ε₀)).of_isClosed_subset isClosed_closure
      (closure_minimal hcyl_sub Metric.isClosed_closedBall)
  have hχ_cs : HasCompactSupport χ :=
    hKcomp.of_isClosed_subset (isClosed_tsupport χ) (closure_mono hχ_supp)
  -- 2. Непрерывность и ограниченность `pullbackF` на носителе срезки.
  have hdet_cont : ContinuousOn (fun y : X => (fderiv ℝ e.symm y).det) e.target := by
    have hfd : ContinuousOn (fun y : X => fderiv ℝ e.symm y) e.target :=
      hesymm.continuousOn_fderiv_of_isOpen e.open_target (by simp)
    have h := ContinuousLinearMap.continuous_det.comp_continuousOn hfd
    simpa [Function.comp_def] using h
  obtain ⟨C, hC⟩ := hχ_cs.exists_bound_of_continuousOn (hdet_cont.mono hχ_tsupp)
  have hCabs : ∀ y ∈ tsupport χ, |(fderiv ℝ e.symm y).det| ≤ C := fun y hy => by
    simpa [Real.norm_eq_abs] using hC y hy
  have hKimg : IsCompact (e.symm '' tsupport χ) :=
    hχ_cs.image_of_continuousOn (hesymm.continuousOn.mono hχ_tsupp)
  have hρ_on : ContinuousOn ρ (e.symm '' tsupport χ) :=
    hρ.mono (fun x hx => by
      obtain ⟨y, hy, rfl⟩ := hx
      exact e.map_target (hχ_tsupp hy))
  obtain ⟨D, hD⟩ := hKimg.exists_bound_of_continuousOn hρ_on
  have hDabs : ∀ x ∈ e.symm '' tsupport χ, |ρ x| ≤ D := fun x hx => by
    simpa [Real.norm_eq_abs] using hD x hx
  -- 3. `G = χ ∘ ptX * pullbackF`, непрерывна и ограничена.
  let Φ : ℝ × (Fin 2 → ℝ) → X := fun p => ptX ((e x₀) 1) ((e x₀) 2) p.1 p.2
  let G : ℝ → (Fin 2 → ℝ) → ℝ := fun t z =>
    χ (ptX ((e x₀) 1) ((e x₀) 2) t z) * pullbackF x₀ e ρ t z
  have hΦ : Continuous Φ := continuous_ptX _ _
  have hBcont : ∀ p ∈ Φ ⁻¹' e.target,
      ContinuousAt (fun q : ℝ × (Fin 2 → ℝ) => pullbackF x₀ e ρ q.1 q.2) p := by
    intro p hp
    have hΦp : Φ p ∈ e.target := hp
    have hsymm : ContinuousAt e.symm (Φ p) :=
      hesymm.continuousOn.continuousAt (e.open_target.mem_nhds hΦp)
    have hρc : ContinuousAt ρ (e.symm (Φ p)) :=
      hρ.continuousAt (e.open_source.mem_nhds (e.map_target hΦp))
    have hdetc : ContinuousAt (fun y => (fderiv ℝ e.symm y).det) (Φ p) :=
      hdet_cont.continuousAt (e.open_target.mem_nhds hΦp)
    have h1 : ContinuousAt (fun q => e.symm (Φ q)) p := hsymm.comp hΦ.continuousAt
    have h2 : ContinuousAt (fun q => ρ (e.symm (Φ q))) p :=
      hρc.comp (f := fun q => e.symm (Φ q)) h1
    have h3 : ContinuousAt (fun q => (fderiv ℝ e.symm (Φ q)).det) p :=
      hdetc.comp hΦ.continuousAt
    have h4 : ContinuousAt (fun q => |(fderiv ℝ e.symm (Φ q)).det|) p := h3.abs
    have h5 : ContinuousAt
        (fun q => ρ (e.symm (Φ q)) * |(fderiv ℝ e.symm (Φ q)).det|) p := h2.mul h4
    simpa only [pullbackF] using h5
  have hG_cont : Continuous (Function.uncurry G) := by
    have hA : Continuous (fun p : ℝ × (Fin 2 → ℝ) => χ (Φ p)) :=
      hχ_cont.continuous.comp hΦ
    have hfun : Function.uncurry G = fun p : ℝ × (Fin 2 → ℝ) =>
        χ (Φ p) * pullbackF x₀ e ρ p.1 p.2 := by
      funext p
      rfl
    rw [hfun, continuous_iff_continuousAt]
    intro p
    by_cases hp : p ∈ Φ ⁻¹' e.target
    · exact hA.continuousAt.mul (hBcont p hp)
    · have hzero : χ (Φ p) = 0 := by
        by_contra h
        exact hp (hχ_tsupp (subset_tsupport χ (by simpa only [Function.mem_support] using h)))
      have hsupp_cl : closure (Function.support (fun p => χ (Φ p))) ⊆ Φ ⁻¹' e.target := by
        have hsub : Function.support (fun p => χ (Φ p)) ⊆
            Φ ⁻¹' closure (chartCylinder x₀ e (2 * δ) (2 * ε₀)) := by
          intro p hp
          exact subset_closure (hχ_supp (by simpa only [Function.mem_support] using hp))
        exact (closure_minimal hsub (isClosed_closure.preimage hΦ)).trans (preimage_mono hclosure)
      have hmem : p ∈ (closure (Function.support (fun p => χ (Φ p))))ᶜ := by
        rw [mem_compl_iff]
        exact fun h => hp (hsupp_cl h)
      have hopen : IsOpen ((closure (Function.support (fun p => χ (Φ p))))ᶜ) :=
        isClosed_closure.isOpen_compl
      have hev : (fun q : ℝ × (Fin 2 → ℝ) => χ (Φ q) * pullbackF x₀ e ρ q.1 q.2)
          =ᶠ[𝓝 p] (fun _ => 0) := by
        filter_upwards [hopen.mem_nhds hmem] with q hq
        have hq0 : χ (Φ q) = 0 := by
          by_contra h
          exact hq (subset_tsupport _ (by simpa only [Function.mem_support] using h))
        rw [hq0, zero_mul]
      have h0 : χ (Φ p) * pullbackF x₀ e ρ p.1 p.2 = 0 := by
        rw [hzero, zero_mul]
      have hgoal : Tendsto (fun q : ℝ × (Fin 2 → ℝ) => χ (Φ q) * pullbackF x₀ e ρ q.1 q.2)
          (𝓝 p) (𝓝 0) := tendsto_const_nhds.congr' hev.symm
      simpa only [ContinuousAt, h0] using hgoal
  have hG_bd : ∀ t z, |G t z| ≤ |C| * |D| := by
    intro t z
    by_cases hmem : Φ (t, z) ∈ tsupport χ
    · have hdet := hCabs (Φ (t, z)) hmem
      have hρb := hDabs (e.symm (Φ (t, z))) ⟨Φ (t, z), hmem, rfl⟩
      have hχabs : |χ (Φ (t, z))| ≤ 1 := by
        rw [abs_of_nonneg (hχ_nonneg _)]; exact hχ_le_one _
      have hpb : |pullbackF x₀ e ρ t z| ≤ |C| * |D| := by
        simp only [pullbackF]
        rw [abs_mul, abs_abs]
        have h1 : |ρ (e.symm (Φ (t, z)))| ≤ |D| := hρb.trans (le_abs_self D)
        have h2 : |(fderiv ℝ e.symm (Φ (t, z))).det| ≤ |C| := hdet.trans (le_abs_self C)
        nlinarith [h1, h2, abs_nonneg (ρ (e.symm (Φ (t, z)))),
          abs_nonneg ((fderiv ℝ e.symm (Φ (t, z))).det), abs_nonneg C, abs_nonneg D]
      have hG : G t z = χ (Φ (t, z)) * pullbackF x₀ e ρ t z := rfl
      rw [hG, abs_mul]
      calc |χ (Φ (t, z))| * |pullbackF x₀ e ρ t z|
          ≤ 1 * (|C| * |D|) := mul_le_mul hχabs hpb (abs_nonneg _) zero_le_one
        _ = |C| * |D| := one_mul _
    · have hz : χ (Φ (t, z)) = 0 := by
        by_contra h
        exact hmem (subset_tsupport χ (by simpa only [Function.mem_support] using h))
      have hG : G t z = χ (Φ (t, z)) * pullbackF x₀ e ρ t z := rfl
      rw [hG, hz, zero_mul, abs_zero]
      exact mul_nonneg (abs_nonneg _) (abs_nonneg _)
  -- 4. Локализация для `G` и перенос на `pullbackF`.
  obtain ⟨hNlim, hεlim⟩ := boundary_3d_localization_iterated G δ (|C| * |D|) hδ hG_cont hG_bd
  have hG_eq : ∀ (ε t : ℝ) (z : Fin 2 → ℝ), |t| < δ → ε < ε₀ → z ∈ tangentBox ε →
      G t z = pullbackF x₀ e ρ t z := by
    intro ε t z ht hε hz
    have hpt : ptX ((e x₀) 1) ((e x₀) 2) t z ∈ chartCylinder x₀ e δ ε₀ := by
      simp only [chartCylinder, Set.mem_ofPred_eq]
      refine ⟨?_, ?_, ?_⟩
      · rw [ptX_apply_zero]; exact ht
      · rw [ptX_apply_one]
        have hzr : (e x₀) 1 + z 0 - (e x₀) 1 = z 0 := by ring
        rw [hzr]; exact hz.1.trans hε
      · rw [ptX_apply_two]
        have hzr : (e x₀) 2 + z 1 - (e x₀) 2 = z 1 := by ring
        rw [hzr]; exact hz.2.trans hε
    have hG : G t z = χ (Φ (t, z)) * pullbackF x₀ e ρ t z := rfl
    rw [hG, hχ_one _ hpt, one_mul]
  have hae_delta : ∀ᵐ t ∂volume, t ≠ δ := by
    rw [MeasureTheory.ae_iff]
    simp
  have hwin_zero : ∀ (ε : ℝ) (z : Fin 2 → ℝ), z ∉ tangentBox ε → tangentWindow ε z = 0 :=
    fun ε z hz => by
      rw [tangentWindow_eq_indicator]; exact Set.indicator_of_notMem hz _
  refine ⟨?_, ?_⟩
  · intro ε hε hεε₀
    have hinner_eq : ∀ t ∈ Ioo (0 : ℝ) δ,
        ∫ z, tangentWindow ε z * G t z =
          ∫ z, tangentWindow ε z * pullbackF x₀ e ρ t z := by
      intro t ht
      apply MeasureTheory.integral_congr_ae
      filter_upwards with z
      by_cases hz : z ∈ tangentBox ε
      · rw [hG_eq ε t z (abs_lt.mpr ⟨by linarith [ht.1], ht.2⟩) hεε₀ hz]
      · rw [hwin_zero ε z hz, zero_mul, zero_mul]
    have hIntEq : (fun N : ℝ => ∫ t in (0 : ℝ)..δ, boundaryKernel N t *
          ∫ z : Fin 2 → ℝ, tangentWindow ε z * G t z) =
        (fun N : ℝ => ∫ t in (0 : ℝ)..δ, boundaryKernel N t *
          ∫ z : Fin 2 → ℝ, tangentWindow ε z * pullbackF x₀ e ρ t z) := by
      funext N
      apply intervalIntegral.integral_congr_ae
      filter_upwards [hae_delta] with t htd ht
      rw [Set.uIoc_of_le hδ.le] at ht
      rw [hinner_eq t ⟨ht.1, lt_of_le_of_ne ht.2 htd⟩]
    have hTargetEq : (∫ z : Fin 2 → ℝ, tangentWindow ε z * G 0 z) =
        ∫ z : Fin 2 → ℝ, tangentWindow ε z * pullbackF x₀ e ρ 0 z := by
      apply MeasureTheory.integral_congr_ae
      filter_upwards with z
      by_cases hz : z ∈ tangentBox ε
      · rw [hG_eq ε 0 z (by simpa using hδ) hεε₀ hz]
      · rw [hwin_zero ε z hz, zero_mul, zero_mul]
    have hN := hNlim ε hε
    rw [hIntEq, hTargetEq] at hN
    exact hN
  · have hev : (fun ε : ℝ => ∫ z : Fin 2 → ℝ, tangentWindow ε z * G 0 z)
        =ᶠ[nhdsWithin 0 (Ioi 0)]
        (fun ε : ℝ => ∫ z : Fin 2 → ℝ, tangentWindow ε z * pullbackF x₀ e ρ 0 z) := by
      filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (Iio_mem_nhds hε₀)] with ε hε hεε₀
      apply MeasureTheory.integral_congr_ae
      filter_upwards with z
      by_cases hz : z ∈ tangentBox ε
      · rw [hG_eq ε 0 z (by simpa using hδ) hεε₀ hz]
      · rw [hwin_zero ε z hz, zero_mul, zero_mul]
    have hG00 : G 0 0 = |(fderiv ℝ e.symm (e x₀)).det| * ρ x₀ := by
      have hmem : e x₀ ∈ chartCylinder x₀ e δ ε₀ := by
        simp only [chartCylinder, Set.mem_ofPred_eq]
        exact ⟨by rw [he0]; simpa using hδ, by rw [sub_self]; exact hε₀,
          by rw [sub_self]; exact hε₀⟩
      have hpt : ptX ((e x₀) 1) ((e x₀) 2) (0 : ℝ) (0 : Fin 2 → ℝ) = e x₀ :=
        ptX_zero_zero he0 rfl rfl
      have hG : G 0 0 = χ (Φ (0, 0)) * pullbackF x₀ e ρ 0 0 := rfl
      rw [hG]
      have hΦ00 : Φ (0, 0) = e x₀ := hpt
      rw [hΦ00, hχ_one _ hmem]
      simp only [pullbackF, hpt, e.left_inv hx₀src]
      rw [one_mul]
      exact mul_comm _ _
    rw [hG00] at hεlim
    exact hεlim.congr' hev

end

end Tev.L01.Continuum.Calderon
