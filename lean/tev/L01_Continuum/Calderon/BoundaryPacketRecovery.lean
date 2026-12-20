import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.BoundaryAsymptotics
import tev.L01_Continuum.Calderon.BoundaryPullback
import tev.L01_Continuum.Calderon.BoundaryCGOAlgebra
import tev.L01_Continuum.Calderon.DirichletSolvability

/-!
# Фаза C.3, шаг 2D-1: диагональное окно и репер у границы

Модуль уточняет шаг 2C (`BoundaryPullback`), подставляя вместо независимых
пределов `N → ∞` и `ε → 0⁺` диагональное окно `ε = N ^ (-1/2)` (масштаб
Кона--Фогелиуса: толщина пограничного слоя согласована с шириной пробной
функции).

* `diagonal_halfspace_localization` — диагональный вариант
  `boundary_3d_localization_iterated`: для непрерывной ограниченной `F`
  нормированный интеграл с ядром Лапласа и сжимающимся окном
  `ε_N = N ^ (-1/2)` сходится к `F 0 0`;
* `boundary_diagonal_localization` — перенос диагонального предела на
  криволинейную границу (`pullbackF`) с пределом
  `|det (fderiv e.symm (e x₀))| * ρ x₀`;
* `exists_orthonormal_boundary_frame` — ортонормированный репер
  `(ν, τ, a)` у границы, согласованный с дифференциалом карты: нормаль
  `ν = Aᵀ e₀`, касательные `τ, a` единичны и попарно ортогональны.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.haveILetI false
set_option linter.unusedVariables false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology InnerProduct RealInnerProductSpace

/-! ## Диагональное окно `ε_N = N ^ (-1/2)` -/

/-- Сжимающееся диагональное окно стремится к нулю: `N ^ (-1/2) → 0` при
`N → +∞`. -/
lemma tendsto_rpow_neg_half_atTop :
    Tendsto (fun N : ℝ => N ^ (-1/2 : ℝ)) atTop (nhds 0) := by
  have h := tendsto_rpow_neg_atTop (y := (1 / 2 : ℝ)) (by norm_num)
  simpa [neg_div] using h

/-- Окно положительно при положительном параметре. -/
lemma rpow_neg_half_pos {N : ℝ} (hN : 0 < N) : 0 < N ^ (-1/2 : ℝ) :=
  Real.rpow_pos_of_pos hN _

/-- Интеграл постоянной по единичному касательному квадрату: площадь равна `4`. -/
lemma setIntegral_tangentBox_one_const (c : ℝ) :
    ∫ z in tangentBox 1, (c : ℝ) = 4 * c := by
  rw [setIntegral_const, smul_eq_mul]
  have hvol : volume.real (tangentBox 1) = 4 := by
    rw [measureReal_def, volume_tangentBox 1 (by norm_num),
      ENNReal.toReal_ofReal (by norm_num)]
    norm_num
  rw [hvol]

/-- Норма точки единичного квадрата не превосходит `1`. -/
lemma norm_le_one_of_mem_tangentBox_one {z : Fin 2 → ℝ} (hz : z ∈ tangentBox 1) :
    ‖z‖ ≤ 1 := by
  rw [pi_norm_le_iff_of_nonneg zero_le_one]
  intro i
  fin_cases i
  · simpa [Real.norm_eq_abs, tangentBox] using hz.1.le
  · simpa [Real.norm_eq_abs, tangentBox] using hz.2.le

/-- Единичный квадрат лежит в замкнутом шаре радиуса `1`. -/
lemma tangentBox_one_subset_closedBall :
    tangentBox 1 ⊆ Metric.closedBall (0 : Fin 2 → ℝ) 1 := by
  intro z hz
  rw [Metric.mem_closedBall, dist_zero_right]
  exact norm_le_one_of_mem_tangentBox_one hz

/-- Точный интеграл ядра Лапласа по отрезку: `∫_0^δ 2N e^{-2Nt} dt = 1 - e^{-2Nδ}`. -/
lemma integral_boundaryKernel (N δ : ℝ) :
    ∫ t in (0 : ℝ)..δ, boundaryKernel N t = 1 - Real.exp (-2 * N * δ) := by
  have hderiv : ∀ t : ℝ,
      HasDerivAt (fun t : ℝ => -Real.exp (-2 * N * t)) (boundaryKernel N t) t := by
    intro t
    have h1 : HasDerivAt (fun t : ℝ => -2 * N * t) (-2 * N) t := by
      simpa using (hasDerivAt_id t).const_mul (-2 * N)
    have h2 : HasDerivAt (fun t : ℝ => Real.exp (-2 * N * t))
        (Real.exp (-2 * N * t) * (-2 * N)) t :=
      (Real.hasDerivAt_exp _).comp t h1
    have h3 : HasDerivAt (fun t : ℝ => -Real.exp (-2 * N * t))
        (-(Real.exp (-2 * N * t) * (-2 * N))) t := h2.neg
    convert h3 using 1
    simp only [boundaryKernel]
    ring
  have hcont : Continuous (fun t : ℝ => boundaryKernel N t) := by
    simp only [boundaryKernel]
    fun_prop
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hderiv t)
    (hcont.intervalIntegrable _ _)]
  simp only [neg_mul, mul_zero, Real.exp_zero, sub_neg_eq_add]
  rw [show -(2 * N * δ) = -2 * N * δ by ring]
  ring

/-- Непрерывность ядра по `t`. -/
lemma continuous_boundaryKernel (N : ℝ) : Continuous (fun t : ℝ => boundaryKernel N t) := by
  simp only [boundaryKernel]
  fun_prop

/-- Непрерывность `z ↦ F t (ε • z)` на касательной плоскости. -/
lemma continuous_apply_smul (F : ℝ → (Fin 2 → ℝ) → ℝ)
    (hF : Continuous (Function.uncurry F)) (t ε : ℝ) :
    Continuous (fun z : Fin 2 → ℝ => F t (ε • z)) := by
  have h := hF.comp
    ((continuous_const : Continuous fun _ : Fin 2 → ℝ => t).prodMk
      ((continuous_const : Continuous fun _ : Fin 2 → ℝ => ε).smul continuous_id))
  simpa [Function.uncurry, Function.comp_def] using h

/-- Непрерывность по `t` интеграла окна от `F` (переиспользует готовую лемму
`continuous_tangentWindow_integral`). -/
lemma continuous_tangentWindow_integral' (F : ℝ → (Fin 2 → ℝ) → ℝ) (M : ℝ)
    (hF : Continuous (Function.uncurry F)) (hF_bd : ∀ t z, |F t z| ≤ M)
    (ε : ℝ) (hε : 0 < ε) :
    Continuous (fun t : ℝ => ∫ z in tangentBox 1, F t (ε • z)) := by
  have hcont : Continuous (fun t : ℝ => ∫ z : Fin 2 → ℝ, tangentWindow ε z * F t z) :=
    continuous_tangentWindow_integral F M hF hF_bd ε hε
  have hfun : (fun t : ℝ => ∫ z in tangentBox 1, F t (ε • z)) =
      fun t : ℝ => 4 * ∫ z : Fin 2 → ℝ, tangentWindow ε z * F t z := by
    funext t
    have h := integral_tangentWindow_mul ε hε (fun z => F t z)
    linarith
  rw [hfun]
  exact continuous_const.mul hcont

/-- **Шаг 2D-1, п.1.** Диагональный предел трёхмерной локализации у границы:
для непрерывной ограниченной `F` и сжимающегося окна `ε_N = N ^ (-1/2)`
```
∫_0^δ 2N e^{-2Nt} (∫_{ℝ²} window_{N^{-1/2}}(z) F t z dz) dt → F 0 0.
```
Это диагональная версия `boundary_3d_localization_iterated`. -/
theorem diagonal_halfspace_localization
    (F : ℝ → (Fin 2 → ℝ) → ℝ) (δ M : ℝ) (hδ : 0 < δ)
    (hF : Continuous (Function.uncurry F))
    (hF_bd : ∀ t z, |F t z| ≤ M) :
    Tendsto (fun N : ℝ => ∫ t in (0 : ℝ)..δ, boundaryKernel N t *
      ∫ z : Fin 2 → ℝ, tangentWindow (N ^ (-1/2 : ℝ)) z * F t z)
      atTop (nhds (F 0 0)) := by
  let ε : ℝ → ℝ := fun N => N ^ (-1/2 : ℝ)
  have hε_tendsto : Tendsto ε atTop (nhds 0) := tendsto_rpow_neg_half_atTop
  -- Равномерная непрерывность `F` на компакте `[0, δ] × замкнутый шар 1`.
  have hunif : ∀ η > 0, ∃ γ > 0, ∀ p ∈ (Set.Icc (0 : ℝ) δ) ×ˢ
      Metric.closedBall (0 : Fin 2 → ℝ) 1,
      ∀ q ∈ (Set.Icc (0 : ℝ) δ) ×ˢ Metric.closedBall (0 : Fin 2 → ℝ) 1,
      dist p q < γ → |F p.1 p.2 - F q.1 q.2| < η := by
    intro η hη
    have hK : IsCompact ((Set.Icc (0 : ℝ) δ) ×ˢ Metric.closedBall (0 : Fin 2 → ℝ) 1) :=
      isCompact_Icc.prod (isCompact_closedBall _ _)
    have huc : UniformContinuousOn (Function.uncurry F)
        ((Set.Icc (0 : ℝ) δ) ×ˢ Metric.closedBall (0 : Fin 2 → ℝ) 1) :=
      hK.uniformContinuousOn_of_continuous hF.continuousOn
    obtain ⟨γ, hγ, h⟩ := (Metric.uniformContinuousOn_iff.mp huc) η hη
    exact ⟨γ, hγ, fun p hp q hq hpq => by
      have := h p hp q hq hpq
      simpa [Function.uncurry, Real.dist_eq] using this⟩
  -- Основной член: `∫_0^δ 2N e^{-2Nt} F t 0 dt → F 0 0`.
  have hB : Tendsto (fun N : ℝ => ∫ t in (0 : ℝ)..δ,
      boundaryKernel N t * F t 0) atTop (nhds (F 0 0)) := by
    have hfcont : Continuous (fun t : ℝ => F t 0) := by
      have h := hF.comp (continuous_id.prodMk
        (continuous_const : Continuous fun _ : ℝ => (0 : Fin 2 → ℝ)))
      simpa [Function.uncurry, Function.comp_def] using h
    have hf_cont : ContinuousAt (fun t : ℝ => F t 0) 0 := hfcont.continuousAt
    have hf_meas : AEStronglyMeasurable (fun t : ℝ => F t 0)
        (volume.restrict (Ioi 0)) :=
      hfcont.aestronglyMeasurable.mono_measure Measure.restrict_le_self
    have hf_bd : ∀ x ≥ 0, |F x 0| ≤ M := fun x _ => hF_bd x 0
    have hlap := laplace_localization_Ioc δ hδ (fun t => F t 0) M hf_cont hf_meas hf_bd
    have hscale : Tendsto (fun N : ℝ => 2 * N) atTop atTop :=
      tendsto_id.const_mul_atTop (by norm_num : (0 : ℝ) < 2)
    have hcomp := hlap.comp hscale
    refine hcomp.congr' ?_
    filter_upwards with N
    have hrew : (∫ t in (0 : ℝ)..δ, boundaryKernel N t * F t 0) =
        ∫ t in (0 : ℝ)..δ, (2 * N) * (Real.exp (-(2 * N) * t) * F t 0) := by
      apply intervalIntegral.integral_congr
      intro t _
      simp only [boundaryKernel]
      ring_nf
    rw [hrew, intervalIntegral.integral_const_mul]
    simp only [Function.comp_apply]
  -- Остаток: разность стремится к нулю.
  have hR : Tendsto (fun N : ℝ =>
      (∫ t in (0 : ℝ)..δ, boundaryKernel N t *
        ∫ z : Fin 2 → ℝ, tangentWindow (ε N) z * F t z) -
      (∫ t in (0 : ℝ)..δ, boundaryKernel N t * F t 0)) atTop (nhds 0) := by
    rw [Metric.tendsto_nhds]
    intro η hη
    obtain ⟨γ, hγ, hunif'⟩ := hunif η hη
    have hγ' : 0 < min γ 1 := lt_min hγ zero_lt_one
    filter_upwards [eventually_gt_atTop (0 : ℝ),
      hε_tendsto.eventually (gt_mem_nhds hγ')] with N hN hεγ
    have hεpos : 0 < ε N := rpow_neg_half_pos hN
    have hε1 : ε N ≤ 1 := le_of_lt (lt_of_lt_of_le hεγ (min_le_right _ _))
    have hεγ'' : ε N < γ := lt_of_lt_of_le hεγ (min_le_left _ _)
    have hK_nonneg : ∀ t : ℝ, 0 ≤ boundaryKernel N t := by
      intro t
      have h2N : 0 ≤ 2 * N := by linarith
      exact mul_nonneg h2N (Real.exp_pos _).le
    have hfin : volume (tangentBox 1) ≠ ⊤ := by
      rw [volume_tangentBox 1 (by norm_num)]
      exact ENNReal.ofReal_ne_top
    haveI : IsFiniteMeasure (volume.restrict (tangentBox 1)) :=
      ⟨by rw [Measure.restrict_apply_univ]; exact lt_top_iff_ne_top.mpr hfin⟩
    -- Оценка внутреннего интеграла по квадрату.
    have hJ : ∀ t ∈ Set.Icc (0 : ℝ) δ,
        |∫ z in tangentBox 1, (F t (ε N • z) - F t 0)| ≤ 4 * η := by
      intro t ht
      have hεz_mem : ∀ z ∈ tangentBox 1,
          ε N • z ∈ Metric.closedBall (0 : Fin 2 → ℝ) 1 := by
        intro z hz
        rw [Metric.mem_closedBall, dist_zero_right, norm_smul,
          Real.norm_of_nonneg hεpos.le]
        calc ε N * ‖z‖ ≤ 1 * 1 := by
              gcongr
              exact norm_le_one_of_mem_tangentBox_one hz
          _ = 1 := one_mul _
      have hpt : ∀ z ∈ tangentBox 1, |F t (ε N • z) - F t 0| ≤ η := by
        intro z hz
        have hmem1 : (t, ε N • z) ∈ (Set.Icc (0 : ℝ) δ) ×ˢ
            Metric.closedBall (0 : Fin 2 → ℝ) 1 := ⟨ht, hεz_mem z hz⟩
        have hmem2 : (t, (0 : Fin 2 → ℝ)) ∈ (Set.Icc (0 : ℝ) δ) ×ˢ
            Metric.closedBall (0 : Fin 2 → ℝ) 1 :=
          ⟨ht, by rw [Metric.mem_closedBall, dist_zero_right]; simp⟩
        have hdist : dist (t, ε N • z) (t, (0 : Fin 2 → ℝ)) < γ := by
          rw [Prod.dist_eq]
          simp only [dist_self, max_eq_right (by positivity : 0 ≤ dist (ε N • z) 0)]
          rw [dist_zero_right, norm_smul, Real.norm_of_nonneg hεpos.le]
          calc ε N * ‖z‖ ≤ ε N * 1 := by
                gcongr
                exact norm_le_one_of_mem_tangentBox_one hz
            _ = ε N := mul_one _
            _ < γ := hεγ''
        exact le_of_lt (hunif' (t, ε N • z) hmem1 (t, 0) hmem2 hdist)
      have hcont : Continuous (fun z : Fin 2 → ℝ => F t (ε N • z) - F t 0) := by
        have h1 : Continuous (fun z : Fin 2 → ℝ => F t (ε N • z)) :=
          continuous_apply_smul F hF t (ε N)
        exact h1.sub continuous_const
      have hInt : IntegrableOn (fun z : Fin 2 → ℝ => F t (ε N • z) - F t 0)
          (tangentBox 1) :=
        (hcont.continuousOn.integrableOn_compact
          (isCompact_closedBall (0 : Fin 2 → ℝ) 1)).mono_set tangentBox_one_subset_closedBall
      calc |∫ z in tangentBox 1, (F t (ε N • z) - F t 0)|
          ≤ ∫ z in tangentBox 1, |F t (ε N • z) - F t 0| := by
              rw [← Real.norm_eq_abs]
              exact norm_integral_le_integral_norm _
        _ ≤ ∫ z in tangentBox 1, η := by
              apply setIntegral_mono_on hInt.abs (integrable_const η)
                (isOpen_tangentBox 1).measurableSet
              intro z hz
              exact hpt z hz
        _ = 4 * η := setIntegral_tangentBox_one_const η
    -- Непрерывность двух слагаемых по `t`.
    have hcont1 : Continuous (fun t : ℝ => ∫ z in tangentBox 1, F t (ε N • z)) :=
      continuous_tangentWindow_integral' F M hF hF_bd (ε N) hεpos
    have hcont2 : Continuous (fun t : ℝ => ∫ z in tangentBox 1, F t 0) := by
      have hfun : (fun t : ℝ => ∫ z in tangentBox 1, F t 0) =
          fun t => 4 * F t 0 := by
        funext t
        rw [setIntegral_tangentBox_one_const]
      rw [hfun]
      have hc : Continuous (fun t : ℝ => F t 0) := by
        have h := hF.comp (continuous_id.prodMk
          (continuous_const : Continuous fun _ : ℝ => (0 : Fin 2 → ℝ)))
        simpa [Function.uncurry, Function.comp_def] using h
      exact continuous_const.mul hc
    -- Переписывание разности через разностный интеграл.
    have hdiff : (∫ t in (0 : ℝ)..δ, boundaryKernel N t *
          ∫ z : Fin 2 → ℝ, tangentWindow (ε N) z * F t z) -
        (∫ t in (0 : ℝ)..δ, boundaryKernel N t * F t 0) =
        (1 / 4) * ∫ t in (0 : ℝ)..δ, boundaryKernel N t *
          ∫ z in tangentBox 1, (F t (ε N • z) - F t 0) := by
      have hwin : (∫ t in (0 : ℝ)..δ, boundaryKernel N t *
            ∫ z : Fin 2 → ℝ, tangentWindow (ε N) z * F t z) =
          (1 / 4) * ∫ t in (0 : ℝ)..δ, boundaryKernel N t *
            ∫ z in tangentBox 1, F t (ε N • z) := by
        rw [← intervalIntegral.integral_const_mul]
        apply intervalIntegral.integral_congr
        intro t _
        show boundaryKernel N t * (∫ z : Fin 2 → ℝ, tangentWindow (ε N) z * F t z) =
          1 / 4 * (boundaryKernel N t * ∫ z in tangentBox 1, F t (ε N • z))
        rw [integral_tangentWindow_mul (ε N) hεpos (fun z => F t z)]
        ring
      have hB_eq : (∫ t in (0 : ℝ)..δ, boundaryKernel N t * F t 0) =
          (1 / 4) * ∫ t in (0 : ℝ)..δ, boundaryKernel N t *
            ∫ z in tangentBox 1, F t 0 := by
        rw [← intervalIntegral.integral_const_mul]
        apply intervalIntegral.integral_congr
        intro t _
        show boundaryKernel N t * F t 0 =
          1 / 4 * (boundaryKernel N t * ∫ z in tangentBox 1, F t 0)
        rw [setIntegral_tangentBox_one_const]
        ring
      rw [hwin, hB_eq, ← mul_sub]
      congr 1
      rw [← intervalIntegral.integral_sub
        (f := fun t : ℝ => boundaryKernel N t * (∫ z in tangentBox 1, F t (ε N • z)))
        (g := fun t : ℝ => boundaryKernel N t * (∫ z in tangentBox 1, F t 0))
        (((continuous_boundaryKernel N).mul hcont1).intervalIntegrable 0 δ)
        (((continuous_boundaryKernel N).mul hcont2).intervalIntegrable 0 δ)]
      apply intervalIntegral.integral_congr
      intro t _
      show boundaryKernel N t * (∫ z in tangentBox 1, F t (ε N • z)) -
          boundaryKernel N t * (∫ z in tangentBox 1, F t 0) =
        boundaryKernel N t * ∫ z in tangentBox 1, (F t (ε N • z) - F t 0)
      rw [← mul_sub]
      congr 1
      rw [integral_sub]
      · have h1 : Continuous (fun z : Fin 2 → ℝ => F t (ε N • z)) :=
          continuous_apply_smul F hF t (ε N)
        exact (h1.continuousOn.integrableOn_compact
          (isCompact_closedBall (0 : Fin 2 → ℝ) 1)).mono_set tangentBox_one_subset_closedBall
      · exact integrable_const _
    -- Оценка разностного интеграла.
    have hcontJ : Continuous (fun t : ℝ =>
        ∫ z in tangentBox 1, (F t (ε N • z) - F t 0)) := by
      have hEq : (fun t : ℝ => ∫ z in tangentBox 1, (F t (ε N • z) - F t 0)) =
          fun t => (∫ z in tangentBox 1, F t (ε N • z)) -
            ∫ z in tangentBox 1, F t 0 := by
        funext t
        rw [integral_sub]
        · have h1 : Continuous (fun z : Fin 2 → ℝ => F t (ε N • z)) :=
            continuous_apply_smul F hF t (ε N)
          exact (h1.continuousOn.integrableOn_compact
            (isCompact_closedBall (0 : Fin 2 → ℝ) 1)).mono_set tangentBox_one_subset_closedBall
        · exact integrable_const _
      rw [hEq]
      exact hcont1.sub hcont2
    have hstrict : |∫ t in (0 : ℝ)..δ, boundaryKernel N t *
        ∫ z in tangentBox 1, (F t (ε N • z) - F t 0)| < 4 * η := by
      have hIntKabs : IntervalIntegrable (fun t : ℝ => boundaryKernel N t *
          |∫ z in tangentBox 1, (F t (ε N • z) - F t 0)|) volume 0 δ :=
        ((continuous_boundaryKernel N).mul hcontJ.abs).intervalIntegrable 0 δ
      have hInt4 : IntervalIntegrable
          (fun t : ℝ => boundaryKernel N t * (4 * η)) volume 0 δ :=
        ((continuous_boundaryKernel N).mul continuous_const).intervalIntegrable 0 δ
      calc |∫ t in (0 : ℝ)..δ, boundaryKernel N t *
              ∫ z in tangentBox 1, (F t (ε N • z) - F t 0)|
          = ‖∫ t in (0 : ℝ)..δ, boundaryKernel N t *
              ∫ z in tangentBox 1, (F t (ε N • z) - F t 0)‖ :=
              (Real.norm_eq_abs _).symm
        _ ≤ ∫ t in (0 : ℝ)..δ, ‖boundaryKernel N t *
              ∫ z in tangentBox 1, (F t (ε N • z) - F t 0)‖ :=
              intervalIntegral.norm_integral_le_integral_norm hδ.le
        _ = ∫ t in (0 : ℝ)..δ, boundaryKernel N t *
              |∫ z in tangentBox 1, (F t (ε N • z) - F t 0)| := by
              apply intervalIntegral.integral_congr
              intro t _
              simp only [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hK_nonneg t)]
        _ ≤ ∫ t in (0 : ℝ)..δ, boundaryKernel N t * (4 * η) := by
              apply intervalIntegral.integral_mono_on hδ.le hIntKabs hInt4
              intro t ht
              exact mul_le_mul_of_nonneg_left (hJ t ht) (hK_nonneg t)
        _ = (4 * η) * (1 - Real.exp (-2 * N * δ)) := by
              rw [show (fun t : ℝ => boundaryKernel N t * (4 * η)) =
                  fun t => (4 * η) * boundaryKernel N t by
                funext t; ring]
              rw [intervalIntegral.integral_const_mul, integral_boundaryKernel]
        _ < 4 * η := by
              have hexp : 0 < Real.exp (-2 * N * δ) := Real.exp_pos _
              have h4 : 0 < 4 * η := by positivity
              nlinarith
    rw [hdiff, dist_zero_right, Real.norm_eq_abs, abs_mul,
      abs_of_pos (by norm_num : (0 : ℝ) < 1 / 4)]
    nlinarith
  have hsum := hR.add hB
  have hfin : (fun N : ℝ =>
      ((∫ t in (0 : ℝ)..δ, boundaryKernel N t *
        ∫ z : Fin 2 → ℝ, tangentWindow (ε N) z * F t z) -
      (∫ t in (0 : ℝ)..δ, boundaryKernel N t * F t 0)) +
      (∫ t in (0 : ℝ)..δ, boundaryKernel N t * F t 0)) =
      fun N : ℝ => ∫ t in (0 : ℝ)..δ, boundaryKernel N t *
        ∫ z : Fin 2 → ℝ, tangentWindow (ε N) z * F t z := by
    funext N
    ring
  rw [hfin] at hsum
  simpa using hsum

/-! ## Перенос диагонального предела на границу -/

/-- **Шаг 2D-1, п.2.** Диагональный перенос на границу: тот же механизм, что в
`boundary_pullback_localization`, но окно сжимается одновременно с параметром
Лапласа, `ε_N = N ^ (-1/2)`. Предел равен
`|det (fderiv e.symm (e x₀))| * ρ x₀`.

Локальные гипотезы те же: `closure (chartCylinder x₀ e (2δ) (2ε₀)) ⊆ e.target`,
`ContDiffOn ℝ ⊤ e.symm e.target`, `ContinuousOn ρ e.source`. -/
theorem boundary_diagonal_localization
    (Ω : Set X) (_hΩ : Domain Ω) {x₀ : X} (_hx₀ : x₀ ∈ frontier Ω)
    (e : OpenPartialHomeomorph X X) (hx₀src : x₀ ∈ e.source) (he0 : (e x₀) 0 = 0)
    (δ ε₀ : ℝ) (hδ : 0 < δ) (hε₀ : 0 < ε₀)
    (hclosure : closure (chartCylinder x₀ e (2 * δ) (2 * ε₀)) ⊆ e.target)
    (hesymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm e.target)
    (ρ : X → ℝ) (hρ : ContinuousOn ρ e.source) :
    Tendsto (fun N : ℝ => ∫ t in (0 : ℝ)..δ, boundaryKernel N t *
      ∫ z : Fin 2 → ℝ, tangentWindow (N ^ (-1/2 : ℝ)) z * pullbackF x₀ e ρ t z)
      atTop (nhds (|(fderiv ℝ e.symm (e x₀)).det| * ρ x₀)) := by
  have hε_tendsto : Tendsto (fun N : ℝ => N ^ (-1/2 : ℝ)) atTop (nhds 0) :=
    tendsto_rpow_neg_half_atTop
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
  -- 4. Диагональная локализация для `G` и перенос на `pullbackF`.
  have hdiag := diagonal_halfspace_localization G δ (|C| * |D|) hδ hG_cont hG_bd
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
  rw [hG00] at hdiag
  refine hdiag.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ),
    hε_tendsto.eventually (Iio_mem_nhds hε₀)] with N _hN hεε₀
  apply intervalIntegral.integral_congr_ae
  filter_upwards [hae_delta] with t htd ht
  rw [Set.uIoc_of_le hδ.le] at ht
  have htlt : |t| < δ := by
    rw [abs_of_pos ht.1]
    exact lt_of_le_of_ne ht.2 htd
  congr 1
  apply MeasureTheory.integral_congr_ae
  filter_upwards with z
  by_cases hz : z ∈ tangentBox (N ^ (-1/2 : ℝ))
  · rw [hG_eq (N ^ (-1/2 : ℝ)) t z htlt hεε₀ hz]
  · rw [hwin_zero (N ^ (-1/2 : ℝ)) z hz, zero_mul, zero_mul]

/-! ## Ортонормированный репер у границы -/

/-- **Шаг 2D-1, п.3.** Для обратимого дифференциала карты `A : X ≃L[ℝ] X`
существуют нормаль `ν = Aᵀ (coordVector 0)` и два единичных касательных
вектора `τ, a`, попарно ортогональных `ν`. Поскольку `(A τ) 0 = ⟪A τ, e₀⟫ =
⟪τ, Aᵀ e₀⟫ = ⟪τ, ν⟫`, ортогональность равносильна `(A τ) 0 = (A a) 0 = 0`. -/
theorem exists_orthonormal_boundary_frame (A : X ≃L[ℝ] X) :
    ∃ ν τ a : X,
      ν = ((A : X →L[ℝ] X)†) (coordVector 0) ∧
      ν ≠ 0 ∧ ‖τ‖ = 1 ∧ ‖a‖ = 1 ∧
      ⟪τ, ν⟫ = 0 ∧ ⟪a, ν⟫ = 0 ∧ ⟪a, τ⟫ = 0 ∧
      (A τ) 0 = 0 ∧ (A a) 0 = 0 := by
  let ν : X := ((A : X →L[ℝ] X)†) (coordVector 0)
  have hν_ne : ν ≠ 0 := by
    intro hν
    have h1 : ⟪ν, A.symm (coordVector 0)⟫ = 1 := by
      dsimp [ν]
      rw [ContinuousLinearMap.adjoint_inner_left]
      simp [coordVector]
    rw [hν] at h1
    simp at h1
  haveI : Fact (Module.finrank ℝ X = 2 + 1) := ⟨by rw [finrank_euclideanSpace_fin]⟩
  let W : Submodule ℝ X := (Submodule.span ℝ {ν})ᗮ
  let b : OrthonormalBasis (Fin 2) ℝ W :=
    OrthonormalBasis.fromOrthogonalSpanSingleton 2 hν_ne
  let τ : X := (b 0 : W)
  let a : X := (b 1 : W)
  have hτν : ⟪τ, ν⟫ = 0 := by
    have h := Submodule.inner_left_of_mem_orthogonal
      (K := Submodule.span ℝ {ν})
      (Submodule.subset_span (Set.mem_singleton ν)) (b 0).2
    simpa [τ] using h
  have haν : ⟪a, ν⟫ = 0 := by
    have h := Submodule.inner_left_of_mem_orthogonal
      (K := Submodule.span ℝ {ν})
      (Submodule.subset_span (Set.mem_singleton ν)) (b 1).2
    simpa [a] using h
  have haτ : ⟪a, τ⟫ = 0 := by
    have h : ⟪(b 1 : W), (b 0 : W)⟫ = 0 :=
      b.orthonormal.inner_eq_zero (i := 1) (j := 0) (by decide)
    have h' : ⟪((b 1 : W) : X), ((b 0 : W) : X)⟫ = 0 := by
      rw [← Submodule.coe_inner]
      exact h
    simpa [a, τ] using h'
  refine ⟨ν, τ, a, rfl, hν_ne, ?_, ?_, hτν, haν, haτ, ?_, ?_⟩
  · have h : ‖(b 0 : W)‖ = 1 := b.orthonormal.1 0
    change ‖((b 0 : W) : X)‖ = 1
    rw [Submodule.norm_coe]
    exact h
  · have h : ‖(b 1 : W)‖ = 1 := b.orthonormal.1 1
    change ‖((b 1 : W) : X)‖ = 1
    rw [Submodule.norm_coe]
    exact h
  · have hcoord : ∀ v : X, v 0 = ⟪v, coordVector 0⟫ := by
      intro v
      rw [coordVector, EuclideanSpace.inner_single_right]
      simp
    calc (A τ) 0 = ⟪A τ, coordVector 0⟫ := hcoord _
      _ = ⟪τ, ((A : X →L[ℝ] X)†) (coordVector 0)⟫ :=
            (ContinuousLinearMap.adjoint_inner_right (A : X →L[ℝ] X) τ
              (coordVector 0)).symm
      _ = ⟪τ, ν⟫ := rfl
      _ = 0 := hτν
  · have hcoord : ∀ v : X, v 0 = ⟪v, coordVector 0⟫ := by
      intro v
      rw [coordVector, EuclideanSpace.inner_single_right]
      simp
    calc (A a) 0 = ⟪A a, coordVector 0⟫ := hcoord _
      _ = ⟪a, ((A : X →L[ℝ] X)†) (coordVector 0)⟫ :=
            (ContinuousLinearMap.adjoint_inner_right (A : X →L[ℝ] X) a
              (coordVector 0)).symm
      _ = ⟪a, ν⟫ := rfl
      _ = 0 := haν

end

end Tev.L01.Continuum.Calderon
