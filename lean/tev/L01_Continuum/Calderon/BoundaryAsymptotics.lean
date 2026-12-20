import Mathlib
import tev.L01_Continuum.ElasticityBoundary

/-!
# Фаза C.3, шаг 2a: асимптотика ядра Лапласа на границе

Две одномерные теоремы о локализации интеграла Лапласа в нуле.
Для непрерывной в нуле и ограниченной на `[0, ∞)` функции `f`:

* `laplace_localization_Ioi`: предел `c ∫_0^∞ e^{-c x} f(x) dx` при `c → ∞`
  равен `f(0)`;
* `laplace_localization_Ioc`: тот же предел для интеграла по конечному
  отрезку `(0, δ]`.

Доказательство основано на замене `t = c x` и теореме о мажорируемой
сходимости; в конечном случае хвост `c ∫_δ^∞ e^{-c x} f(x) dx`
оценивается величиной `M e^{-c δ} → 0`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Topology
open scoped Pointwise

/-- Локализация ядра Лапласа на полуоси `(0, ∞)`. -/
theorem laplace_localization_Ioi (f : ℝ → ℝ) (M : ℝ)
    (hf_cont : ContinuousAt f 0)
    (hf_meas : AEStronglyMeasurable f (volume.restrict (Ioi 0)))
    (hf_bd : ∀ x ≥ 0, |f x| ≤ M) :
    Tendsto (fun c : ℝ => c * ∫ x in Ioi 0, Real.exp (-c * x) * f x)
      atTop (nhds (f 0)) := by
  -- Замена переменной `t = c x` при `c > 0`.
  have hsub : ∀ c : ℝ, 0 < c →
      c * (∫ x in Ioi 0, Real.exp (-c * x) * f x) =
        ∫ t in Ioi 0, Real.exp (-t) * f (t / c) := by
    intro c hc
    have hraw := MeasureTheory.integral_comp_mul_left_Ioi
      (fun t : ℝ => Real.exp (-t) * f (t / c)) (0 : ℝ) hc
    have harg : (fun x : ℝ => Real.exp (-(c * x)) * f (c * x / c)) =
        fun x : ℝ => Real.exp (-c * x) * f x := by
      funext x
      have hx : c * x / c = x := mul_div_cancel_left₀ x hc.ne'
      rw [hx]
      congr 1
      ring_nf
    rw [harg, mul_zero] at hraw
    calc
      c * (∫ x in Ioi 0, Real.exp (-c * x) * f x)
          = c * (c⁻¹ * ∫ t in Ioi 0, Real.exp (-t) * f (t / c)) := by
              rw [hraw]
              simp [smul_eq_mul]
      _ = ∫ t in Ioi 0, Real.exp (-t) * f (t / c) := by
              field_simp [hc.ne']
  -- Мажоранта `max M 0 * e^{-t}` интегрируема на `(0, ∞)`.
  have hbound_int : Integrable (fun t : ℝ => Real.exp (-t) * max M 0)
      (volume.restrict (Ioi 0)) := by
    have h := (integrableOn_exp_neg_Ioi (0 : ℝ)).const_mul (max M 0)
    simpa [IntegrableOn, mul_comm] using h
  -- Теорема о мажорируемой сходимости для параметра `c → ∞`.
  have hconv : Tendsto
      (fun c : ℝ => ∫ t in Ioi 0, Real.exp (-t) * f (t / c))
      atTop (nhds (∫ t in Ioi 0, Real.exp (-t) * f 0)) := by
    refine tendsto_integral_filter_of_dominated_convergence
      (α := ℝ) (G := ℝ) (ι := ℝ)
      (μ := volume.restrict (Ioi 0)) (l := (atTop : Filter ℝ))
      (F := fun (c : ℝ) (t : ℝ) => Real.exp (-t) * f (t / c))
      (f := fun t : ℝ => Real.exp (-t) * f 0)
      (bound := fun t : ℝ => Real.exp (-t) * max M 0) ?_ ?_ hbound_int ?_
    · filter_upwards [eventually_gt_atTop (0 : ℝ)] with c hc
      have hbase : QuasiMeasurePreserving (fun t : ℝ => t / c) volume volume := by
        have h : QuasiMeasurePreserving (fun t : ℝ => c⁻¹ • t) volume volume :=
          MeasureTheory.Measure.quasiMeasurePreserving_smul
            (μ := volume) (r := c⁻¹) (inv_ne_zero hc.ne')
        simpa [div_eq_mul_inv, mul_comm, smul_eq_mul] using h
      have hqmp : QuasiMeasurePreserving (fun t : ℝ => t / c)
          (volume.restrict (Ioi 0)) (volume.restrict (Ioi 0)) := by
        refine hbase.restrict (s := Ioi 0) (t := Ioi 0) ?_
        intro t ht
        exact div_pos ht hc
      have hmeas_exp : AEStronglyMeasurable (fun t : ℝ => Real.exp (-t))
          (volume.restrict (Ioi 0)) :=
        (Real.continuous_exp.comp continuous_neg).aestronglyMeasurable
      have hmeas_f : AEStronglyMeasurable (fun t : ℝ => f (t / c))
          (volume.restrict (Ioi 0)) :=
        hf_meas.comp_quasiMeasurePreserving hqmp
      exact hmeas_exp.mul hmeas_f
    · filter_upwards [eventually_gt_atTop (0 : ℝ)] with c hc
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos (Real.exp_pos _)]
      have hft : |f (t / c)| ≤ max M 0 :=
        (hf_bd (t / c) (div_nonneg ht.le hc.le)).trans (le_max_left M 0)
      exact mul_le_mul_of_nonneg_left hft (Real.exp_pos _).le
    · filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
      have htend : Tendsto (fun c : ℝ => t / c) atTop (nhds 0) :=
        tendsto_const_nhds.div_atTop tendsto_id
      exact tendsto_const_nhds.mul (hf_cont.tendsto.comp htend)
  have hlim_int : (∫ t in Ioi 0, Real.exp (-t) * f 0) = f 0 := by
    rw [integral_mul_const, integral_exp_neg_Ioi_zero, one_mul]
  have hconv' : Tendsto
      (fun c : ℝ => ∫ t in Ioi 0, Real.exp (-t) * f (t / c))
      atTop (nhds (f 0)) := by
    simpa [hlim_int] using hconv
  exact hconv'.congr' (by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with c hc
    exact (hsub c hc).symm)

/-- Локализация ядра Лапласа на отрезке `(0, δ]`. -/
theorem laplace_localization_Ioc (δ : ℝ) (hδ : 0 < δ) (f : ℝ → ℝ) (M : ℝ)
    (hf_cont : ContinuousAt f 0)
    (hf_meas : AEStronglyMeasurable f (volume.restrict (Ioi 0)))
    (hf_bd : ∀ x ≥ 0, |f x| ≤ M) :
    Tendsto (fun c : ℝ => c * ∫ x in (0 : ℝ)..δ, Real.exp (-c * x) * f x)
      atTop (nhds (f 0)) := by
  have hM : 0 ≤ M := (abs_nonneg (f 0)).trans (hf_bd 0 le_rfl)
  -- Интегрируемость на `(0, ∞)` при `c > 0`.
  have hIntIoi : ∀ {c : ℝ}, 0 < c →
      IntegrableOn (fun x : ℝ => Real.exp (-c * x) * f x) (Ioi 0) := by
    intro c hc
    have hmajor : Integrable (fun x : ℝ => Real.exp (-c * x) * max M 0)
        (volume.restrict (Ioi 0)) := by
      have h := (exp_neg_integrableOn_Ioi (a := 0) hc).const_mul (max M 0)
      simpa [IntegrableOn, mul_comm] using h
    have hmeas : AEStronglyMeasurable
        (fun x : ℝ => Real.exp (-c * x) * f x) (volume.restrict (Ioi 0)) :=
      ((Real.continuous_exp.comp (continuous_const.mul continuous_id)).aestronglyMeasurable).mul
        hf_meas
    refine hmajor.mono' hmeas ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
    rw [Real.norm_eq_abs, abs_mul, abs_of_pos (Real.exp_pos _)]
    have hfx : |f x| ≤ max M 0 :=
      (hf_bd x hx.le).trans (le_max_left M 0)
    exact mul_le_mul_of_nonneg_left hfx (Real.exp_pos _).le
  -- Интеграл от `e^{-c x}` на `(δ, ∞)`.
  have hIntExp : ∀ {c : ℝ}, 0 < c →
      (∫ x in Ioi δ, Real.exp (-c * x)) = Real.exp (-c * δ) / c := by
    intro c hc
    have h := MeasureTheory.integral_comp_mul_left_Ioi
      (fun t : ℝ => Real.exp (-t)) δ hc
    have harg : (fun x : ℝ => Real.exp (-(c * x))) =
        fun x : ℝ => Real.exp (-c * x) := by
      funext x
      congr 1
      ring_nf
    have harg2 : Real.exp (-(c * δ)) = Real.exp (-c * δ) := by
      congr 1
      ring_nf
    rw [harg, integral_exp_neg_Ioi (c * δ), harg2] at h
    rw [h, smul_eq_mul, div_eq_mul_inv, mul_comm]
  -- Оценка хвоста.
  have htail_bound : ∀ c : ℝ, 0 < c →
      ‖c * ∫ x in Ioi δ, Real.exp (-c * x) * f x‖ ≤ M * Real.exp (-c * δ) := by
    intro c hc
    have hInt_delta : IntegrableOn
        (fun x : ℝ => Real.exp (-c * x) * f x) (Ioi δ) :=
      (hIntIoi hc).mono_set (Ioi_subset_Ioi hδ.le)
    have hInt_major : Integrable
        (fun x : ℝ => Real.exp (-c * x) * M) (volume.restrict (Ioi δ)) := by
      have h := (exp_neg_integrableOn_Ioi (a := δ) hc).const_mul M
      simpa [IntegrableOn, mul_comm] using h
    have hnorm_le :
        ‖∫ x in Ioi δ, Real.exp (-c * x) * f x‖ ≤
          ∫ x in Ioi δ, Real.exp (-c * x) * M := by
      calc
        ‖∫ x in Ioi δ, Real.exp (-c * x) * f x‖
            ≤ ∫ x in Ioi δ, ‖Real.exp (-c * x) * f x‖ :=
                norm_integral_le_integral_norm _
        _ ≤ ∫ x in Ioi δ, Real.exp (-c * x) * M := by
              refine integral_mono_ae hInt_delta.norm hInt_major ?_
              filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
              have hx0 : 0 ≤ x := (hδ.trans (mem_Ioi.mp hx)).le
              rw [Real.norm_eq_abs, abs_mul, abs_of_pos (Real.exp_pos _)]
              exact mul_le_mul_of_nonneg_left (hf_bd x hx0) (Real.exp_pos _).le
    have hExpM :
        (∫ x in Ioi δ, Real.exp (-c * x) * M) =
          M * Real.exp (-c * δ) / c := by
      rw [integral_mul_const, hIntExp hc]
      ring
    calc
      ‖c * ∫ x in Ioi δ, Real.exp (-c * x) * f x‖
          = c * ‖∫ x in Ioi δ, Real.exp (-c * x) * f x‖ := by
              rw [norm_mul, Real.norm_of_nonneg hc.le]
      _ ≤ c * ∫ x in Ioi δ, Real.exp (-c * x) * M :=
            mul_le_mul_of_nonneg_left hnorm_le hc.le
      _ = c * (M * Real.exp (-c * δ) / c) := by rw [hExpM]
      _ = M * Real.exp (-c * δ) := by field_simp [hc.ne']
  -- Экспоненциальный хвост стремится к нулю.
  have hbound_tendsto :
      Tendsto (fun c : ℝ => M * Real.exp (-c * δ)) atTop (nhds 0) := by
    have hneg : Tendsto (fun c : ℝ => (-δ) * c) atTop atBot :=
      Tendsto.const_mul_atTop_of_neg (r := -δ) (f := fun c : ℝ => c)
        (neg_lt_zero.mpr hδ) tendsto_id
    have hexp : Tendsto (fun c : ℝ => Real.exp (-c * δ)) atTop (nhds 0) := by
      have h := Real.tendsto_exp_atBot.comp hneg
      convert h using 1
      funext c
      congr 1
      ring_nf
    simpa using hexp.const_mul M
  have htail_tendsto :
      Tendsto (fun c : ℝ => c * ∫ x in Ioi δ, Real.exp (-c * x) * f x)
        atTop (nhds 0) := by
    have hnorm_zero : Tendsto
        (fun c : ℝ => ‖c * ∫ x in Ioi δ, Real.exp (-c * x) * f x‖)
        atTop (nhds 0) := by
      refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ hbound_tendsto
      filter_upwards [eventually_gt_atTop (0 : ℝ)] with c hc
      exact htail_bound c hc
    exact (tendsto_zero_iff_norm_tendsto_zero).mpr hnorm_zero
  -- Разбиение интеграла на полуось и хвост.
  have hsplit : ∀ c : ℝ, 0 < c →
      c * (∫ x in (0 : ℝ)..δ, Real.exp (-c * x) * f x) =
        c * (∫ x in Ioi 0, Real.exp (-c * x) * f x) -
          c * (∫ x in Ioi δ, Real.exp (-c * x) * f x) := by
    intro c hc
    have h := intervalIntegral.integral_Ioi_sub_Ioi
      (hIntIoi (c := c) hc) hδ.le
    rw [← h]
    ring
  have hmain : Tendsto
      (fun c : ℝ => c * (∫ x in Ioi 0, Real.exp (-c * x) * f x) -
        c * (∫ x in Ioi δ, Real.exp (-c * x) * f x))
      atTop (nhds (f 0)) := by
    have h := (laplace_localization_Ioi f M hf_cont hf_meas hf_bd).sub htail_tendsto
    simpa using h
  exact hmain.congr' (by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with c hc
    exact (hsplit c hc).symm)

/-! ## Шаг 2b: 2D-окно на касательной плоскости

Квадратное нормированное окно на `Fin 2 → ℝ` (квадрат вместо круга: его
площадь `4 ε²` считается напрямую через `volume_pi_Ioo`, без формулы
площади круга). Доказана сходимость к значению в нуле (аппроксимация
единицы).
-/

/-- Касательный квадрат `(-ε, ε) × (-ε, ε)` в `Fin 2 → ℝ`. -/
def tangentBox (ε : ℝ) : Set (Fin 2 → ℝ) := {y | |y 0| < ε ∧ |y 1| < ε}

/-- Нормированное окно на `tangentBox ε`: `(4 ε²)⁻¹` внутри, `0` вне. -/
def tangentWindow (ε : ℝ) (y : Fin 2 → ℝ) : ℝ :=
  (tangentBox ε).indicator (fun _ => (4 * ε ^ 2)⁻¹) y

theorem tangentWindow_eq_indicator (ε : ℝ) :
    tangentWindow ε = (tangentBox ε).indicator (fun _ => (4 * ε ^ 2)⁻¹) := rfl

theorem isOpen_tangentBox (ε : ℝ) : IsOpen (tangentBox ε) := by
  have h : tangentBox ε =
      (fun y : Fin 2 → ℝ => y 0) ⁻¹' Ioo (-ε) ε ∩
        (fun y : Fin 2 → ℝ => y 1) ⁻¹' Ioo (-ε) ε := by
    ext y
    simp [tangentBox, abs_lt]
  rw [h]
  exact (isOpen_Ioo.preimage (continuous_apply 0)).inter
    (isOpen_Ioo.preimage (continuous_apply 1))

theorem volume_tangentBox (ε : ℝ) (hε : 0 < ε) :
    volume (tangentBox ε) = ENNReal.ofReal (4 * ε ^ 2) := by
  have h : tangentBox ε = Set.pi univ (fun _ : Fin 2 => Ioo (-ε) ε) := by
    ext y
    simp only [tangentBox, mem_ofPred_eq, Set.mem_pi, mem_univ, true_implies, mem_Ioo, abs_lt,
      Fin.forall_fin_two]
  rw [h, Real.volume_pi_Ioo, Fin.prod_univ_two, ← ENNReal.ofReal_mul (by nlinarith [hε])]
  congr 1
  ring

theorem integral_tangentWindow (ε : ℝ) (hε : 0 < ε) :
    ∫ y : Fin 2 → ℝ, tangentWindow ε y = 1 := by
  rw [tangentWindow_eq_indicator,
    integral_indicator_const (μ := volume) ((4 * ε ^ 2)⁻¹ : ℝ)
      (isOpen_tangentBox ε).measurableSet]
  have hvol : volume.real (tangentBox ε) = 4 * ε ^ 2 := by
    rw [measureReal_def, volume_tangentBox ε hε, ENNReal.toReal_ofReal (by positivity)]
  rw [hvol, smul_eq_mul]
  exact mul_inv_cancel₀ (by positivity)

/-- Замена переменной `y = ε z` в окне: интеграл окна от `F` равен `1/4`
интеграла `F (ε z)` по единичному квадрату. -/
theorem integral_tangentWindow_mul (ε : ℝ) (hε : 0 < ε) (F : (Fin 2 → ℝ) → ℝ) :
    ∫ y : Fin 2 → ℝ, tangentWindow ε y * F y =
      (1 / 4) * ∫ z in tangentBox 1, F (ε • z) := by
  have hpt : ∀ y, tangentWindow ε y * F y =
      (4 * ε ^ 2)⁻¹ * (tangentBox ε).indicator F y := by
    intro y
    by_cases hy : y ∈ tangentBox ε <;> simp [tangentWindow, hy]
  simp_rw [hpt, integral_const_mul,
    integral_indicator (isOpen_tangentBox ε).measurableSet]
  have hcomp := MeasureTheory.Measure.setIntegral_comp_smul_of_pos (μ := volume) F (tangentBox 1) hε
  have hrank : Module.finrank ℝ (Fin 2 → ℝ) = 2 := by simp
  rw [hrank] at hcomp
  have hsmul : ε • tangentBox 1 = tangentBox ε := by
    have hlt : ∀ a : ℝ, |a| < ε → |ε⁻¹ * a| < 1 := by
      intro a ha
      rw [abs_mul, abs_of_pos (inv_pos.mpr hε)]
      have h := mul_lt_mul_of_pos_left ha (inv_pos.mpr hε)
      rwa [inv_mul_cancel₀ hε.ne'] at h
    ext y
    constructor
    · rintro ⟨z, hz, rfl⟩
      simp only [tangentBox, mem_ofPred_eq, Pi.smul_apply, smul_eq_mul, abs_mul,
        abs_of_pos hε] at hz ⊢
      exact ⟨by nlinarith [hz.1, hε], by nlinarith [hz.2, hε]⟩
    · intro hy
      simp only [tangentBox, mem_ofPred_eq] at hy
      refine ⟨ε⁻¹ • y, ?_, ?_⟩
      · exact ⟨hlt _ hy.1, hlt _ hy.2⟩
      · change ε • (ε⁻¹ • y) = y
        rw [smul_smul, mul_inv_cancel₀ hε.ne', one_smul]
  have hval : ∫ y in tangentBox ε, F y = ε ^ 2 * ∫ z in tangentBox 1, F (ε • z) := by
    rw [hsmul] at hcomp
    rw [hcomp]
    simp only [smul_eq_mul]
    field_simp
  rw [hval]
  have hε2 : ε ^ 2 ≠ 0 := pow_ne_zero 2 hε.ne'
  field_simp

/-- Двумерная аппроксимация единицы: нормированное квадратное окно
собирает значение непрерывной ограниченной функции в нуле. -/
theorem tangent_window_localization (g : (Fin 2 → ℝ) → ℝ) (M : ℝ)
    (hg : Continuous g) (hg_bd : ∀ y, |g y| ≤ M) :
    Tendsto (fun ε : ℝ => ∫ y : Fin 2 → ℝ, tangentWindow ε y * g y)
      (nhdsWithin 0 (Ioi 0)) (nhds (g 0)) := by
  have hM : 0 ≤ M := (abs_nonneg _).trans (hg_bd 0)
  have hfin : volume (tangentBox 1) ≠ ⊤ := by
    rw [volume_tangentBox 1 (by norm_num)]
    exact ENNReal.ofReal_ne_top
  have hvol1 : (volume (tangentBox 1)).toReal = 4 := by
    rw [volume_tangentBox 1 (by norm_num), ENNReal.toReal_ofReal (by norm_num)]
    norm_num
  have : IsFiniteMeasure (volume.restrict (tangentBox 1)) :=
    ⟨by rw [Measure.restrict_apply_univ]; exact lt_top_iff_ne_top.mpr hfin⟩
  have hint : Integrable (fun _ : Fin 2 → ℝ => M) (volume.restrict (tangentBox 1)) :=
    integrable_const M
  have hmain : Tendsto (fun ε : ℝ => ∫ z in tangentBox 1, g (ε • z))
      (nhdsWithin 0 (Ioi 0)) (nhds (g 0 * 4)) := by
    have hconv := tendsto_integral_filter_of_dominated_convergence
      (μ := volume.restrict (tangentBox 1)) (l := nhdsWithin (0 : ℝ) (Ioi 0))
      (F := fun ε z => g (ε • z)) (f := fun _ => g 0) (bound := fun _ => M)
      (by filter_upwards with ε
          exact (hg.comp ((continuous_const : Continuous fun _ : Fin 2 → ℝ => ε).smul
            continuous_id)).aestronglyMeasurable)
      (by filter_upwards with ε
          filter_upwards [ae_restrict_mem (isOpen_tangentBox 1).measurableSet] with z hz
          simpa [Real.norm_eq_abs] using hg_bd (ε • z))
      hint
      (by filter_upwards [ae_restrict_mem (isOpen_tangentBox 1).measurableSet] with z hz
          have hz0 : Tendsto (fun ε : ℝ => ε • z) (nhdsWithin 0 (Ioi 0)) (nhds ((0 : ℝ) • z)) :=
            (tendsto_id.mono_right nhdsWithin_le_nhds).smul tendsto_const_nhds
          simpa [Function.comp_def] using hg.continuousAt.tendsto.comp hz0)
    simpa [measureReal_def, hvol1, setIntegral_const, smul_eq_mul, mul_comm] using hconv
  have hquarter : Tendsto (fun ε : ℝ => (1 / 4) * ∫ z in tangentBox 1, g (ε • z))
      (nhdsWithin 0 (Ioi 0)) (nhds (g 0)) := by
    have h := hmain.const_mul (1 / 4 : ℝ)
    have hlim : (1 / 4 : ℝ) * (g 0 * 4) = g 0 := by ring
    rwa [hlim] at h
  refine hquarter.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with ε hε
  exact (integral_tangentWindow_mul ε hε g).symm

theorem measurable_tangentWindow (ε : ℝ) : Measurable (tangentWindow ε) := by
  rw [tangentWindow_eq_indicator]
  exact measurable_const.indicator (isOpen_tangentBox ε).measurableSet

/-- Неотрицательность касательного окна при `ε > 0`. -/
theorem tangentWindow_nonneg (ε : ℝ) (hε : 0 < ε) (y : Fin 2 → ℝ) :
    0 ≤ tangentWindow ε y := by
  rw [tangentWindow_eq_indicator]
  exact Set.indicator_nonneg (fun _ _ => by positivity) y

/-- Окно интегрируемо (носитель конечной меры, значение ограничено). -/
theorem integrable_tangentWindow (ε : ℝ) (hε : 0 < ε) : Integrable (tangentWindow ε) := by
  rw [tangentWindow_eq_indicator]
  have : IsFiniteMeasure (volume.restrict (tangentBox ε)) :=
    ⟨by
      rw [Measure.restrict_apply_univ, lt_top_iff_ne_top, volume_tangentBox ε hε]
      exact ENNReal.ofReal_ne_top⟩
  rw [integrable_indicator_iff (isOpen_tangentBox ε).measurableSet]
  exact integrable_const_iff.mpr (Or.inr inferInstance)

/-- Ядро Лапласа на полуоси: `2N e^{-2N t}`. -/
def boundaryKernel (N t : ℝ) : ℝ := 2 * N * Real.exp (-2 * N * t)

/-- Для фиксированного окна `ε` функция `t ↦ ∫ z, window ε z * F t z` непрерывна
(доминируемая сходимость: окно интегрируемо, `F` непрерывна и ограничена). -/
theorem continuous_tangentWindow_integral
    (F : ℝ → (Fin 2 → ℝ) → ℝ) (M : ℝ)
    (hF : Continuous (Function.uncurry F))
    (hF_bd : ∀ t z, |F t z| ≤ M)
    (ε : ℝ) (hε : 0 < ε) :
    Continuous (fun t : ℝ => ∫ z : Fin 2 → ℝ, tangentWindow ε z * F t z) := by
  have hwin_meas : Measurable (tangentWindow ε) := measurable_tangentWindow ε
  have hwin_int : Integrable (tangentWindow ε) := integrable_tangentWindow ε hε
  have hbound_int : Integrable (fun z : Fin 2 → ℝ => M * tangentWindow ε z) :=
    hwin_int.const_mul M
  rw [continuous_iff_continuousAt]
  intro t₀
  exact tendsto_integral_filter_of_dominated_convergence
    (μ := volume) (l := nhds t₀)
    (F := fun t z => tangentWindow ε z * F t z)
    (f := fun z => tangentWindow ε z * F t₀ z)
    (bound := fun z => M * tangentWindow ε z)
    (by filter_upwards with t
        exact hwin_meas.aestronglyMeasurable.mul
          ((hF.comp (continuous_const.prodMk continuous_id)).aestronglyMeasurable))
    (by filter_upwards with t
        filter_upwards with z
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (tangentWindow_nonneg ε hε z)]
        simpa only [mul_comm] using
          mul_le_mul_of_nonneg_left (hF_bd t z) (tangentWindow_nonneg ε hε z))
    hbound_int
    (by filter_upwards with z
        exact tendsto_const_nhds.mul
          (hF.continuousAt.tendsto.comp (tendsto_id.prodMk_nhds tendsto_const_nhds)))

/-- Шаг 2b: повторный предел трёхмерной локализации у границы.
Внутренний предел по `N → ∞` при каждом фиксированном `ε > 0` и внешний
предел по `ε → 0⁺`. -/
theorem boundary_3d_localization_iterated
    (F : ℝ → (Fin 2 → ℝ) → ℝ) (δ M : ℝ) (hδ : 0 < δ)
    (hF : Continuous (Function.uncurry F))
    (hF_bd : ∀ t z, |F t z| ≤ M) :
    (∀ ε : ℝ, 0 < ε → Tendsto (fun N : ℝ => ∫ t in (0 : ℝ)..δ,
        boundaryKernel N t * ∫ z : Fin 2 → ℝ, tangentWindow ε z * F t z)
      atTop (nhds (∫ z : Fin 2 → ℝ, tangentWindow ε z * F 0 z))) ∧
    Tendsto (fun ε : ℝ => ∫ z : Fin 2 → ℝ, tangentWindow ε z * F 0 z)
      (nhdsWithin 0 (Ioi 0)) (nhds (F 0 0)) := by
  constructor
  · intro ε hε
    have hcont := continuous_tangentWindow_integral F M hF hF_bd ε hε
    have hwin_int := integrable_tangentWindow ε hε
    have hf_bd : ∀ t ≥ 0, |∫ z : Fin 2 → ℝ, tangentWindow ε z * F t z| ≤ M := by
      intro t ht
      have hmeas : AEStronglyMeasurable
          (fun z : Fin 2 → ℝ => |tangentWindow ε z * F t z|) volume :=
        ((measurable_tangentWindow ε).mul
          ((hF.comp (continuous_const.prodMk continuous_id)).measurable)).abs
          |>.aestronglyMeasurable
      have hint_abs : Integrable (fun z : Fin 2 → ℝ => |tangentWindow ε z * F t z|) := by
        refine Integrable.mono' (hwin_int.const_mul M) hmeas ?_
        filter_upwards with z
        rw [Real.norm_eq_abs, abs_abs, abs_mul,
          abs_of_nonneg (tangentWindow_nonneg ε hε z)]
        simpa only [mul_comm] using
          mul_le_mul_of_nonneg_left (hF_bd t z) (tangentWindow_nonneg ε hε z)
      calc |∫ z : Fin 2 → ℝ, tangentWindow ε z * F t z|
          = ‖∫ z : Fin 2 → ℝ, tangentWindow ε z * F t z‖ := (Real.norm_eq_abs _).symm
        _ ≤ ∫ z : Fin 2 → ℝ, ‖tangentWindow ε z * F t z‖ :=
              norm_integral_le_integral_norm _
        _ ≤ ∫ z : Fin 2 → ℝ, M * tangentWindow ε z := by
              refine integral_mono_ae hint_abs (hwin_int.const_mul M) ?_
              filter_upwards with z
              rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (tangentWindow_nonneg ε hε z)]
              simpa only [mul_comm] using
          mul_le_mul_of_nonneg_left (hF_bd t z) (tangentWindow_nonneg ε hε z)
        _ = M := by
              rw [integral_const_mul, integral_tangentWindow ε hε, mul_one]
    have hlaplace := laplace_localization_Ioc δ hδ
      (fun t => ∫ z : Fin 2 → ℝ, tangentWindow ε z * F t z) M
      hcont.continuousAt (hcont.aestronglyMeasurable.mono_measure Measure.restrict_le_self)
      hf_bd
    have hscale : Tendsto (fun N : ℝ => 2 * N) atTop atTop :=
      tendsto_id.const_mul_atTop (by norm_num : (0:ℝ) < 2)
    have hcomp := hlaplace.comp hscale
    refine hcomp.congr' ?_
    filter_upwards with N
    have : ∫ t in (0 : ℝ)..δ,
          boundaryKernel N t * (∫ z : Fin 2 → ℝ, tangentWindow ε z * F t z)
        = (2 * N) * ∫ t in (0 : ℝ)..δ,
          Real.exp (-(2 * N) * t) * (∫ z : Fin 2 → ℝ, tangentWindow ε z * F t z) := by
      have hrhs : (2 * N) * ∫ t in (0 : ℝ)..δ,
            Real.exp (-(2 * N) * t) * (∫ z : Fin 2 → ℝ, tangentWindow ε z * F t z)
          = ∫ t in (0 : ℝ)..δ, (2 * N) •
              (Real.exp (-(2 * N) * t) * (∫ z : Fin 2 → ℝ, tangentWindow ε z * F t z)) := by
        simp only [smul_eq_mul]
        rw [intervalIntegral.integral_const_mul]
      rw [hrhs]
      apply intervalIntegral.integral_congr
      intro t _
      simp only [boundaryKernel, smul_eq_mul]
      ring_nf
    exact this.symm
  · have hcont0 : Continuous (fun z : Fin 2 → ℝ => F 0 z) := by
      simpa [Function.uncurry, Function.comp_def] using
        hF.comp (continuous_const.prodMk continuous_id)
    exact tangent_window_localization (fun z => F 0 z) M hcont0 (fun z => hF_bd 0 z)

end

end Tev.L01.Continuum.Calderon
