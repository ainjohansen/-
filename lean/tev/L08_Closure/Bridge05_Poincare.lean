import Mathlib
import tev.L01_Continuum.Calderon.PoincareFriedrichs
import tev.L01_Continuum.Calderon.DirichletSolvability

/-!
# Мост S2.5: ядро неравенства Пуанкаре–Фридрихса

Настоящая аналитическая часть (без Lp-типов ядра): для непрерывной `g`
`(∫_a^b g)² ≤ (b−a)·∫_a^b g²` (Коши–Шварц для интервального интеграла),
и, как следствие ФТОК, для `F` с `F a = 0`:
`(F x)² ≤ (x−a)·∫_a^x (F')²`.

Это основа Пуанкаре для финитных функций, которую затем переносим на `H1 Ω`.

## Статус S2.5 и S2.7

Полные 3D-результаты уже доказаны вне этого моста (повторно не доказывать):

* S2.5 (Пуанкаре–Фридрихс): `Tev.L01.Continuum.Calderon.poincare_friedrichs`
  (и `poincare_friedrichs_testJet`) в
  `L01_Continuum/Calderon/PoincareFriedrichs.lean`;
* S2.7 (оператор следа): `Tev.L01.Continuum.Calderon.linearTrace`,
  `linearTrace_surjective`, `ker_linearTrace`, `linearTrace_eq_zero_iff` в
  `L01_Continuum/Calderon/DirichletSolvability.lean`.

Приватные алиасы ниже --- компиляционная проверка, что эти ссылки не устарели.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.header false
set_option linter.style.haveILetI false
set_option linter.unusedSimpArgs false

open Set MeasureTheory intervalIntegral

namespace Tev.L08.Bridge.Poincare

/-- Коши–Шварц для интервального интеграла непрерывной `g`:
    `(∫_a^b g)² ≤ (b−a)·∫_a^b g²`. -/
theorem sq_integral_le (a b : ℝ) (hab : a ≤ b) (g : ℝ → ℝ) (hg : Continuous g) :
    (∫ t in a..b, g t) ^ 2 ≤ (b - a) * ∫ t in a..b, g t ^ 2 := by
  rw [intervalIntegral.integral_of_le hab, intervalIntegral.integral_of_le hab]
  have hgabs : Continuous fun t => |g t| := hg.abs
  haveI : IsFiniteMeasure (volume.restrict (Set.Ioc a b)) :=
    ⟨by rw [Measure.restrict_apply_univ, Real.volume_Ioc]; simp⟩
  obtain ⟨C, hC⟩ := isCompact_Icc.exists_bound_of_continuousOn hgabs.continuousOn
  have hmemg : MemLp (fun t => |g t|) 2 (volume.restrict (Set.Ioc a b)) := by
    refine MemLp.of_bound hgabs.aestronglyMeasurable C ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht
    have := hC t (Set.Ioc_subset_Icc_self ht)
    simpa using this
  have hmem1 : MemLp (fun _ : ℝ => (1:ℝ)) 2 (volume.restrict (Set.Ioc a b)) := memLp_const 1
  have hH := integral_mul_le_Lp_mul_Lq_of_nonneg (μ := volume.restrict (Set.Ioc a b))
      (p := 2) (q := 2) Real.HolderConjugate.two_two
      (ae_of_all _ (fun _ => zero_le_one)) (ae_of_all _ (fun _ => abs_nonneg _)) hmem1 hmemg
  simp only [one_mul] at hH
  have h1 : ∫ t, (1:ℝ) ^ (2:ℝ) ∂(volume.restrict (Set.Ioc a b)) = b - a := by
    rw [MeasureTheory.integral_const]
    simp only [Real.one_rpow, smul_eq_mul, mul_one]
    change (volume.restrict (Set.Ioc a b) Set.univ).toReal = b - a
    rw [Measure.restrict_apply_univ, Real.volume_Ioc, ENNReal.toReal_ofReal (by linarith)]
  have h2 : ∫ t, |g t| ^ (2:ℝ) ∂(volume.restrict (Set.Ioc a b))
      = ∫ t, g t ^ (2:ℝ) ∂(volume.restrict (Set.Ioc a b)) := by
    apply MeasureTheory.integral_congr_ae
    filter_upwards with t
    rw [Real.rpow_two, Real.rpow_two, sq_abs]
  have hQ : 0 ≤ ∫ t, |g t| ∂(volume.restrict (Set.Ioc a b)) := integral_nonneg (fun t => abs_nonneg _)
  have habs : |∫ t, g t ∂(volume.restrict (Set.Ioc a b))|
      ≤ ∫ t, |g t| ∂(volume.restrict (Set.Ioc a b)) := abs_integral_le_integral_abs
  have hsq1 : (∫ t, g t ∂(volume.restrict (Set.Ioc a b))) ^ 2
      ≤ (∫ t, |g t| ∂(volume.restrict (Set.Ioc a b))) ^ 2 := by
    obtain ⟨h1', h2'⟩ := abs_le.mp habs
    exact sq_le_sq' h1' h2'
  have hA : ((b - a) ^ (1 / 2 : ℝ)) ^ 2 = b - a := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith : (0:ℝ) ≤ b - a),
      show (1 / 2 : ℝ) * ((2:ℕ):ℝ) = 1 by norm_num, Real.rpow_one]
  have hnonneg : 0 ≤ ∫ t, g t ^ (2:ℝ) ∂(volume.restrict (Set.Ioc a b)) :=
    integral_nonneg (fun t => by rw [Real.rpow_two]; exact sq_nonneg _)
  have hB : ((∫ t, g t ^ (2:ℝ) ∂(volume.restrict (Set.Ioc a b))) ^ (1 / 2 : ℝ)) ^ 2
      = ∫ t, g t ^ (2:ℝ) ∂(volume.restrict (Set.Ioc a b)) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hnonneg,
      show (1 / 2 : ℝ) * ((2:ℕ):ℝ) = 1 by norm_num, Real.rpow_one]
  have hRHSid : ((∫ t, (1:ℝ) ^ (2:ℝ) ∂(volume.restrict (Set.Ioc a b))) ^ (1 / 2 : ℝ)
        * (∫ t, |g t| ^ (2:ℝ) ∂(volume.restrict (Set.Ioc a b))) ^ (1 / 2 : ℝ)) ^ 2
      = (b - a) * ∫ t, g t ^ (2:ℝ) ∂(volume.restrict (Set.Ioc a b)) := by
    rw [mul_pow, h1, h2, hA, hB]
  have hsq : (∫ t, |g t| ∂(volume.restrict (Set.Ioc a b))) ^ 2
      ≤ (b - a) * ∫ t, g t ^ (2:ℝ) ∂(volume.restrict (Set.Ioc a b)) := by
    rw [← hRHSid]
    exact pow_le_pow_left₀ hQ hH 2
  have hconv : ∫ t, g t ^ (2:ℕ) ∂(volume.restrict (Set.Ioc a b))
      = ∫ t, g t ^ (2:ℝ) ∂(volume.restrict (Set.Ioc a b)) := by
    apply MeasureTheory.integral_congr_ae
    filter_upwards with t
    rw [Real.rpow_two]
  rw [hconv]
  exact hsq1.trans hsq

/-- Следствие ФТОК: для `F` с `F a = 0` и непрерывной `F'`, `(F x)² ≤ (x−a)·∫_a^x (F')²`
    при `a ≤ x`. -/
theorem sq_le_of_deriv (a x : ℝ) (hax : a ≤ x) (F F' : ℝ → ℝ)
    (hF : ∀ t, HasDerivAt F (F' t) t) (hF' : Continuous F') (hFa : F a = 0) :
    (F x) ^ 2 ≤ (x - a) * ∫ t in a..x, F' t ^ 2 := by
  have hFTC : ∫ t in a..x, F' t = F x := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hF t) (hF'.intervalIntegrable a x),
      hFa, sub_zero]
  have hCS := sq_integral_le a x hax F' hF'
  rwa [hFTC] at hCS

/-! ### Компиляционные ссылки на закрытые S2.5 и S2.7 (private, в манифест не идут) -/

set_option linter.defProp false

private def poincare_friedrichs_3d := @Tev.L01.Continuum.Calderon.poincare_friedrichs
private def poincare_friedrichs_testJet_3d :=
  @Tev.L01.Continuum.Calderon.poincare_friedrichs_testJet
private def linearTrace_surjective_3d :=
  @Tev.L01.Continuum.Calderon.linearTrace_surjective
private def linearTrace_ker_3d := @Tev.L01.Continuum.Calderon.ker_linearTrace
private def linearTrace_eq_zero_iff_3d :=
  @Tev.L01.Continuum.Calderon.linearTrace_eq_zero_iff

end Tev.L08.Bridge.Poincare

