import Mathlib
import Mathlib.Analysis.Fourier.RiemannLebesgueLemma

/-!
# Осцилляторные интегралы и лемма Римана--Лебега

Интегралы вида ∫ f(s)·cos(M·s) ds при M → ∞ и вспомогательные оценки для CGO-аналитики ветки
Calderon. Максимальное число тактов задаётся проектом в lakefile.toml, локально не переопределяется.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

noncomputable section
open MeasureTheory Filter
open scoped Topology FourierTransform

namespace Tev.L01.Continuum.Calderon

/-- Вещественная форма леммы Римана--Лебега для косинуса:
для интегрируемой `f : ℝ → ℝ` интеграл `∫ f(s) cos(M s) ds` стремится к нулю при `M → ∞`. -/
theorem tendsto_integral_mul_cos_atTop (f : ℝ → ℝ) (hf : Integrable f) :
    Tendsto (fun M : ℝ => ∫ s, f s * Real.cos (M * s)) atTop (nhds 0) := by
  have hRL := Real.tendsto_integral_exp_smul_cocompact (f := fun x : ℝ => (f x : ℂ))
  have hle : atTop ≤ cocompact ℝ := by
    intro s hs
    rw [Metric.mem_cocompact_iff_closedBall_compl_subset (0 : ℝ)] at hs
    obtain ⟨r, hr⟩ := hs
    rcases le_or_gt 0 r with hr0 | hr0
    · filter_upwards [eventually_ge_atTop (r + 1)] with N hN
      apply hr
      rw [Set.mem_compl_iff, Metric.mem_closedBall, dist_zero_right, Real.norm_eq_abs,
        abs_of_nonneg (by linarith), not_le]
      linarith
    · filter_upwards [eventually_ge_atTop 0] with N hN
      apply hr
      rw [Set.mem_compl_iff, Metric.mem_closedBall, dist_zero_right, Real.norm_eq_abs,
        abs_of_nonneg hN, not_le]
      linarith
  have hw' : Tendsto (fun N : ℝ => N / (2 * Real.pi)) atTop atTop :=
    tendsto_id.atTop_div_const (by positivity)
  have hw : Tendsto (fun N : ℝ => N / (2 * Real.pi)) atTop (cocompact ℝ) :=
    hw'.mono_right hle
  have h0 := hRL.comp hw
  have h0re : Tendsto
      (fun N : ℝ => (∫ v : ℝ, 𝐞 (-(v * (N / (2 * Real.pi)))) • (f v : ℂ)).re)
      atTop (𝓝 0) :=
    ((by fun_prop : Continuous fun z : ℂ => z.re).tendsto 0).comp h0
  convert h0re using 1
  · ext N
    have hre : (∫ v : ℝ, 𝐞 (-(v * (N / (2 * Real.pi)))) • (f v : ℂ)).re
        = ∫ v : ℝ, (𝐞 (-(v * (N / (2 * Real.pi)))) • (f v : ℂ)).re :=
      (integral_re (by
        simpa only [smul_eq_mul] using
          hf.ofReal.bdd_mul (c := 1)
            (by fun_prop : AEStronglyMeasurable
              (fun x : ℝ => (𝐞 (-(x * (N / (2 * Real.pi)))) : ℂ)) volume)
            (by simp))).symm
    rw [hre]
    apply integral_congr_ae
    · apply ae_of_all; intro x
      change f x * Real.cos (N * x) = ((𝐞 (-(x * (N / (2 * Real.pi)))) : ℂ) * (f x : ℂ)).re
      have harg : -(x * (N / (2 * Real.pi))) = -(x * N) / (2 * Real.pi) := by ring
      rw [harg]
      have hchar : (𝐞 (-(x * N) / (2 * Real.pi)) : ℂ) =
          Complex.exp (-(x * N) * Complex.I) := by
        rw [Real.fourierChar_apply]
        congr 1
        push_cast
        field_simp [Real.pi_ne_zero]
      rw [hchar]
      have hexp : Complex.exp (-(x * N) * Complex.I) =
          (Real.cos (x * N) : ℂ) - (Real.sin (x * N) : ℂ) * Complex.I := by
        rw [Complex.exp_mul_I]
        push_cast
        rw [Complex.cos_neg, Complex.sin_neg]
        ring
      rw [hexp]
      have hprod : ((Real.cos (x * N) : ℂ) - (Real.sin (x * N) : ℂ) * Complex.I) * (f x : ℂ)
          = (f x * Real.cos (x * N) : ℂ) - (f x * Real.sin (x * N) : ℂ) * Complex.I := by
        push_cast
        ring
      rw [hprod]
      simp only [Complex.sub_re, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
        Complex.ofReal_im, Complex.I_re, Complex.I_im, mul_one, mul_zero, sub_zero, zero_sub]
      rw [mul_comm N x]
      ring

end Tev.L01.Continuum.Calderon
