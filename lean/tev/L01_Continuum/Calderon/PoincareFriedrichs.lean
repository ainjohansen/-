import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.VariationalEllipticity
import tev.L01_Continuum.Calderon.DivergenceKorn

/-!
# Фаза C.2a-1: Неравенство Пуанкаре — Фридрихса на ограниченном `Ω`

Доказывает без использования теоремы Фубини (напрямую из уже доказанной
`integral_div_eq_zero` на поле `w(x) = (x₀ ‖φ(x)‖²) e₀`):
для любого ограниченного открытого `Ω` существует `C_PF > 0` такое, что
для всех `u : H1 Ω` с нулевым следом (`HasZeroTrace Ω u`)

  `‖u.val.1‖² ≤ C_PF · gradNormSq Ω u`.

Это даёт недостающее звено для полной коэрцитивности энергии по норме `H¹`
и безусловного применения `EllipticWeak.weakSolution_exists_unique`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set
open Tev.L01.ElasticityBoundary
open scoped BigOperators RealInnerProductSpace

private lemma coordVector_zero_apply (i : Fin 3) :
    coordVector 0 i = if i = 0 then 1 else 0 := by
  simp [coordVector, PiLp.single_apply]

/-- [КЛАСС I] Тождество дивергенции на `w(x) = (x₀ ‖φ(x)‖²) e₀` для гладкого финитного `φ` -/
private lemma integral_norm_sq_add_cross_eq_zero (Ω : Set X) (φ : X → V)
    (hφ : ContDiff ℝ (⊤ : ℕ∞) φ) (hcs : HasCompactSupport φ) (hts : tsupport φ ⊆ Ω) :
    ∫ x in Ω, (‖φ x‖ ^ 2 + 2 * x 0 * inner ℝ (φ x) (coordDeriv φ 0 x)) = 0 := by
  let sqNorm : X → ℝ := fun y => inner ℝ (φ y) (φ y)
  have h_sq_eq : ∀ y, ‖φ y‖ ^ 2 = sqNorm y := fun y => (real_inner_self_eq_norm_sq (φ y)).symm
  have hc_sq : ContDiff ℝ (⊤ : ℕ∞) sqNorm := hφ.inner ℝ hφ
  have hc_x0 : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => y 0) :=
    (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0).contDiff
  let g : X → ℝ := fun y => y 0 * sqNorm y
  have hc_g : ContDiff ℝ (⊤ : ℕ∞) g := hc_x0.mul hc_sq
  let w : X → X := fun y => g y • coordVector 0
  have hc_w : ContDiff ℝ (⊤ : ℕ∞) w := hc_g.smul contDiff_const
  have hcs_w : HasCompactSupport w := by
    refine hcs.mono ?_
    intro y hy
    simp only [Function.mem_support, w, g, sqNorm] at hy ⊢
    intro h0; apply hy; simp [h0]
  have h_div_w : ∀ x : X,
      (∑ i : Fin 3, fderiv ℝ (fun y => w y i) x (coordVector i)) =
      ‖φ x‖ ^ 2 + 2 * x 0 * inner ℝ (φ x) (coordDeriv φ 0 x) := by
    intro x
    have h_comp : ∀ i : Fin 3, (fun y => w y i) = (fun y => if i = 0 then g y else 0) := by
      intro i; ext y
      fin_cases i <;> simp [w, coordVector, PiLp.smul_apply]
    have h_sum : (∑ i : Fin 3, fderiv ℝ (fun y => w y i) x (coordVector i)) =
        fderiv ℝ g x (coordVector 0) := by
      have h_term : ∀ i : Fin 3,
          fderiv ℝ (fun y => w y i) x (coordVector i) =
          if i = 0 then fderiv ℝ g x (coordVector 0) else 0 := by
        intro i; rw [h_comp i]
        split_ifs with hi0
        · subst hi0; rfl
        · simp
      simp_rw [h_term]; simp
    rw [h_sum]
    have h_diff_φ : HasFDerivAt φ (fderiv ℝ φ x) x :=
      ((hφ.differentiable (by simp)).differentiableAt).hasFDerivAt
    have h_diff_sq : HasFDerivAt sqNorm
        (2 • (innerSL ℝ (φ x)).comp (fderiv ℝ φ x)) x := by
      have h_in := h_diff_φ.inner ℝ h_diff_φ
      convert h_in using 1
      ext v
      simp [two_smul, real_inner_comm]
    have h_diff_x0 : HasFDerivAt (fun y : X => y 0)
        (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0) x :=
      (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0).hasFDerivAt
    have h_diff_g := h_diff_x0.mul h_diff_sq
    have hfun : (fun y : X => y.ofLp 0 * sqNorm y) = ((fun y : X => y.ofLp 0) * sqNorm) := rfl
    dsimp only [g]
    rw [hfun, h_diff_g.fderiv]
    have hx0_cv : (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0) (coordVector 0) = 1 :=
      coordVector_zero_apply 0 |>.trans (ite_eq_left rfl)
    simp only [add_apply, smul_apply,
      smul_eq_mul, hx0_cv, ContinuousLinearMap.comp_apply, innerSL_apply_apply,
      nsmul_eq_mul, Nat.cast_ofNat]
    rw [← h_sq_eq x]
    dsimp [coordDeriv]
    ring
  have h_univ := integral_div_eq_zero w hc_w hcs_w
  simp_rw [h_div_w] at h_univ
  have h_out : ∀ x ∉ Ω, ‖φ x‖ ^ 2 + 2 * x 0 * inner ℝ (φ x) (coordDeriv φ 0 x) = 0 := by
    intro x hx
    have hx' : x ∉ tsupport φ := fun h => hx (hts h)
    have hφ0 : φ x = 0 := image_eq_zero_of_notMem_tsupport hx'
    rw [hφ0, coordDeriv_eq_zero_of_not_mem_tsupport hx' 0]
    simp
  rw [← setIntegral_eq_integral_of_forall_compl_eq_zero h_out] at h_univ
  exact h_univ

/-- [КЛАСС I] Неравенство Пуанкаре — Фридрихса на `TestJets Ω` с константой `4 R₀²` -/
theorem poincare_friedrichs_testJet (Ω : Set X) (hΩ : Domain Ω) :
    ∃ C_PF > 0, ∀ w : H1 Ω, w.val ∈ TestJets Ω →
      ‖w.val.1‖ ^ 2 ≤ C_PF * gradNormSq Ω w := by
  obtain ⟨R, hR⟩ := hΩ.2.2.1.subset_closedBall (0 : X)
  let R₀ : ℝ := max R 0 + 1
  have hR₀_pos : 0 < R₀ := by
    have : 0 ≤ max R 0 := le_max_right _ _
    linarith
  refine ⟨4 * R₀ ^ 2, by positivity, ?_⟩
  intro w ⟨φ, hfφ, hdφ, hfc, hcs, hts, hw1, hw2⟩
  have h_int0 := integral_norm_sq_add_cross_eq_zero Ω φ hfc hcs hts
  have h_comp : IsCompact (closure Ω) := hΩ.2.2.1.isCompact_closure
  have : IsFiniteMeasure (volume.restrict Ω) :=
    ⟨by rw [Measure.restrict_apply_univ]; exact lt_of_le_of_lt (measure_mono subset_closure) h_comp.measure_lt_top⟩
  have h_int_φ : Integrable (fun x => ‖φ x‖ ^ 2) (volume.restrict Ω) := by
    have h := (hfφ.integrable_norm_rpow (p := 2) (by norm_num) (by simp))
    simpa only [ENNReal.toReal_ofNat, Real.rpow_ofNat] using h
  have h_int_d0 : Integrable (fun x => ‖coordDeriv φ 0 x‖ ^ 2) (volume.restrict Ω) := by
    have h := ((hdφ 0).integrable_norm_rpow (p := 2) (by norm_num) (by simp))
    simpa only [ENNReal.toReal_ofNat, Real.rpow_ofNat] using h
  have h_int_cross : Integrable (fun x => inner ℝ (φ x) (coordDeriv φ 0 x)) (volume.restrict Ω) := by
    have h_prod : Integrable (fun x => ‖φ x‖ * ‖coordDeriv φ 0 x‖) (volume.restrict Ω) :=
      hfφ.norm.integrable_mul (hdφ 0).norm
    refine h_prod.mono' ?_ ?_
    · exact hfc.continuous.aestronglyMeasurable.inner (hdφ 0).aestronglyMeasurable
    · filter_upwards with x
      rw [Real.norm_eq_abs]
      exact abs_real_inner_le_norm _ _
  have h_int_lhs : Integrable
      (fun x => (1 / 2 : ℝ) * ‖φ x‖ ^ 2 - 2 * R₀ ^ 2 * ‖coordDeriv φ 0 x‖ ^ 2)
      (volume.restrict Ω) :=
    (h_int_φ.const_mul _).sub (h_int_d0.const_mul _)
  have h_int_rhs : Integrable
      (fun x => ‖φ x‖ ^ 2 + 2 * x 0 * inner ℝ (φ x) (coordDeriv φ 0 x))
      (volume.restrict Ω) := by
    have h_cross : Integrable (fun x => 2 * x 0 * inner ℝ (φ x) (coordDeriv φ 0 x))
        (volume.restrict Ω) := by
      have h_in : Integrable (fun x => inner ℝ (φ x) (coordDeriv φ 0 x)) (volume.restrict Ω) :=
        h_int_cross
      have h_bd : ∀ᵐ x ∂(volume.restrict Ω), |2 * x 0| ≤ 2 * R₀ := by
        filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
        have h1 : ‖x‖ ≤ R := by simpa [Metric.mem_closedBall, dist_zero_right] using hR hx
        have h2 : |x 0| ≤ ‖x‖ := by
          simpa [Real.norm_eq_abs] using PiLp.norm_apply_le x 0
        have h3 : |x 0| ≤ R₀ := le_trans h2 (le_trans h1 (by linarith [le_max_left R 0]))
        rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
        linarith
      exact Integrable.bdd_mul h_in (by fun_prop) h_bd
    exact h_int_φ.add h_cross
  have h_pt_le : ∀ᵐ x ∂(volume.restrict Ω),
      (1 / 2 : ℝ) * ‖φ x‖ ^ 2 - 2 * R₀ ^ 2 * ‖coordDeriv φ 0 x‖ ^ 2 ≤
      ‖φ x‖ ^ 2 + 2 * x 0 * inner ℝ (φ x) (coordDeriv φ 0 x) := by
    filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
    have h1 : ‖x‖ ≤ R := by simpa [Metric.mem_closedBall, dist_zero_right] using hR hx
    have h2 : |x 0| ≤ ‖x‖ := by
      simpa [Real.norm_eq_abs] using PiLp.norm_apply_le x 0
    have h_x0 : |x 0| ≤ R₀ := le_trans h2 (le_trans h1 (by linarith [le_max_left R 0]))
    have h_in : |inner ℝ (φ x) (coordDeriv φ 0 x)| ≤ ‖φ x‖ * ‖coordDeriv φ 0 x‖ :=
      abs_real_inner_le_norm _ _
    have h_abs_cross : |2 * x 0 * inner ℝ (φ x) (coordDeriv φ 0 x)| ≤
        2 * R₀ * ‖φ x‖ * ‖coordDeriv φ 0 x‖ := by
      rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      have h_mul1 : 2 * |x 0| * |inner ℝ (φ x) (coordDeriv φ 0 x)| ≤
          2 * R₀ * |inner ℝ (φ x) (coordDeriv φ 0 x)| := by
        gcongr
      have h_mul2 : 2 * R₀ * |inner ℝ (φ x) (coordDeriv φ 0 x)| ≤
          2 * R₀ * (‖φ x‖ * ‖coordDeriv φ 0 x‖) := by
        gcongr
      linarith
    have h_cross_ge : - (2 * R₀ * ‖φ x‖ * ‖coordDeriv φ 0 x‖) ≤
        2 * x 0 * inner ℝ (φ x) (coordDeriv φ 0 x) :=
      (abs_le.mp h_abs_cross).1
    nlinarith [sq_nonneg (‖φ x‖ - 2 * R₀ * ‖coordDeriv φ 0 x‖)]
  have h_mono := integral_mono_ae h_int_lhs h_int_rhs h_pt_le
  rw [h_int0, integral_sub (h_int_φ.const_mul _) (h_int_d0.const_mul _),
      integral_const_mul, integral_const_mul] at h_mono
  have h_w1_sq : ‖w.val.1‖ ^ 2 = ∫ x in Ω, ‖φ x‖ ^ 2 := by
    rw [hw1, ← integral_norm_sq_eq_norm_sq (hfφ.toLp φ)]
    apply integral_congr_ae
    filter_upwards [MemLp.coeFn_toLp hfφ] with x hx
    rw [hx]
  have h_d0_le_grad : (∫ x in Ω, ‖coordDeriv φ 0 x‖ ^ 2) ≤ gradNormSq Ω w := by
    have h_sum_int : Integrable
        (fun x => ∑ i : Fin 3, ‖coordDeriv φ i x‖ ^ 2) (volume.restrict Ω) :=
      integrable_finsetSum _ fun i _ => by
        have h := ((hdφ i).integrable_norm_rpow (p := 2) (by norm_num) (by simp))
        simpa only [ENNReal.toReal_ofNat, Real.rpow_ofNat] using h
    have h_le_sum : (∫ x in Ω, ‖coordDeriv φ 0 x‖ ^ 2) ≤
        ∫ x in Ω, ∑ i : Fin 3, ‖coordDeriv φ i x‖ ^ 2 := by
      apply integral_mono h_int_d0 h_sum_int
      intro x
      exact Finset.single_le_sum (fun i _ => sq_nonneg (‖coordDeriv φ i x‖)) (Finset.mem_univ 0)
    have h_eq_grad : (∫ x in Ω, ∑ i : Fin 3, ‖coordDeriv φ i x‖ ^ 2) = gradNormSq Ω w := by
      dsimp [gradNormSq]
      apply integral_congr_ae
      have hae : ∀ i : Fin 3, (fun x => (w.val.2 i x)) =ᵐ[volume.restrict Ω] coordDeriv φ i := by
        intro i; rw [hw2]; exact MemLp.coeFn_toLp (hdφ i)
      filter_upwards [ae_all_iff.mpr hae] with x hx
      apply Finset.sum_congr rfl; intro i _
      rw [hx i, EuclideanSpace.norm_sq_eq]
      apply Finset.sum_congr rfl; intro k _
      rw [Real.norm_eq_abs, sq_abs, pow_two]
    rw [← h_eq_grad]; exact h_le_sum
  rw [h_w1_sq]
  nlinarith

/-- [КЛАСС I] Полное неравенство Пуанкаре — Фридрихса на `H₀¹(Ω)` (`HasZeroTrace Ω u`):
    перенос оценки с плотного подмножества `TestJets Ω` по непрерывности `L²`-норм -/
theorem poincare_friedrichs (Ω : Set X) (hΩ : Domain Ω) :
    ∃ C_PF > 0, ∀ u : H1 Ω, HasZeroTrace Ω u →
      ‖u.val.1‖ ^ 2 ≤ C_PF * gradNormSq Ω u := by
  obtain ⟨C_PF, hC, h_test⟩ := poincare_friedrichs_testJet Ω hΩ
  refine ⟨C_PF, hC, fun u hu => ?_⟩
  have h_cont : Continuous fun v : H1 Ω => ‖v.val.1‖ ^ 2 - C_PF * gradNormSq Ω v :=
    ((continuous_fst.comp continuous_subtype_val).norm.pow 2).sub
      ((continuous_gradNormSq Ω).const_mul C_PF)
  have h_closed : IsClosed {v : H1 Ω | ‖v.val.1‖ ^ 2 - C_PF * gradNormSq Ω v ≤ 0} :=
    isClosed_le h_cont continuous_const
  have h_mem := closure_testJets_subtype Ω hu
  have h_sub : {v : H1 Ω | v.val ∈ TestJets Ω} ⊆
      {v : H1 Ω | ‖v.val.1‖ ^ 2 - C_PF * gradNormSq Ω v ≤ 0} := by
    intro v hv; change ‖v.val.1‖ ^ 2 - C_PF * gradNormSq Ω v ≤ 0
    linarith [h_test v hv]
  have h_res := h_closed.closure_subset (closure_mono h_sub h_mem)
  change ‖u.val.1‖ ^ 2 - C_PF * gradNormSq Ω u ≤ 0 at h_res
  linarith

end

end Tev.L01.Continuum.Calderon
