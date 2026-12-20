import Mathlib

/-!
# СЛОЙ L02: ВОЛНОВАЯ ОГИБАЮЩАЯ ШРЁДИНГЕРА, КОММУТАТОР [x̂, p̂] И ЛОГАРИФМ ЭШЕЛБИ
Раздел 7 `TevManifestContinuum` с количественной оценкой невязки.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L02.WaveEnvelopeQM

noncomputable section

open MeasureTheory

def ParabolicEnvelopeHypothesis (ψ_tt : ℂ) : Prop := ψ_tt = 0

theorem schrodinger_exact_wave_identity
    (ψ ψ_t : ℝ → ℂ) (ψ_tt Δψ : ℂ) (ω₀ M c hbar t : ℝ)
    (hω : ω₀ ≠ 0) (hM : M ≠ 0) (hhb : hbar ≠ 0)
    (h_carrier : ω₀ = M * c ^ 2 / hbar)
    (h_d1 : ∀ s, HasDerivAt ψ (ψ_t s) s)
    (h_d2 : HasDerivAt ψ_t ψ_tt t)
    (h_wave : ∀ u_tt : ℂ,
      HasDerivAt (fun s => (ψ_t s - Complex.I * (ω₀ : ℂ) * ψ s) *
        Complex.exp (- Complex.I * (ω₀ : ℂ) * (s : ℂ))) u_tt t →
      u_tt = (c : ℂ) ^ 2 * Δψ * Complex.exp (- Complex.I * (ω₀ : ℂ) * (t : ℂ))) :
    Complex.I * (hbar : ℂ) * ψ_t t + ((hbar : ℂ) * (ω₀ : ℂ) / 2) * ψ t +
      ((hbar : ℂ) ^ 2 / (2 * (M : ℂ))) * Δψ =
      ((hbar : ℂ) / (2 * (ω₀ : ℂ))) * ψ_tt := by
  let k : ℂ := - Complex.I * (ω₀ : ℂ)
  have h_exp : ∀ s : ℝ, HasDerivAt (fun r : ℝ => Complex.exp (k * (r : ℂ)))
      (Complex.exp (k * (s : ℂ)) * k) s := by
    intro s
    have h_arg : HasDerivAt (fun r : ℝ => r • k) ((1 : ℝ) • k) s := by
      simpa using (hasDerivAt_id s).fun_smul (hasDerivAt_const s k)
    have h_fn : (fun r : ℝ => r • k) = (fun r : ℝ => k * (r : ℂ)) := by
      ext r; rw [Complex.real_smul, mul_comm]
    rw [h_fn, one_smul] at h_arg
    exact (Complex.hasDerivAt_exp (k * (s : ℂ))).comp s h_arg
  have h_coeff : HasDerivAt (fun s => ψ_t s + k * ψ s) (ψ_tt + k * ψ_t t) t :=
    h_d2.add ((h_d1 t).const_mul k)
  have h_u2_raw := h_coeff.mul (h_exp t)
  have h_fn_u' : (fun s => (ψ_t s + k * ψ s) * Complex.exp (k * (s : ℂ))) =
      (fun s => (ψ_t s - Complex.I * (ω₀ : ℂ) * ψ s) *
        Complex.exp (- Complex.I * (ω₀ : ℂ) * (s : ℂ))) := by
    ext s; dsimp [k]; ring
  have h_alg_u2 : (ψ_tt + k * ψ_t t) * Complex.exp (k * (t : ℂ)) +
      (ψ_t t + k * ψ t) * (Complex.exp (k * (t : ℂ)) * k) =
      (ψ_tt - 2 * Complex.I * (ω₀ : ℂ) * ψ_t t - (ω₀ : ℂ) ^ 2 * ψ t) *
        Complex.exp (- Complex.I * (ω₀ : ℂ) * (t : ℂ)) := by
    dsimp [k]
    have hI2 : Complex.I ^ 2 = -1 := Complex.I_sq
    calc
      (ψ_tt + -Complex.I * ↑ω₀ * ψ_t t) * Complex.exp (-Complex.I * ↑ω₀ * ↑t) +
        (ψ_t t + -Complex.I * ↑ω₀ * ψ t) * (Complex.exp (-Complex.I * ↑ω₀ * ↑t) * (-Complex.I * ↑ω₀))
        = (ψ_tt - 2 * Complex.I * ↑ω₀ * ψ_t t + Complex.I ^ 2 * ↑ω₀ ^ 2 * ψ t) *
            Complex.exp (-Complex.I * ↑ω₀ * ↑t) := by ring
      _ = (ψ_tt - 2 * Complex.I * ↑ω₀ * ψ_t t - ↑ω₀ ^ 2 * ψ t) *
            Complex.exp (-Complex.I * ↑ω₀ * ↑t) := by rw [hI2]; ring
  change HasDerivAt
    (fun s : ℝ => (ψ_t s + k * ψ s) * Complex.exp (k * (s : ℂ))) _ t at h_u2_raw
  rw [h_fn_u', h_alg_u2] at h_u2_raw
  have h_eq := h_wave _ h_u2_raw
  have h_exp_ne : Complex.exp (- Complex.I * (ω₀ : ℂ) * (t : ℂ)) ≠ 0 := Complex.exp_ne_zero _
  have h_cancel := mul_right_cancel₀ h_exp_ne h_eq
  have hω_c : (ω₀ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hω
  have hM_c : (M : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hM
  have hhb_c : (hbar : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hhb
  have h_car_c : (ω₀ : ℂ) = (M : ℂ) * (c : ℂ) ^ 2 / (hbar : ℂ) := by exact_mod_cast h_carrier
  have hc_c : (c : ℂ) ≠ 0 := by
    intro hc0
    have hω_zero : (ω₀ : ℂ) = 0 := by rw [hc0] at h_car_c; simpa using h_car_c
    exact hω_c hω_zero
  have h_step : Complex.I * (hbar : ℂ) * ψ_t t + ((hbar : ℂ) * (ω₀ : ℂ) / 2) * ψ t =
      ((hbar : ℂ) / (2 * (ω₀ : ℂ))) * ψ_tt -
        ((hbar : ℂ) / (2 * (ω₀ : ℂ))) * ((c : ℂ) ^ 2 * Δψ) := by
    rw [← h_cancel]; field_simp [hω_c]; ring
  have h_kin : ((hbar : ℂ) / (2 * (ω₀ : ℂ))) * ((c : ℂ) ^ 2 * Δψ) =
      ((hbar : ℂ) ^ 2 / (2 * (M : ℂ))) * Δψ := by
    rw [h_car_c]; field_simp [hM_c, hhb_c, hc_c]
  rw [h_step, h_kin]; ring

theorem schrodinger_parabolic_residual_bound
    (ψ ψ_t : ℝ → ℂ) (ψ_tt Δψ : ℂ) (ω₀ M c hbar t ε : ℝ)
    (hω : ω₀ ≠ 0) (hM : M ≠ 0) (hhb : hbar ≠ 0)
    (h_carrier : ω₀ = M * c ^ 2 / hbar)
    (h_d1 : ∀ s, HasDerivAt ψ (ψ_t s) s)
    (h_d2 : HasDerivAt ψ_t ψ_tt t)
    (h_wave : ∀ u_tt : ℂ,
      HasDerivAt (fun s => (ψ_t s - Complex.I * (ω₀ : ℂ) * ψ s) *
        Complex.exp (- Complex.I * (ω₀ : ℂ) * (s : ℂ))) u_tt t →
      u_tt = (c : ℂ) ^ 2 * Δψ * Complex.exp (- Complex.I * (ω₀ : ℂ) * (t : ℂ)))
    (h_slow : ‖ψ_tt‖ ≤ ε * |ω₀| * ‖ψ_t t‖) :
    ‖Complex.I * (hbar : ℂ) * ψ_t t + ((hbar : ℂ) * (ω₀ : ℂ) / 2) * ψ t +
      ((hbar : ℂ) ^ 2 / (2 * (M : ℂ))) * Δψ‖ ≤
      (ε / 2) * |hbar| * ‖ψ_t t‖ := by
  rw [schrodinger_exact_wave_identity ψ ψ_t ψ_tt Δψ ω₀ M c hbar t
    hω hM hhb h_carrier h_d1 h_d2 h_wave]
  have h_norm_coeff : ‖(hbar : ℂ) / (2 * (ω₀ : ℂ))‖ = |hbar| / (2 * |ω₀|) := by
    have h2 : (2 : ℂ) * (ω₀ : ℂ) = ((2 * ω₀ : ℝ) : ℂ) := by push_cast; ring
    rw [h2, ← Complex.ofReal_div, Complex.norm_real, Real.norm_eq_abs, abs_div,
        abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  rw [norm_mul, h_norm_coeff]
  have hω_abs : 0 < |ω₀| := abs_pos.mpr hω
  have h_coeff_nonneg : 0 ≤ |hbar| / (2 * |ω₀|) := div_nonneg (abs_nonneg hbar) (by positivity)
  calc
    (|hbar| / (2 * |ω₀|)) * ‖ψ_tt‖
      ≤ (|hbar| / (2 * |ω₀|)) * (ε * |ω₀| * ‖ψ_t t‖) :=
          mul_le_mul_of_nonneg_left h_slow h_coeff_nonneg
    _ = (ε / 2) * |hbar| * ‖ψ_t t‖ * (|ω₀| / |ω₀|) := by ring
    _ = (ε / 2) * |hbar| * ‖ψ_t t‖ * 1 := by rw [div_self (ne_of_gt hω_abs)]
    _ = (ε / 2) * |hbar| * ‖ψ_t t‖ := by ring

theorem schrodinger_parabolic_reduction
    (ψ ψ_t : ℝ → ℂ) (ψ_tt Δψ : ℂ) (ω₀ M c hbar t : ℝ)
    (hω : ω₀ ≠ 0) (hM : M ≠ 0) (hhb : hbar ≠ 0)
    (h_carrier : ω₀ = M * c ^ 2 / hbar)
    (h_d1 : ∀ s, HasDerivAt ψ (ψ_t s) s)
    (h_d2 : HasDerivAt ψ_t ψ_tt t)
    (h_wave : ∀ u_tt : ℂ,
      HasDerivAt (fun s => (ψ_t s - Complex.I * (ω₀ : ℂ) * ψ s) *
        Complex.exp (- Complex.I * (ω₀ : ℂ) * (s : ℂ))) u_tt t →
      u_tt = (c : ℂ) ^ 2 * Δψ * Complex.exp (- Complex.I * (ω₀ : ℂ) * (t : ℂ)))
    (h_parabolic : ParabolicEnvelopeHypothesis ψ_tt) :
    Complex.I * (hbar : ℂ) * ψ_t t + ((hbar : ℂ) * (ω₀ : ℂ) / 2) * ψ t =
      - ((hbar : ℂ) ^ 2 / (2 * (M : ℂ))) * Δψ := by
  have h_id := schrodinger_exact_wave_identity ψ ψ_t ψ_tt Δψ ω₀ M c hbar t
    hω hM hhb h_carrier h_d1 h_d2 h_wave
  dsimp [ParabolicEnvelopeHypothesis] at h_parabolic
  rw [h_parabolic, mul_zero] at h_id
  calc
    Complex.I * (hbar : ℂ) * ψ_t t + ((hbar : ℂ) * (ω₀ : ℂ) / 2) * ψ t
      = (Complex.I * (hbar : ℂ) * ψ_t t + ((hbar : ℂ) * (ω₀ : ℂ) / 2) * ψ t +
          ((hbar : ℂ) ^ 2 / (2 * (M : ℂ))) * Δψ) -
          ((hbar : ℂ) ^ 2 / (2 * (M : ℂ))) * Δψ := by ring
    _ = 0 - ((hbar : ℂ) ^ 2 / (2 * (M : ℂ))) * Δψ := by rw [h_id]
    _ = - ((hbar : ℂ) ^ 2 / (2 * (M : ℂ))) * Δψ := by ring

theorem canonical_commutator_exact (ψ : ℝ → ℂ) (ψ' : ℂ) (x hbar : ℝ)
    (hψ : HasDerivAt ψ ψ' x) :
    let p_op := fun (f : ℝ → ℂ) (y : ℝ) => - Complex.I * (hbar : ℂ) * deriv f y
    let x_op := fun (f : ℝ → ℂ) (y : ℝ) => (y : ℂ) * f y
    x_op (p_op ψ) x - p_op (x_op ψ) x = Complex.I * (hbar : ℂ) * ψ x := by
  intro p_op x_op
  have h_xψ : HasDerivAt (fun y : ℝ => (y : ℂ) * ψ y) ((x : ℂ) * ψ' + ψ x) x := by
    have h_sm := (hasDerivAt_id x).fun_smul hψ
    simpa only [id_eq, Complex.real_smul, one_smul] using h_sm
  dsimp [p_op, x_op]
  rw [hψ.deriv, h_xψ.deriv]; ring

theorem eshelby_crosstalk_log_integral (d R_chip : ℝ) (hd : 0 < d) (hdR : d ≤ R_chip) :
    ∫ r in d..R_chip, (1 / r ^ 3 : ℝ) * (4 * Real.pi * r ^ 2) =
      4 * Real.pi * Real.log (R_chip / d) := by
  have h_ne : ∀ r ∈ Set.uIcc d R_chip, r ≠ 0 := by
    intro r hr
    rw [Set.uIcc_of_le hdR] at hr
    linarith [hr.1]
  have h_deriv : ∀ r ∈ Set.uIcc d R_chip,
      HasDerivAt (fun x : ℝ => 4 * Real.pi * Real.log x) ((1 / r ^ 3 : ℝ) * (4 * Real.pi * r ^ 2)) r := by
    intro r hr
    have hr0 : r ≠ 0 := h_ne r hr
    have hd_log := (Real.hasDerivAt_log hr0).const_mul (4 * Real.pi)
    have h_eq : 4 * Real.pi * r⁻¹ = (1 / r ^ 3 : ℝ) * (4 * Real.pi * r ^ 2) := by
      field_simp [hr0]
    rw [h_eq] at hd_log
    exact hd_log
  have h_cont : ContinuousOn (fun r : ℝ => (1 / r ^ 3 : ℝ) * (4 * Real.pi * r ^ 2))
      (Set.uIcc d R_chip) := by
    have h_rew : (fun r : ℝ => (1 / r ^ 3 : ℝ) * (4 * Real.pi * r ^ 2)) =
        (fun r : ℝ => 4 * Real.pi / r) := by
      ext r
      by_cases hr0 : r = 0
      · subst hr0; simp
      · field_simp [hr0]
    rw [h_rew]
    exact continuousOn_const.div continuousOn_id h_ne
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable,
      ← mul_sub, Real.log_div (ne_of_gt (lt_of_lt_of_le hd hdR)) (ne_of_gt hd)]

end

end Tev.L02.WaveEnvelopeQM
