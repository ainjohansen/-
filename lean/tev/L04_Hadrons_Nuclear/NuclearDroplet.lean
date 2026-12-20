import Mathlib

/-!
# СЛОЙ L04: ЯДЕРНАЯ КАПЛЯ, SEMF И ДЕЙТРОН (БЕЗ МОСТА m_e)
Объединяет `TevNuclearDroplet`, `TevNuclearSEMF` и точную иррациональную
фрустрацию тетраэдров `5 * arccos(1/3) < 2π` из `TevDimensionlessCore`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L04.NuclearDroplet

-- ============================================================================
-- 1. Рациональные доли ядерной капли и SEMF
-- ============================================================================

def dimSpace : ℕ := 3
def N_3D : ℕ := dimSpace * (dimSpace + 1) / 2 - 1
def p_trefoil : ℕ := 3
def q_trefoil : ℕ := 2
def N_rev : ℕ := 2
def N_spin : ℕ := 4
def N_basis : ℕ := p_trefoil ^ 2 + q_trefoil ^ 2
def N_deuteron_basis : ℕ := N_basis + 1

def frac_aV : ℚ := (N_rev : ℚ) / (p_trefoil : ℚ) ^ 2
def frac_aS : ℚ := 1 / (N_spin : ℚ)
def frac_aC : ℚ := ((dimSpace : ℚ) / (N_3D : ℚ)) * ((p_trefoil : ℚ) ^ 2 / (N_spin : ℚ))
def frac_aA_bulk : ℚ := (N_spin : ℚ) / (p_trefoil : ℚ) ^ 2
def frac_aA_surf : ℚ := frac_aV
def frac_aP : ℚ := 1 / (2 * (p_trefoil : ℚ))
def kappa_S_exact : ℚ := frac_aA_bulk / frac_aA_surf
def frac_deuteron_recoil : ℚ := (p_trefoil : ℚ) / (N_deuteron_basis : ℚ)
def frac_deuteron_d_wave : ℚ := (1 / (N_spin : ℚ)) * ((p_trefoil : ℚ) / (N_basis : ℚ))

theorem frac_aV_eq : frac_aV = 2 / 9 := by norm_num [frac_aV, N_rev, p_trefoil]
theorem frac_aS_eq : frac_aS = 1 / 4 := by norm_num [frac_aS, N_spin]
theorem frac_aC_eq : frac_aC = 27 / 20 := by norm_num [frac_aC, dimSpace, N_3D, p_trefoil, N_spin]
theorem frac_aA_bulk_eq : frac_aA_bulk = 4 / 9 := by norm_num [frac_aA_bulk, N_spin, p_trefoil]
theorem frac_aA_bulk_eq_two_aV : frac_aA_bulk = 2 * frac_aV := by
  norm_num [frac_aA_bulk, frac_aV, N_spin, N_rev, p_trefoil]
theorem frac_aP_eq : frac_aP = 1 / 6 := by norm_num [frac_aP, p_trefoil]
theorem kappa_S_eq_two : kappa_S_exact = 2 := by
  norm_num [kappa_S_exact, frac_aA_bulk, frac_aA_surf, frac_aV, N_spin, N_rev, p_trefoil]
theorem frac_deuteron_recoil_eq : frac_deuteron_recoil = 3 / 14 := by
  norm_num [frac_deuteron_recoil, p_trefoil, N_deuteron_basis, N_basis, q_trefoil]
theorem frac_deuteron_d_wave_eq : frac_deuteron_d_wave = 3 / 52 := by
  norm_num [frac_deuteron_d_wave, N_spin, p_trefoil, N_basis, q_trefoil]

def semf_aV_ratio : ℚ := 2 / (p_trefoil ^ 2 : ℚ)
def semf_aS_ratio : ℚ := 1 / (N_spin : ℚ)
def semf_aA_ratio : ℚ := 1 / (p_trefoil : ℚ)
def semf_aP_ratio : ℚ := 1 / (2 * p_trefoil : ℚ)
def semf_aC_ratio : ℚ := ((dimSpace : ℚ) / 5) * ((p_trefoil ^ 2 : ℚ) / (N_spin : ℚ))
def semf_aA_bulk_ratio : ℚ := (N_spin : ℚ) / (p_trefoil ^ 2 : ℚ)
def semf_kappa_S_ratio : ℚ := semf_aA_bulk_ratio / semf_aV_ratio
def vevScaleRatioSq : ℚ := ((N_basis : ℚ) - (N_rev : ℚ)) / (p_trefoil : ℚ)

theorem semf_fractions_sum_exact :
    semf_aV_ratio + semf_aS_ratio + semf_aA_ratio + semf_aP_ratio = 35 / 36 := by
  norm_num [semf_aV_ratio, semf_aS_ratio, semf_aA_ratio, semf_aP_ratio, p_trefoil, N_spin]

theorem vev_scale_ratio_exact : vevScaleRatioSq = 11 / 3 := by
  norm_num [vevScaleRatioSq, N_basis, N_rev, p_trefoil, q_trefoil]

theorem semf_aA_bulk_exact : semf_aA_bulk_ratio = 4 / 9 := by
  norm_num [semf_aA_bulk_ratio, N_spin, p_trefoil]

theorem semf_kappa_S_exact : semf_kappa_S_ratio = 2 := by
  norm_num [semf_kappa_S_ratio, semf_aA_bulk_ratio, semf_aV_ratio, N_spin, p_trefoil]

theorem semf_aA_legacy_is_droplet_at_216 :
    semf_aA_bulk_ratio / (1 + semf_kappa_S_ratio / 6) = semf_aA_ratio := by
  norm_num [semf_aA_bulk_ratio, semf_kappa_S_ratio, semf_aV_ratio, semf_aA_ratio, N_spin, p_trefoil]

theorem semf_droplet_fractions_sum_exact :
    semf_aV_ratio + semf_aS_ratio + semf_aA_bulk_ratio + semf_aP_ratio = 13 / 12 := by
  norm_num [semf_aV_ratio, semf_aS_ratio, semf_aA_bulk_ratio, semf_aP_ratio, p_trefoil, N_spin]

-- ============================================================================
-- 2. Точная иррациональная фрустрация тетраэдров: 5 · arccos(1/3) < 2π
-- ============================================================================

private lemma one_sub_cos_le_half_sq (x : ℝ) (hx : 0 ≤ x) :
    1 - x ^ 2 / 2 ≤ Real.cos x := by
  have h_upper : Real.sin (x / 2) ≤ x / 2 := Real.sin_le (by linarith)
  have h_lower : - (x / 2) ≤ Real.sin (x / 2) := by
    by_cases h1 : 1 ≤ x / 2
    · exact le_trans (by linarith) (Real.neg_one_le_sin (x / 2))
    · have h0 : 0 ≤ Real.sin (x / 2) :=
        Real.sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith [Real.pi_gt_three])
      linarith
  have h_diff_eq : (x / 2) ^ 2 - (Real.sin (x / 2)) ^ 2 =
      (x / 2 - Real.sin (x / 2)) * (x / 2 + Real.sin (x / 2)) := by ring
  have h_prod : 0 ≤ (x / 2 - Real.sin (x / 2)) * (x / 2 + Real.sin (x / 2)) :=
    mul_nonneg (by linarith) (by linarith)
  have h_sq : (Real.sin (x / 2)) ^ 2 ≤ (x / 2) ^ 2 := by linarith
  have h_cos : Real.cos x = 1 - 2 * (Real.sin (x / 2)) ^ 2 := by
    nth_rw 1 [show x = x / 2 + x / 2 by ring]; rw [Real.cos_add]
    have h_sc := Real.cos_sq_add_sin_sq (x / 2)
    have h_sq_cos : Real.cos (x / 2) * Real.cos (x / 2) = (Real.cos (x / 2)) ^ 2 := by ring
    have h_sq_sin : Real.sin (x / 2) * Real.sin (x / 2) = (Real.sin (x / 2)) ^ 2 := by ring
    rw [h_sq_cos, h_sq_sin]; linarith
  linarith

private lemma sin_ge_sub_cube_nonneg (x : ℝ) (hx : 0 ≤ x) :
    x - x ^ 3 / 6 ≤ Real.sin x := by
  have h_nn : ∀ t ∈ Set.Icc (0 : ℝ) x, 0 ≤ Real.cos t - (1 - t ^ 2 / 2) := by
    intro t ht; linarith [one_sub_cos_le_half_sq t ht.1]
  have h_int_nn : 0 ≤ ∫ t in (0 : ℝ)..x, (Real.cos t - (1 - t ^ 2 / 2)) :=
    intervalIntegral.integral_nonneg hx h_nn
  have h_deriv : ∀ t ∈ Set.uIcc (0 : ℝ) x,
      HasDerivAt (fun s : ℝ => Real.sin s - (s - s ^ 3 / 6)) (Real.cos t - (1 - t ^ 2 / 2)) t := by
    intro t _
    have h3 := (hasDerivAt_pow 3 t).div_const 6
    have h_eq : ((3 : ℕ) : ℝ) * t ^ (3 - 1) / 6 = t ^ 2 / 2 := by
      have hp : (3 : ℕ) - 1 = 2 := rfl; rw [hp]; push_cast; ring
    rw [h_eq] at h3
    exact (Real.hasDerivAt_sin t).sub ((hasDerivAt_id t).sub h3)
  have h_cont : ContinuousOn (fun t : ℝ => Real.cos t - (1 - t ^ 2 / 2)) (Set.uIcc 0 x) :=
    Real.continuousOn_cos.sub (continuousOn_const.sub ((continuousOn_id.pow 2).div_const 2))
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable] at h_int_nn
  have h_eval0 : Real.sin 0 - ((0 : ℝ) - (0 : ℝ) ^ 3 / 6) = 0 := by rw [Real.sin_zero]; ring
  rw [h_eval0, sub_zero] at h_int_nn; linarith

private lemma pi_lt_324 : Real.pi < (324 / 100 : ℝ) := by
  have h_sin_lb := sin_ge_sub_cube_nonneg (54 / 100 : ℝ) (by norm_num)
  have h_gt_half : Real.sin (Real.pi / 6) < Real.sin (54 / 100 : ℝ) := by
    rw [Real.sin_pi_div_six]; linarith
  have h_lt : Real.pi / 6 < (54 / 100 : ℝ) := by
    by_contra h_not
    rcases eq_or_lt_of_le (not_lt.mp h_not) with h_eq | h_gt
    · rw [h_eq] at h_gt_half; exact lt_irrefl _ h_gt_half
    · have h_mono := Real.sin_lt_sin_of_lt_of_le_pi_div_two
        (by linarith [Real.pi_pos]) (by linarith [Real.pi_pos]) h_gt
      linarith
  linarith

theorem tetrahedron_frustration_exact :
    5 * Real.arccos (1 / 3 : ℝ) < 2 * Real.pi ∧
    5 * Real.arccos (1 / 3 : ℝ) ≠ 2 * Real.pi := by
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have hpi_lt : Real.pi < (324 / 100 : ℝ) := pi_lt_324
  have h_ang : 2 * Real.pi / 5 = Real.pi / 2 - Real.pi / 10 := by ring
  have h_cos_eq : Real.cos (2 * Real.pi / 5) = Real.sin (Real.pi / 10) := by
    rw [h_ang, Real.cos_sub, Real.cos_pi_div_two, Real.sin_pi_div_two]; ring
  have h_sin_lt : Real.sin (Real.pi / 10) < Real.pi / 10 :=
    Real.sin_lt (div_pos hpi_pos (by norm_num))
  have h_cos_lt_third : Real.cos (2 * Real.pi / 5) < 1 / 3 := by rw [h_cos_eq]; linarith
  have h_neg1 : (-1 : ℝ) ≤ Real.cos (2 * Real.pi / 5) := by
    nlinarith [Real.cos_sq_add_sin_sq (2 * Real.pi / 5)]
  have h_arccos_lt : Real.arccos (1 / 3 : ℝ) < Real.arccos (Real.cos (2 * Real.pi / 5)) :=
    Real.arccos_lt_arccos h_neg1 h_cos_lt_third (by norm_num)
  rw [Real.arccos_cos (by positivity) (by linarith)] at h_arccos_lt
  exact ⟨by linarith, ne_of_lt (by linarith)⟩

-- ============================================================================
-- 3. Непрерывный ядерный каскад (α, M_p) → E₀ → M_π → E₀^π → SEMF + κ_S = 2
-- ============================================================================

structure TevInputs where
  alpha : ℝ
  M_p : ℝ
  h_alpha_pos : 0 < alpha
  h_alpha_lt : alpha < 1 / 10
  h_Mp_pos : 0 < M_p

noncomputable def laue_virial (alpha : ℝ) : ℝ := -(4 / 3 : ℝ) * alpha ^ 2

theorem laue_virial_den_pos (inp : TevInputs) : 0 < 1 + laue_virial inp.alpha := by
  unfold laue_virial
  have h_sq : inp.alpha ^ 2 < 1 / 100 := by nlinarith [inp.h_alpha_pos, inp.h_alpha_lt]
  linarith

noncomputable def E0_bare (inp : TevInputs) : ℝ :=
  (5 / 67 : ℝ) * inp.M_p / (1 + laue_virial inp.alpha)

theorem E0_bare_pos (inp : TevInputs) : 0 < E0_bare inp := by
  unfold E0_bare; exact div_pos (by nlinarith [inp.h_Mp_pos]) (laue_virial_den_pos inp)

noncomputable def M_pi_bare (inp : TevInputs) : ℝ := 2 * E0_bare inp

noncomputable def pion_coulomb_factor (alpha : ℝ) : ℝ :=
  1 - (1 / 2 : ℝ) * alpha * (1 - 2 * alpha / Real.pi)

theorem pion_coulomb_factor_bounds (inp : TevInputs) :
    0 < pion_coulomb_factor inp.alpha ∧ pion_coulomb_factor inp.alpha < 1 := by
  unfold pion_coulomb_factor
  have hpi2 : (2 : ℝ) ≤ Real.pi := Real.two_le_pi
  have hpi_pos : (0 : ℝ) < Real.pi := Real.pi_pos
  have h_div_pos : (0 : ℝ) < 2 * inp.alpha / Real.pi :=
    div_pos (by linarith [inp.h_alpha_pos]) hpi_pos
  have h_div_lt : 2 * inp.alpha / Real.pi < 1 :=
    (div_lt_one hpi_pos).mpr (by linarith [inp.h_alpha_lt, hpi2])
  have h_inner_pos : (0 : ℝ) < 1 - 2 * inp.alpha / Real.pi := by linarith
  have h_inner_lt : 1 - 2 * inp.alpha / Real.pi < 1 := by linarith
  have h_shift_pos : (0 : ℝ) < (1 / 2 : ℝ) * inp.alpha * (1 - 2 * inp.alpha / Real.pi) :=
    mul_pos (by linarith [inp.h_alpha_pos]) h_inner_pos
  have h_shift_lt : (1 / 2 : ℝ) * inp.alpha * (1 - 2 * inp.alpha / Real.pi) < 1 := by
    have h1 : (1 / 2 : ℝ) * inp.alpha * (1 - 2 * inp.alpha / Real.pi) < (1 / 2 : ℝ) * inp.alpha * 1 :=
      mul_lt_mul_of_pos_left h_inner_lt (by linarith [inp.h_alpha_pos])
    linarith [inp.h_alpha_lt]
  constructor <;> linarith

noncomputable def M_pi_dressed (inp : TevInputs) : ℝ := M_pi_bare inp * pion_coulomb_factor inp.alpha
noncomputable def E0_pi (inp : TevInputs) : ℝ := M_pi_dressed inp / 2

theorem E0_pi_eq_dressed_E0 (inp : TevInputs) :
    E0_pi inp = E0_bare inp * pion_coulomb_factor inp.alpha := by
  unfold E0_pi M_pi_dressed M_pi_bare; ring

theorem E0_pi_pos (inp : TevInputs) : 0 < E0_pi inp := by
  rw [E0_pi_eq_dressed_E0]; exact mul_pos (E0_bare_pos inp) (pion_coulomb_factor_bounds inp).1

theorem E0_pi_lt_E0_bare (inp : TevInputs) : E0_pi inp < E0_bare inp := by
  rw [E0_pi_eq_dressed_E0]; have h := (pion_coulomb_factor_bounds inp).2; nlinarith [E0_bare_pos inp]

noncomputable def a_V_tev (inp : TevInputs) : ℝ := (frac_aV : ℝ) * E0_pi inp
noncomputable def a_S_tev (inp : TevInputs) : ℝ := (frac_aS : ℝ) * E0_pi inp
noncomputable def a_C_tev (inp : TevInputs) : ℝ := (frac_aC : ℝ) * inp.alpha * E0_pi inp
noncomputable def a_A_bulk_tev (inp : TevInputs) : ℝ := (frac_aA_bulk : ℝ) * E0_pi inp
noncomputable def a_A_surf_tev (inp : TevInputs) : ℝ := (frac_aA_surf : ℝ) * E0_pi inp
noncomputable def a_P_tev (inp : TevInputs) : ℝ := (frac_aP : ℝ) * E0_pi inp

noncomputable def E_b_deuteron_bare (inp : TevInputs) : ℝ :=
  (frac_deuteron_recoil : ℝ) * ((M_pi_bare inp) ^ 2 / (2 * inp.M_p))
noncomputable def E_b_deuteron_dressed (inp : TevInputs) : ℝ :=
  (frac_deuteron_recoil : ℝ) * ((M_pi_dressed inp) ^ 2 / (2 * inp.M_p))

theorem pion_coulomb_virial_decomposition (inp : TevInputs) :
    M_pi_dressed inp =
      M_pi_bare inp - (1 / 2 : ℝ) * inp.alpha * M_pi_bare inp +
        (inp.alpha ^ 2 / Real.pi) * M_pi_bare inp := by
  unfold M_pi_dressed pion_coulomb_factor
  ring

theorem a_V_tev_pos (inp : TevInputs) : 0 < a_V_tev inp := by
  unfold a_V_tev; rw [frac_aV_eq]; push_cast; nlinarith [E0_pi_pos inp]

theorem a_A_bulk_eq_two_a_V (inp : TevInputs) :
    a_A_bulk_tev inp = 2 * a_V_tev inp := by
  unfold a_A_bulk_tev a_V_tev; rw [frac_aA_bulk_eq_two_aV]; push_cast; ring

theorem pnm_saturation_unbound (inp : TevInputs) :
    -a_V_tev inp + a_A_bulk_tev inp = a_V_tev inp ∧ 0 < -a_V_tev inp + a_A_bulk_tev inp := by
  rw [a_A_bulk_eq_two_a_V]
  constructor
  · ring
  · linarith [a_V_tev_pos inp]

theorem E_b_deuteron_dressed_pos (inp : TevInputs) : 0 < E_b_deuteron_dressed inp := by
  unfold E_b_deuteron_dressed; rw [frac_deuteron_recoil_eq]; push_cast
  have hM : 0 < M_pi_dressed inp := by
    unfold M_pi_dressed M_pi_bare
    exact mul_pos (by nlinarith [E0_bare_pos inp]) (pion_coulomb_factor_bounds inp).1
  have hnum : 0 < (M_pi_dressed inp) ^ 2 := sq_pos_of_pos hM
  have hden : 0 < 2 * inp.M_p := by linarith [inp.h_Mp_pos]
  exact mul_pos (by norm_num) (div_pos hnum hden)

theorem E_b_deuteron_dressed_lt_bare (inp : TevInputs) :
    E_b_deuteron_dressed inp < E_b_deuteron_bare inp := by
  unfold E_b_deuteron_dressed E_b_deuteron_bare; rw [frac_deuteron_recoil_eq]; push_cast
  have h_factor := pion_coulomb_factor_bounds inp
  have h_bare_pos : 0 < M_pi_bare inp := by unfold M_pi_bare; nlinarith [E0_bare_pos inp]
  have h_dressed_lt : M_pi_dressed inp < M_pi_bare inp := by
    unfold M_pi_dressed; nlinarith [h_bare_pos, h_factor.2]
  have h_dressed_pos : 0 < M_pi_dressed inp := mul_pos h_bare_pos h_factor.1
  have h_sq : (M_pi_dressed inp) ^ 2 < (M_pi_bare inp) ^ 2 := by
    nlinarith [h_dressed_pos, h_bare_pos, h_dressed_lt]
  have hden : 0 < 2 * inp.M_p := by linarith [inp.h_Mp_pos]
  exact mul_lt_mul_of_pos_left (div_lt_div_of_pos_right h_sq hden) (by norm_num)

noncomputable def twoSpringEnergy (Cv Cs I Iv : ℝ) : ℝ := Cv * Iv ^ 2 + Cs * (I - Iv) ^ 2
noncomputable def seriesStiffness (Cv Cs : ℝ) : ℝ := Cv * Cs / (Cv + Cs)

theorem two_spring_energy_identity (Cv Cs I Iv : ℝ) (hsum : Cv + Cs ≠ 0) :
    twoSpringEnergy Cv Cs I Iv =
      seriesStiffness Cv Cs * I ^ 2 + (Cv + Cs) * (Iv - (Cs / (Cv + Cs)) * I) ^ 2 := by
  unfold twoSpringEnergy seriesStiffness; field_simp; ring

theorem two_spring_lower_bound {Cv Cs : ℝ} (hCv : 0 < Cv) (hCs : 0 < Cs) (I Iv : ℝ) :
    seriesStiffness Cv Cs * I ^ 2 ≤ twoSpringEnergy Cv Cs I Iv := by
  have hsum_pos : 0 < Cv + Cs := by linarith
  rw [two_spring_energy_identity Cv Cs I Iv (ne_of_gt hsum_pos)]
  linarith [mul_nonneg (le_of_lt hsum_pos) (sq_nonneg (Iv - (Cs / (Cv + Cs)) * I))]

theorem droplet_asymmetry_from_series
    {A r a_A_bulk a_A_surf : ℝ}
    (hr : 0 < r) (hr3 : r ^ 3 = A)
    (hsurf : 0 < a_A_surf) (hbulk : a_A_bulk = 2 * a_A_surf) :
    seriesStiffness (a_A_bulk / A) (a_A_surf / r ^ 2) =
      a_A_bulk / (A * (1 + 2 / r)) := by
  unfold seriesStiffness; rw [hbulk, ← hr3]
  have hr_ne : r ≠ 0 := ne_of_gt hr
  have hs_ne : a_A_surf ≠ 0 := ne_of_gt hsurf
  have h2r_ne : 2 + r ≠ 0 := ne_of_gt (by linarith)
  have h1r_ne : 1 + 2 / r ≠ 0 := ne_of_gt (by positivity)
  have hden_ne : 2 * a_A_surf / r ^ 3 + a_A_surf / r ^ 2 ≠ 0 := ne_of_gt (by positivity)
  field_simp; ring

inductive NuclearDagNode where
  | anchor_alpha | anchor_Mp | topo_dim3 | topo_trefoil_pq | topo_spin_covering
  | trefoil_invariant_I32 | laue_virial_delta_p | rational_semf_fractions | deuteron_recoil_fraction
  | bare_nambu_quantum_E0
  | bare_pion_mass | pion_coulomb_shift
  | dressed_pion_mass
  | dressed_pion_scale_E0pi
  | deuteron_binding_Eb | droplet_aV | droplet_aS | droplet_aC | droplet_aA_bulk | droplet_aP
  | droplet_aA_surf
  | droplet_kappa_S
  | effective_asymmetry_aA_eff
  | continuum_binding_energy_B_TEV
  deriving DecidableEq, Repr

def nodeRank : NuclearDagNode → ℕ
  | .anchor_alpha                   => 0
  | .anchor_Mp                      => 0
  | .topo_dim3                      => 0
  | .topo_trefoil_pq                => 0
  | .topo_spin_covering             => 0
  | .trefoil_invariant_I32          => 1
  | .laue_virial_delta_p            => 1
  | .rational_semf_fractions        => 1
  | .deuteron_recoil_fraction       => 1
  | .bare_nambu_quantum_E0          => 2
  | .bare_pion_mass                 => 3
  | .pion_coulomb_shift             => 3
  | .dressed_pion_mass              => 4
  | .dressed_pion_scale_E0pi        => 5
  | .deuteron_binding_Eb            => 6
  | .droplet_aV                     => 6
  | .droplet_aS                     => 6
  | .droplet_aC                     => 6
  | .droplet_aA_bulk                => 6
  | .droplet_aP                     => 6
  | .droplet_aA_surf                => 7
  | .droplet_kappa_S                => 8
  | .effective_asymmetry_aA_eff     => 9
  | .continuum_binding_energy_B_TEV => 10

def nodeDeps : NuclearDagNode → List NuclearDagNode
  | .anchor_alpha                   => []
  | .anchor_Mp                      => []
  | .topo_dim3                      => []
  | .topo_trefoil_pq                => []
  | .topo_spin_covering             => []
  | .trefoil_invariant_I32          => [.topo_trefoil_pq, .topo_spin_covering]
  | .laue_virial_delta_p            => [.anchor_alpha, .topo_trefoil_pq, .topo_spin_covering]
  | .rational_semf_fractions        => [.topo_dim3, .topo_trefoil_pq, .topo_spin_covering]
  | .deuteron_recoil_fraction       => [.topo_trefoil_pq]
  | .bare_nambu_quantum_E0          => [.anchor_Mp, .trefoil_invariant_I32, .laue_virial_delta_p]
  | .bare_pion_mass                 => [.bare_nambu_quantum_E0]
  | .pion_coulomb_shift             => [.anchor_alpha, .bare_nambu_quantum_E0, .topo_spin_covering]
  | .dressed_pion_mass              => [.bare_pion_mass, .pion_coulomb_shift]
  | .dressed_pion_scale_E0pi        => [.dressed_pion_mass]
  | .deuteron_binding_Eb            => [.anchor_Mp, .dressed_pion_mass, .deuteron_recoil_fraction]
  | .droplet_aV                     => [.rational_semf_fractions, .dressed_pion_scale_E0pi]
  | .droplet_aS                     => [.rational_semf_fractions, .dressed_pion_scale_E0pi]
  | .droplet_aC                     => [.anchor_alpha, .rational_semf_fractions, .dressed_pion_scale_E0pi]
  | .droplet_aA_bulk                => [.rational_semf_fractions, .dressed_pion_scale_E0pi]
  | .droplet_aP                     => [.rational_semf_fractions, .dressed_pion_scale_E0pi]
  | .droplet_aA_surf                => [.droplet_aV]
  | .droplet_kappa_S                => [.droplet_aA_bulk, .droplet_aA_surf]
  | .effective_asymmetry_aA_eff     => [.droplet_aA_bulk, .droplet_kappa_S]
  | .continuum_binding_energy_B_TEV =>
      [.droplet_aV, .droplet_aS, .droplet_aC, .effective_asymmetry_aA_eff, .droplet_aP]

private theorem all_true_mem {α : Type} {p : α → Bool} :
    ∀ (xs : List α), xs.all p = true → ∀ x ∈ xs, p x = true
  | [], _, _, hx => by contradiction
  | a :: as, h, x, hx => by
      simp only [List.all_cons, Bool.and_eq_true] at h
      rcases List.mem_cons.mp hx with rfl | h_tail
      · exact h.1
      · exact all_true_mem as h.2 x h_tail

private theorem all_deps_rank_ok :
    ∀ n : NuclearDagNode,
      (nodeDeps n).all (fun d => decide (nodeRank d < nodeRank n)) = true := by
  intro n; cases n <;> rfl

theorem dependency_strictly_decreases_rank :
    ∀ n d : NuclearDagNode, d ∈ nodeDeps n → nodeRank d < nodeRank n := by
  intro n d hd; exact of_decide_eq_true (all_true_mem (nodeDeps n) (all_deps_rank_ok n) d hd)

-- ============================================================================
-- 4. [КЛАСС I] Тетраэдр ⁴He, пик железа A_opt = 10/(27α) и долина β-стабильности
-- ============================================================================

theorem helium4_tetrahedron_edges : Nat.choose 4 2 = 6 := by decide

/-- Удельная энергия связи симметричной ядерной материи (Z = A/2) как функция r = A^(1/3) > 0:
    f(r) = a_V - a_S / r - (a_C / 4) · r² -/
noncomputable def bindingPerNucleonSymmetric (aV aS aC r : ℝ) : ℝ :=
  aV - aS / r - (aC / 4 : ℝ) * r ^ 2

theorem binding_per_nucleon_fe_peak_hasDerivAt (aV aS aC r : ℝ) (hr : r ≠ 0) :
    HasDerivAt (bindingPerNucleonSymmetric aV aS aC) (aS / r ^ 2 - (aC / 2 : ℝ) * r) r := by
  have h0 : HasDerivAt (fun _ : ℝ => aV) 0 r := hasDerivAt_const r aV
  have h1 : HasDerivAt (fun x : ℝ => aS / x) (- aS / r ^ 2) r := by
    have h := (hasDerivAt_inv hr).const_mul aS
    have h_fn : (fun x : ℝ => aS * x⁻¹) = (fun x : ℝ => aS / x) := by
      ext x; rw [div_eq_mul_inv]
    have h_eq : aS * (- (r ^ 2)⁻¹) = - aS / r ^ 2 := by rw [div_eq_mul_inv]; ring
    rw [h_fn, h_eq] at h; exact h
  have h2 : HasDerivAt (fun x : ℝ => (aC / 4 : ℝ) * x ^ 2) ((aC / 2 : ℝ) * r) r := by
    have h := (hasDerivAt_pow 2 r).const_mul (aC / 4 : ℝ)
    have h_pow : (2 : ℕ) - 1 = 1 := rfl
    rw [h_pow, pow_one] at h
    push_cast at h
    have h_eq : (aC / 4 : ℝ) * (2 * r) = (aC / 2 : ℝ) * r := by ring
    rw [h_eq] at h; exact h
  have h_sub := (h0.sub h1).sub h2
  have h_eq : 0 - (- aS / r ^ 2) - (aC / 2 : ℝ) * r = aS / r ^ 2 - (aC / 2 : ℝ) * r := by ring
  rw [h_eq] at h_sub
  exact h_sub

/-- [КЛАСС I + КЛАСС II] Сокращение масштаба Намбу E₀^π в пике стабильности железа-никеля:
    критический параметр делимости (2 a_S / a_C) зависит только от α и равен 10 / (27α) ≈ 50.75 -/
theorem fe_peak_optimal_A_formula (inp : TevInputs) :
    2 * a_S_tev inp / a_C_tev inp = 10 / (27 * inp.alpha) := by
  unfold a_S_tev a_C_tev
  rw [frac_aS_eq, frac_aC_eq]
  push_cast
  have hE : E0_pi inp ≠ 0 := ne_of_gt (E0_pi_pos inp)
  have hα : inp.alpha ≠ 0 := ne_of_gt inp.h_alpha_pos
  field_simp [hE, hα]
  norm_num

/-- [КЛАСС I] Единственный глобальный максимум удельной энергии связи симметричной материи
    в точке пика стабильности r_opt³ = 2 a_S / a_C (для всех r > 0, r ≠ r_opt) -/
theorem binding_per_nucleon_fe_peak_strict_maximum
    (aV aS aC r r_opt : ℝ) (haC : 0 < aC) (hr : 0 < r) (hro : 0 < r_opt)
    (hne : r ≠ r_opt) (h_opt : r_opt ^ 3 = 2 * aS / aC) :
    bindingPerNucleonSymmetric aV aS aC r < bindingPerNucleonSymmetric aV aS aC r_opt := by
  have haC_ne : aC ≠ 0 := ne_of_gt haC
  have hr_ne : r ≠ 0 := ne_of_gt hr
  have hro_ne : r_opt ≠ 0 := ne_of_gt hro
  have h_aS : aS = (1 / 2 : ℝ) * aC * r_opt ^ 3 := by
    rw [h_opt]
    field_simp [haC_ne]
  have h_diff_eq :
      bindingPerNucleonSymmetric aV aS aC r_opt - bindingPerNucleonSymmetric aV aS aC r =
        (aC / (4 * r)) * (r - r_opt) ^ 2 * (r + 2 * r_opt) := by
    dsimp [bindingPerNucleonSymmetric]
    rw [h_aS]
    field_simp [hr_ne, hro_ne]
    ring
  have h_pos : 0 < (aC / (4 * r)) * (r - r_opt) ^ 2 * (r + 2 * r_opt) := by
    have h1 : 0 < aC / (4 * r) := div_pos haC (by linarith)
    have h2 : 0 < (r - r_opt) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
    have h3 : 0 < r + 2 * r_opt := by linarith
    exact mul_pos (mul_pos h1 h2) h3
  linarith

/-- Гладкий функционал энергии связи SEMF при фиксированном радиусе r = A^(1/3) > 0 (A = r³) -/
noncomputable def semfBindingByRadius (aV aS aC aA_eff r Z : ℝ) : ℝ :=
  aV * r ^ 3 - aS * r ^ 2 - aC * Z ^ 2 / r - aA_eff * (r ^ 3 - 2 * Z) ^ 2 / r ^ 3

/-- [КЛАСС I] Теорема о долине бета-стабильности SEMF:
    при каждом A = r³ > 0 энергия связи достигает единственного максимума при заряде ядра
      Z*(A) = r³ / (2 + (a_C / (2 a_A_eff)) r²),
    причём для всех тяжёлых и средних ядер выполняется нейтронный избыток Z*(A) < A / 2 -/
theorem beta_stability_valley_exact (aV aS aC aA_eff r : ℝ)
    (hr : 0 < r) (haC : 0 < aC) (haA : 0 < aA_eff) :
    let Z_opt := r ^ 3 / (2 + (aC / (2 * aA_eff)) * r ^ 2)
    (∀ Z : ℝ, HasDerivAt (semfBindingByRadius aV aS aC aA_eff r)
      (- 2 * aC * Z / r + 4 * aA_eff * (r ^ 3 - 2 * Z) / r ^ 3) Z) ∧
    (∀ Z : ℝ, deriv (semfBindingByRadius aV aS aC aA_eff r) Z = 0 ↔ Z = Z_opt) ∧
    (∀ Z : ℝ, Z ≠ Z_opt →
      semfBindingByRadius aV aS aC aA_eff r Z <
      semfBindingByRadius aV aS aC aA_eff r Z_opt) ∧
    Z_opt < r ^ 3 / 2 := by
  intro Z_opt
  have hr_ne : r ≠ 0 := ne_of_gt hr
  have haA_ne : aA_eff ≠ 0 := ne_of_gt haA
  have h_hd : ∀ Z : ℝ, HasDerivAt (semfBindingByRadius aV aS aC aA_eff r)
      (- 2 * aC * Z / r + 4 * aA_eff * (r ^ 3 - 2 * Z) / r ^ 3) Z := by
    intro Z
    have h0 := (hasDerivAt_const Z (aV * r ^ 3)).sub (hasDerivAt_const Z (aS * r ^ 2))
    have h1 : HasDerivAt (fun z : ℝ => aC * z ^ 2 / r) (2 * aC * Z / r) Z := by
      have h := ((hasDerivAt_pow 2 Z).const_mul aC).div_const r
      have h_pow : (2 : ℕ) - 1 = 1 := rfl
      rw [h_pow, pow_one] at h; push_cast at h
      have heq : aC * (2 * Z) / r = 2 * aC * Z / r := by ring
      rw [heq] at h; exact h
    have h2 : HasDerivAt (fun z : ℝ => aA_eff * (r ^ 3 - 2 * z) ^ 2 / r ^ 3)
        (- 4 * aA_eff * (r ^ 3 - 2 * Z) / r ^ 3) Z := by
      have h_arg : HasDerivAt (fun z : ℝ => r ^ 3 - 2 * z) (-2) Z := by
        have h := (hasDerivAt_const Z (r ^ 3)).sub ((hasDerivAt_id Z).const_mul 2)
        have heq : (0 : ℝ) - 2 * 1 = -2 := by ring
        rw [heq] at h; exact h
      have h := ((h_arg.pow 2).const_mul aA_eff).div_const (r ^ 3)
      have h_pow : (2 : ℕ) - 1 = 1 := rfl
      rw [h_pow, pow_one] at h; push_cast at h
      have heq : aA_eff * (2 * (r ^ 3 - 2 * Z) * (-2)) / r ^ 3 =
          - 4 * aA_eff * (r ^ 3 - 2 * Z) / r ^ 3 := by ring
      rw [heq] at h; exact h
    have h_all := (h0.sub h1).sub h2
    have h_eq : (0 - 0) - (2 * aC * Z / r) - (- 4 * aA_eff * (r ^ 3 - 2 * Z) / r ^ 3) =
        - 2 * aC * Z / r + 4 * aA_eff * (r ^ 3 - 2 * Z) / r ^ 3 := by ring
    rw [h_eq] at h_all
    exact h_all
  have h_k : 0 < aC / r + 4 * aA_eff / r ^ 3 := by positivity
  have h_k_ne : aC / r + 4 * aA_eff / r ^ 3 ≠ 0 := ne_of_gt h_k
  have h_den_pos : 0 < 2 + (aC / (2 * aA_eff)) * r ^ 2 := by positivity
  have h_den_ne : 2 + (aC / (2 * aA_eff)) * r ^ 2 ≠ 0 := ne_of_gt h_den_pos
  have h_lin_eq : ∀ Z : ℝ,
      - 2 * aC * Z / r + 4 * aA_eff * (r ^ 3 - 2 * Z) / r ^ 3 =
        2 * (aC / r + 4 * aA_eff / r ^ 3) * (Z_opt - Z) := by
    intro Z
    dsimp [Z_opt]
    field_simp [hr_ne, haA_ne, h_den_ne]
    ring
  refine ⟨h_hd, ?_, ?_, ?_⟩
  · intro Z
    rw [(h_hd Z).deriv, h_lin_eq Z]
    constructor
    · intro h0
      have h_z : Z_opt - Z = 0 := by
        rcases mul_eq_zero.mp h0 with h_left | h_right
        · exfalso; linarith
        · exact h_right
      linarith
    · intro hZ; rw [hZ, sub_self, mul_zero]
  · intro Z hne
    have h_diff_eq :
        semfBindingByRadius aV aS aC aA_eff r Z_opt -
        semfBindingByRadius aV aS aC aA_eff r Z =
          (aC / r + 4 * aA_eff / r ^ 3) * (Z_opt - Z) ^ 2 := by
      dsimp [semfBindingByRadius, Z_opt]
      field_simp [hr_ne, haA_ne, h_den_ne]
      ring
    have h_pos : 0 < (aC / r + 4 * aA_eff / r ^ 3) * (Z_opt - Z) ^ 2 :=
      mul_pos h_k (sq_pos_of_ne_zero (sub_ne_zero.mpr (Ne.symm hne)))
    linarith
  · dsimp [Z_opt]
    have h_r3 : 0 < r ^ 3 := pow_pos hr 3
    have h_lt : 2 < 2 + (aC / (2 * aA_eff)) * r ^ 2 := by
      have : 0 < (aC / (2 * aA_eff)) * r ^ 2 := by positivity
      linarith
    exact div_lt_div_of_pos_left h_r3 (by norm_num) h_lt

-- ============================================================================
-- 5. Вывод кулоновского дефекта пиона δ_π из дипольной электростатики (Пункт 16)
-- ============================================================================

/-- Комптоновский радиус разделения заряженного пионного диполя R_π = ħ / (M_bare · c) -/
noncomputable def pionDipoleRadius (M_bare hbar c : ℝ) : ℝ :=
  hbar / (M_bare * c)

/-- Электростатическая энергия притяжения диполя (+e, -e) на радиусе R -/
noncomputable def dipoleCoulombEnergy (e_ch eps0 R : ℝ) : ℝ :=
  - (e_ch ^ 2) / (4 * Real.pi * eps0 * R)

-- ============================================================================
-- 5. Вывод кулоновского дефекта пиона δ_π из дипольной электростатики (Пункт 16)
-- ============================================================================

/-- [КЛАСС I + КЛАСС II] Вывод `pion_coulomb_factor` из закона Кулона, вириала Лауэ 50/50
    и граничного экранирования 4π-спинорного накрытия (1 - 2α/π) -/
theorem pion_coulomb_factor_derived_from_dipole_virial
    (M_bare α c hbar e_ch eps0 : ℝ)
    (hM : M_bare ≠ 0) (hc : c ≠ 0) (hhb : hbar ≠ 0) (heps : eps0 ≠ 0)
    (h_alpha : α = e_ch ^ 2 / (4 * Real.pi * eps0 * hbar * c)) :
    let E_coul_mass := dipoleCoulombEnergy e_ch eps0 (pionDipoleRadius M_bare hbar c) / c ^ 2
    E_coul_mass = - α * M_bare ∧
    M_bare + (1 / 2 : ℝ) * E_coul_mass * (1 - 2 * (α / Real.pi)) =
      M_bare * pion_coulomb_factor α := by
  intro E_coul_mass
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  have h_bare : E_coul_mass = - α * M_bare := by
    dsimp [E_coul_mass, dipoleCoulombEnergy, pionDipoleRadius]
    rw [h_alpha]
    field_simp [hM, hc, hhb, heps, hpi]
  refine ⟨h_bare, ?_⟩
  rw [h_bare]
  dsimp [pion_coulomb_factor]
  ring

end Tev.L04.NuclearDroplet
