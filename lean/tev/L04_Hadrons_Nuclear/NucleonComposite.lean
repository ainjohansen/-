import Mathlib
import tev.L02_Topology_Quantum.CliffordTorus

/-!
# СЛОЙ L04: НУКЛОННЫЙ СЕКТОР И СОСТАВНОЙ НЕЙТРОН
Объединяет `TevNucleon`, `TevNeutronComposite` и ограничение странности барионов
вдоль осей репера Френе — Серре из `TevFrenetS3Falsification`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L04.NucleonComposite

noncomputable section

def antinodes_p : ℕ := 3
def windings_q : ℕ := 2
def spinor_revolutions : ℕ := 2
def spinor_dim : ℕ := 4
def N_3D : ℕ := 5

def chargeRadius (lambda_p : ℝ) : ℝ := (spinor_revolutions * windings_q : ℝ) * lambda_p
def massRadius (lambda_p : ℝ) : ℝ := (antinodes_p : ℝ) * lambda_p
def nucleonFormFactor : ℚ := (antinodes_p : ℚ) / (spinor_revolutions * windings_q : ℚ)

theorem charge_radius_exact (lambda_p : ℝ) : chargeRadius lambda_p = 4 * lambda_p := by
  dsimp [chargeRadius, spinor_revolutions, windings_q]; norm_num

theorem mass_radius_exact (lambda_p : ℝ) : massRadius lambda_p = 3 * lambda_p := by
  dsimp [massRadius, antinodes_p]

theorem nucleon_form_factor_exact : nucleonFormFactor = 3 / 4 := by
  dsimp [nucleonFormFactor, antinodes_p, spinor_revolutions, windings_q]; norm_num

theorem radius_ratio_identity (lambda_p : ℝ) (h : lambda_p ≠ 0) :
    massRadius lambda_p / chargeRadius lambda_p = 3 / 4 := by
  dsimp [massRadius, chargeRadius, antinodes_p, spinor_revolutions, windings_q]
  calc (3 : ℝ) * lambda_p / ((2 * 2 : ℝ) * lambda_p)
      = (3 / 4 : ℝ) * (lambda_p / lambda_p) := by ring
    _ = (3 / 4 : ℝ) * 1 := by rw [div_self h]
    _ = 3 / 4 := by ring

def massSplitCoeff : ℚ := nucleonFormFactor / (spinor_dim : ℚ)
theorem mass_split_coeff_exact : massSplitCoeff = 3 / 16 := by
  dsimp [massSplitCoeff, spinor_dim]; rw [nucleon_form_factor_exact]; norm_num

def deltaMnp (Mp α : ℝ) : ℝ := (massSplitCoeff : ℝ) * α * Mp * (1 + α / Real.pi)
theorem neutron_heavier_than_proton (Mp α : ℝ) (hMp : 0 < Mp) (hα : 0 < α) :
    0 < deltaMnp Mp α := by
  dsimp [deltaMnp]
  have hC : (0 : ℝ) < (massSplitCoeff : ℝ) := by rw [mass_split_coeff_exact]; norm_num
  have h_bracket : 0 < 1 + α / Real.pi := by have := Real.pi_pos; positivity
  positivity

def purcellFactor : ℚ := 1 / nucleonFormFactor
theorem purcell_factor_exact : purcellFactor = 4 / 3 := by
  dsimp [purcellFactor]; rw [nucleon_form_factor_exact]; norm_num

def purcellLifetimeShift (tau_beam α : ℝ) : ℝ := tau_beam * ((purcellFactor : ℝ) * α)
def tauBottle (tau_beam α : ℝ) : ℝ := tau_beam - purcellLifetimeShift tau_beam α

theorem tau_bottle_strictly_less (tau_beam α : ℝ) (htau : 0 < tau_beam) (hα : 0 < α) :
    tauBottle tau_beam α < tau_beam := by
  dsimp [tauBottle, purcellLifetimeShift]
  have hP : (purcellFactor : ℝ) = 4 / 3 := by rw [purcell_factor_exact]; norm_num
  rw [hP]
  linarith [show 0 < tau_beam * ((4 / 3 : ℝ) * α) by positivity]

/-- Точное время жизни нейтрона в ловушке через ускорение распада Парселла Γ_bottle = Γ_beam (1 + (4/3)α) -/
def purcellLifetimeExact (tau_beam α : ℝ) : ℝ :=
  tau_beam / (1 + (purcellFactor : ℝ) * α)

/-- [КЛАСС I] Производная точного времени жизни Парселла при α = 0 равна -(4/3)τ_beam -/
theorem purcell_exact_hasDerivAt_zero (tau_beam : ℝ) :
    HasDerivAt (purcellLifetimeExact tau_beam) (- (4 / 3 : ℝ) * tau_beam) 0 := by
  have hP : (purcellFactor : ℝ) = 4 / 3 := by rw [purcell_factor_exact]; norm_num
  have h_fn : purcellLifetimeExact tau_beam =
      fun α : ℝ => tau_beam * (1 + (4 / 3 : ℝ) * α)⁻¹ := by
    ext α; dsimp [purcellLifetimeExact]; rw [hP, div_eq_mul_inv]
  rw [h_fn]
  have h_den : HasDerivAt (fun α : ℝ => 1 + (4 / 3 : ℝ) * α) (4 / 3 : ℝ) 0 := by
    have h := (hasDerivAt_const (0 : ℝ) (1 : ℝ)).add ((hasDerivAt_id (0 : ℝ)).const_mul (4 / 3 : ℝ))
    have heq : (0 : ℝ) + (4 / 3 : ℝ) * 1 = 4 / 3 := by ring
    rw [heq] at h; exact h
  have h_inv := (h_den.inv (by norm_num : 1 + (4 / 3 : ℝ) * 0 ≠ 0)).const_mul tau_beam
  have h_val : tau_beam * (- (4 / 3 : ℝ) / (1 + (4 / 3 : ℝ) * 0) ^ 2) = - (4 / 3 : ℝ) * tau_beam := by
    norm_num; ring
  rw [h_val] at h_inv
  exact h_inv

/-- [КЛАСС I] Двусторонняя оценка точности линейной формулы Парселла для всех α ≥ 0:
    τ_beam (1 - (4/3)α) ≤ τ_bottle_exact ≤ τ_beam (1 - (4/3)α + (16/9)α²) -/
theorem purcell_exact_two_sided_bounds (tau_beam α : ℝ) (htau : 0 ≤ tau_beam) (hα : 0 ≤ α) :
    tauBottle tau_beam α ≤ purcellLifetimeExact tau_beam α ∧
    purcellLifetimeExact tau_beam α ≤ tau_beam * (1 - (4 / 3 : ℝ) * α + (16 / 9 : ℝ) * α ^ 2) := by
  have hP : (purcellFactor : ℝ) = 4 / 3 := by rw [purcell_factor_exact]; norm_num
  have h_lin : tauBottle tau_beam α = tau_beam * (1 - (4 / 3 : ℝ) * α) := by
    dsimp [tauBottle, purcellLifetimeShift]; rw [hP]; ring
  dsimp [purcellLifetimeExact]
  rw [hP, h_lin]
  set u : ℝ := (4 / 3 : ℝ) * α
  have hu : 0 ≤ u := by dsimp [u]; positivity
  have h1u : 0 < 1 + u := by linarith
  have h_lo : 1 - u ≤ 1 / (1 + u) := by
    rw [le_div_iff₀ h1u]; nlinarith [sq_nonneg u]
  have h_hi : 1 / (1 + u) ≤ 1 - u + u ^ 2 := by
    rw [div_le_iff₀ h1u]; have hu3 : 0 ≤ u ^ 3 := pow_nonneg hu 3; nlinarith
  have h_u2 : u ^ 2 = (16 / 9 : ℝ) * α ^ 2 := by dsimp [u]; ring
  rw [h_u2] at h_hi
  refine ⟨?_, ?_⟩
  · have h_m := mul_le_mul_of_nonneg_left h_lo htau
    simpa [div_eq_mul_inv] using h_m
  · have h_m := mul_le_mul_of_nonneg_left h_hi htau
    simpa [div_eq_mul_inv] using h_m

def deuteronRecoilChannel : ℚ :=
  (antinodes_p : ℚ) / (((antinodes_p ^ 2 + windings_q ^ 2 : ℚ)) + 1)
theorem deuteron_recoil_exact : deuteronRecoilChannel = 3 / 14 := by
  dsimp [deuteronRecoilChannel, antinodes_p, windings_q]; norm_num

def weinbergAngle : ℚ := (antinodes_p : ℚ) / (antinodes_p ^ 2 + windings_q ^ 2 : ℚ)
def deuteronDWaveFraction : ℚ := (1 / (spinor_dim : ℚ)) * weinbergAngle
theorem deuteron_d_wave_exact : deuteronDWaveFraction = 3 / 52 := by
  dsimp [deuteronDWaveFraction, spinor_dim, weinbergAngle, antinodes_p, windings_q]; norm_num

def knotStrangenessCapacity (p : ℕ) : ℕ := p
def maxStrangeness : ℕ := knotStrangenessCapacity antinodes_p
theorem max_strangeness_is_three : maxStrangeness = 3 := by
  dsimp [maxStrangeness, knotStrangenessCapacity, antinodes_p]
theorem strangeness_four_exceeds_capacity : ¬(4 ≤ maxStrangeness) := by
  dsimp [maxStrangeness, knotStrangenessCapacity, antinodes_p]; decide

structure BaryonOctetTorsionMode where
  s_T : Bool
  s_N : Bool
  s_B : Bool

def strangenessMagnitude (m : BaryonOctetTorsionMode) : ℕ :=
  (if m.s_T then 1 else 0) + (if m.s_N then 1 else 0) + (if m.s_B then 1 else 0)

theorem octet_strangeness_bounded_by_frame (m : BaryonOctetTorsionMode) :
    strangenessMagnitude m ≤ maxStrangeness := by
  dsimp [strangenessMagnitude]; rw [max_strangeness_is_three]
  cases m.s_T <;> cases m.s_N <;> cases m.s_B <;> decide

-- ============================================================================
-- Составная модель нейтрона (μ_n во 2-м порядке C₂^(shell) = 9/10 и ΔM_np)
-- ============================================================================

structure NeutronParams where
  M_p : ℝ
  m_e : ℝ
  α : ℝ
  pi : ℝ
  mu_p : ℝ
  E_contact : ℝ
  hMp : 0 < M_p
  hme : 0 < m_e
  hα : 0 < α
  hpi : 0 < pi
  hmup : 0 < mu_p
  hEcont : 0 < E_contact
  hme_lt_Mp : m_e < M_p

def C2_shell_coeff : ℝ := 9 / 10
def mu_n_leading (p : NeutronParams) : ℝ := - ((2 : ℝ) / 3) * p.mu_p
def delta_mu_shell (p : NeutronParams) : ℝ := ((3 : ℝ) / 2) * p.pi * (1 - p.α / p.pi)
def mu_n_total (p : NeutronParams) : ℝ := p.mu_p - delta_mu_shell p
def shell_anomaly_factor (p : NeutronParams) : ℝ :=
  1 + (p.α / p.pi) + C2_shell_coeff * (p.α / p.pi) ^ 2
def mu_n_order2 (p : NeutronParams) : ℝ := mu_n_total p * shell_anomaly_factor p

theorem delta_mu_shell_expanded (p : NeutronParams) :
    delta_mu_shell p = ((3 : ℝ) / 2) * p.pi - ((3 : ℝ) / 2) * p.α := by
  unfold delta_mu_shell
  have hpi_ne : p.pi ≠ 0 := ne_of_gt p.hpi
  field_simp

theorem mu_n_strictly_negative (p : NeutronParams)
    (h_shell_dominance : p.mu_p < delta_mu_shell p) :
    mu_n_total p < 0 := by unfold mu_n_total; linarith

theorem C2_shell_from_topology :
    (antinodes_p ^ 2 : ℝ) / ((spinor_revolutions : ℝ) * (N_3D : ℝ)) = (9 : ℝ) / 10 := by
  unfold antinodes_p spinor_revolutions N_3D; norm_num

theorem mu_n_order2_exact (p : NeutronParams) :
    mu_n_order2 p = (p.mu_p - delta_mu_shell p) * (1 + (p.α / p.pi) + (9 / 10 : ℝ) * (p.α / p.pi) ^ 2) := by
  unfold mu_n_order2 shell_anomaly_factor C2_shell_coeff mu_n_total; ring

theorem mu_n_order2_strictly_negative (p : NeutronParams)
    (h_shell_dominance : p.mu_p < delta_mu_shell p) :
    mu_n_order2 p < 0 := by
  unfold mu_n_order2 shell_anomaly_factor C2_shell_coeff
  have h_base_neg : mu_n_total p < 0 := mu_n_strictly_negative p h_shell_dominance
  have h_sq : 0 < (p.α / p.pi) ^ 2 := pow_pos (div_pos p.hα p.hpi) 2
  have h_factor_pos : 0 < 1 + (p.α / p.pi) + (9 / 10 : ℝ) * (p.α / p.pi) ^ 2 := by
    have h_div := div_pos p.hα p.hpi; nlinarith
  nlinarith

def delta_M_base (p : NeutronParams) : ℝ := (3 / 16 : ℝ) * p.α * p.M_p
def delta_M_tree (p : NeutronParams) : ℝ := delta_M_base p * (1 + p.α / p.pi)
def delta_M_np (p : NeutronParams) : ℝ := delta_M_tree p + p.E_contact
def M_neutron (p : NeutronParams) : ℝ := p.M_p + delta_M_np p

theorem defect_b1_contact_resolution (p : NeutronParams) :
    delta_M_np p - delta_M_tree p = p.E_contact := by unfold delta_M_np; ring

theorem neutron_strictly_heavier_than_proton (p : NeutronParams) :
    p.M_p < M_neutron p := by
  unfold M_neutron delta_M_np delta_M_tree delta_M_base
  have h1 : 0 < (3 / 16 : ℝ) * p.α * p.M_p := mul_pos (mul_pos (by norm_num) p.hα) p.hMp
  have h2 : 0 < 1 + p.α / p.pi := by linarith [div_pos p.hα p.hpi]
  linarith [mul_pos h1 h2, p.hEcont]

theorem beta_decay_threshold_positive (p : NeutronParams)
    (h_thresh : p.m_e < delta_M_np p) :
    0 < M_neutron p - (p.M_p + p.m_e) := by unfold M_neutron; linarith

/-- Вириальное отношение базиса тора к сумме обмоток: (p² + q²) / (p + q) = 13/5 -/
def trefoilPerimeterVirialRatio : ℚ :=
  ((antinodes_p ^ 2 + windings_q ^ 2 : ℚ)) / ((antinodes_p + windings_q : ℚ))

/-- [КЛАСС I + КЛАСС II] Вывод 13/5, 5/13 и 15/169 из поверхностного интеграла Клапейрона:
    при нормировке массы протона M_p = (13/5) · (8π G_core lambda_p³)
    контактный 2D-интеграл по сфере r = 3·lambda_p даёт точно (15/169) α² M_p. -/
theorem clapeyron_contact_15_div_169_from_integral
    (α G_core lambda_p M_p c₁ c₂ : ℝ)
    (h_virial : M_p = (trefoilPerimeterVirialRatio : ℝ) * (8 * Real.pi * G_core * lambda_p ^ 3)) :
    let R_m := 3 * lambda_p
    let E_contact := (1 / 2 : ℝ) * ∫ _φ in (0 : ℝ)..(2 * Real.pi),
      ∫ θ in (0 : ℝ)..Real.pi,
        Tev.L02.CliffordTorus.neutronContactStress α G_core *
          Tev.L02.CliffordTorus.neutronContactDisplacement α lambda_p c₁ c₂ θ *
          R_m ^ 2 * Real.sin θ
    trefoilPerimeterVirialRatio = 13 / 5 ∧
    (1 / trefoilPerimeterVirialRatio) = 5 / 13 ∧
    E_contact = (15 / 169 : ℝ) * α ^ 2 * M_p ∧
    (1 + 1 / 2 : ℝ) * E_contact = (45 / 338 : ℝ) * α ^ 2 * M_p := by
  intro R_m E_contact
  have h_ratio : trefoilPerimeterVirialRatio = 13 / 5 := by
    dsimp [trefoilPerimeterVirialRatio, antinodes_p, windings_q]; norm_num
  have h_inv : (1 / trefoilPerimeterVirialRatio) = 5 / 13 := by
    rw [h_ratio]; norm_num
  have h_surf : E_contact = (3 / 13 : ℝ) * (8 * Real.pi * α ^ 2 * G_core * lambda_p ^ 3) :=
    Tev.L02.CliffordTorus.clapeyron_sphere_surface_integral α G_core lambda_p c₁ c₂
  have h_norm : 8 * Real.pi * G_core * lambda_p ^ 3 = (5 / 13 : ℝ) * M_p := by
    rw [h_ratio] at h_virial
    push_cast at h_virial
    linarith
  have h_ec : E_contact = (15 / 169 : ℝ) * α ^ 2 * M_p := by
    rw [h_surf]
    have h_assoc : 8 * Real.pi * α ^ 2 * G_core * lambda_p ^ 3 =
        α ^ 2 * (8 * Real.pi * G_core * lambda_p ^ 3) := by ring
    rw [h_assoc, h_norm]
    ring
  refine ⟨h_ratio, h_inv, h_ec, ?_⟩
  rw [h_ec]; ring

end

end Tev.L04.NucleonComposite
