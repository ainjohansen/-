import Mathlib
import tev.L03_Leptons_Neutrinos.NeutrinoSector
import tev.L04_Hadrons_Nuclear.ProtonConfinement

/-!
# СЛОЙ L06: ЭКЗОТИЧЕСКИЙ БИСОЛИТОН [p⁺ + e⁺], МАГНИТАРЫ И ФАЛЬСИФИКАЦИЯ
Объединяет `TevExoticNucleon` и раздел 3 `TevFrenetS3Falsification`
(Einstein Telescope, JUNO/DUNE, LEGEND/nEXO).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L06.AstrophysicsFalsification

noncomputable section

open Tev.L03 NeutrinoSector
open Tev.L04 ProtonConfinement

-- ============================================================================
-- 1. Бисолитон [p⁺ + e⁺], термодинамика Гиббса и магнитары TOV
-- ============================================================================

def coulombRepulsionFromRadius (α hbar c r_c : ℝ) : ℝ := α * hbar * c / (2 * r_c)
def coulombRepulsionEnergy (α Mp c : ℝ) : ℝ := (1 / 8 : ℝ) * α * Mp * c ^ 2

theorem coulomb_barrier_from_charge_radius (α Mp c lambda_p hbar r_c : ℝ)
    (hl : lambda_p ≠ 0) (h_hbar : hbar = Mp * c * lambda_p) (h_rc : r_c = 4 * lambda_p) :
    coulombRepulsionFromRadius α hbar c r_c = coulombRepulsionEnergy α Mp c := by
  dsimp [coulombRepulsionFromRadius, coulombRepulsionEnergy]; rw [h_hbar, h_rc]
  calc α * (Mp * c * lambda_p) * c / (2 * (4 * lambda_p))
      = (lambda_p / lambda_p) * ((1 / 8 : ℝ) * α * Mp * c ^ 2) := by ring
    _ = 1 * ((1 / 8 : ℝ) * α * Mp * c ^ 2) := by rw [div_self hl]
    _ = (1 / 8 : ℝ) * α * Mp * c ^ 2 := by ring

theorem coulomb_barrier_repulsion_positive (α Mp c : ℝ)
    (hα : 0 < α) (hMp : 0 < Mp) (hc : 0 < c) :
    0 < coulombRepulsionEnergy α Mp c := by
  dsimp [coulombRepulsionEnergy]; positivity

structure ExoticGibbsState where
  E_free : ℝ
  E_exotic : ℝ
  V_free : ℝ
  V_exotic : ℝ
  h_energy_cost : E_free < E_exotic
  h_volume_gain : V_exotic < V_free

def gibbsEnergy (E V P_ext : ℝ) : ℝ := E + P_ext * V
def criticalPressure (s : ExoticGibbsState) : ℝ := (s.E_exotic - s.E_free) / (s.V_free - s.V_exotic)

theorem gibbs_phase_transition_criterion (s : ExoticGibbsState) (P_ext : ℝ) :
    gibbsEnergy s.E_exotic s.V_exotic P_ext < gibbsEnergy s.E_free s.V_free P_ext ↔
    criticalPressure s < P_ext := by
  dsimp [gibbsEnergy, criticalPressure]
  rw [div_lt_iff₀ (sub_pos.mpr s.h_volume_gain)]
  constructor <;> intro <;> linarith

theorem tov_pressure_exceeds_critical (P_crit P_tov : ℝ)
    (h_crit : P_crit ≤ (35 / 10 : ℝ) * (10 : ℝ) ^ 32)
    (h_tov : (10 : ℝ) ^ 34 ≤ P_tov) :
    P_crit < P_tov ∧ 25 * P_crit < P_tov := by
  have h1 : (35 / 10 : ℝ) * (10 : ℝ) ^ 32 < (10 : ℝ) ^ 34 := by norm_num
  have h2 : 25 * ((35 / 10 : ℝ) * (10 : ℝ) ^ 32) < (10 : ℝ) ^ 34 := by norm_num
  have h3 : 25 * P_crit ≤ 25 * ((35 / 10 : ℝ) * (10 : ℝ) ^ 32) := by linarith
  exact ⟨lt_of_le_of_lt h_crit (lt_of_lt_of_le h1 h_tov),
         lt_of_le_of_lt h3 (lt_of_lt_of_le h2 h_tov)⟩

def exoticMagneticMoment (mu_p delta_mu_shell : ℝ) : ℝ := mu_p + delta_mu_shell

theorem exotic_magnetic_moment_numerical :
    exoticMagneticMoment (279 / 100 : ℝ) (471 / 100 : ℝ) = (750 / 100 : ℝ) ∧
    2 * (279 / 100 : ℝ) < exoticMagneticMoment (279 / 100 : ℝ) (471 / 100 : ℝ) := by
  dsimp [exoticMagneticMoment]; constructor <;> norm_num

inductive EmittedLeptonSpecies | Neutrino | Antineutrino deriving DecidableEq

def emittedSpecies : ShellCirculation → EmittedLeptonSpecies
  | .ElectronShell => .Antineutrino
  | .PositronShell => .Neutrino

def fullDecayHelicity : KnotChirality → EmittedHelicity
  | .RightHanded => .RightHelicity
  | .LeftHanded  => .LeftHelicity

theorem helicity_inversion_theorem :
    (emittedSpecies ShellCirculation.ElectronShell = EmittedLeptonSpecies.Antineutrino ∧
     fullDecayHelicity KnotChirality.RightHanded = EmittedHelicity.RightHelicity) ∧
    (emittedSpecies ShellCirculation.PositronShell = EmittedLeptonSpecies.Neutrino ∧
     fullDecayHelicity KnotChirality.LeftHanded = EmittedHelicity.LeftHelicity) ∧
    (emittedSpecies ShellCirculation.PositronShell = EmittedLeptonSpecies.Neutrino ∧
     fullDecayHelicity KnotChirality.RightHanded = EmittedHelicity.RightHelicity ∧
     fullDecayHelicity KnotChirality.RightHanded ≠ fullDecayHelicity KnotChirality.LeftHanded) ∧
    (∀ P_c : ℝ, ∀ hPc : 0 < P_c,
      let m : MediumStressState := { P_ext := 0, P_coulomb := P_c, h_coulomb_pos := hPc }
      ¬ is_bound_under_stress KnotChirality.RightHanded ShellCirculation.PositronShell m) := by
  refine ⟨⟨rfl, rfl⟩, ⟨rfl, rfl⟩, ⟨rfl, rfl, by decide⟩, ?_⟩
  intro P_c hPc m
  have h_repel := same_charge_configurations_repel
    KnotChirality.RightHanded ShellCirculation.PositronShell (Or.inl ⟨rfl, rfl⟩)
  exact vacuum_forbids_same_charge_pairs
    KnotChirality.RightHanded ShellCirculation.PositronShell m rfl h_repel

-- ============================================================================
-- 2. Протоколы фальсификации: Einstein Telescope, JUNO/DUNE, LEGEND/nEXO
-- ============================================================================

def transverseWaveSpeedSq (G₀ ρ₀ : ℝ) : ℝ := G₀ / ρ₀
def longitudinalWaveSpeedSq (K₀ G₀ ρ₀ : ℝ) : ℝ := (K₀ + (4 / 3 : ℝ) * G₀) / ρ₀
def gwLongitudinalRatio (K₀ G₀ : ℝ) : ℝ := G₀ / (K₀ + (4 / 3 : ℝ) * G₀)

theorem longitudinal_gw_mode_suppressed (K₀ G₀ ρ₀ : ℝ)
    (hK : 0 < K₀) (hG : 0 < G₀) (hρ : 0 < ρ₀) :
    transverseWaveSpeedSq G₀ ρ₀ / longitudinalWaveSpeedSq K₀ G₀ ρ₀ = gwLongitudinalRatio K₀ G₀ ∧
    0 < gwLongitudinalRatio K₀ G₀ ∧
    gwLongitudinalRatio K₀ G₀ < G₀ / K₀ := by
  have h_den : 0 < K₀ + (4 / 3 : ℝ) * G₀ := by positivity
  have h1 : transverseWaveSpeedSq G₀ ρ₀ / longitudinalWaveSpeedSq K₀ G₀ ρ₀ =
      gwLongitudinalRatio K₀ G₀ := by
    dsimp [transverseWaveSpeedSq, longitudinalWaveSpeedSq, gwLongitudinalRatio]
    rw [div_eq_div_iff (div_ne_zero (ne_of_gt h_den) (ne_of_gt hρ)) (ne_of_gt h_den)]
    ring
  exact ⟨h1, div_pos hG h_den, div_lt_div_of_pos_left hG hK (by linarith)⟩

theorem einstein_telescope_threshold_bound (K₀ G₀ : ℝ)
    (hK : 0 < K₀) (hG : 0 < G₀) (h_quasi : G₀ / K₀ ≤ 46 / 100000) :
    gwLongitudinalRatio K₀ G₀ < 46 / 100000 := by
  have h_lt := (longitudinal_gw_mode_suppressed K₀ G₀ 1 hK hG zero_lt_one).2.2
  linarith

theorem experimental_falsification_signatures (m₁ m₂ m₃ : ℝ)
    (hm1 : 0 < m₁) (h12 : m₁ < m₂) (h23 : m₂ < m₃) :
    effectiveMajoranaMass
      (doubleBetaCirculationJump neutrinoFilament antineutrinoFilament = 0) = 0 ∧
    (0 < m₂ ^ 2 - m₁ ^ 2 ∧ m₂ ^ 2 - m₁ ^ 2 < m₃ ^ 2 - m₁ ^ 2 ∧ 0 < m₁ + m₂ + m₃) ∧
    (0 < reactorAngleSin2 ∧ reactorAngleSin2 < 1 / 20) := by
  have hm2 : 0 < m₂ := lt_trans hm1 h12
  have hm3 : 0 < m₃ := lt_trans hm2 h23
  have h_sq12 : m₁ ^ 2 < m₂ ^ 2 := by nlinarith
  have h_sq23 : m₂ ^ 2 < m₃ ^ 2 := by nlinarith
  exact ⟨majorana_mass_identically_zero,
         ⟨by linarith, by linarith, by linarith⟩,
         ⟨reactor_angle_pos, reactor_angle_upper_bound⟩⟩

end

end Tev.L06.AstrophysicsFalsification
