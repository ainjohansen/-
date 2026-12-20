import Mathlib

/-!
# СЛОЙ L04: ПРОТОН, КОНФАЙНМЕНТ, ФОРТЕСКЬЮ И КИРАЛЬНЫЕ ПРАВИЛА ОТБОРА
Объединяет `TevProtonTransformer`, DFT-3 Фортескью (`TevAnalyticalUpgradesB` TASK-05 +
`TevRefinements` раздел 1) и `TevChiralityDecay` (без джета `FieldJet`).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L04.ProtonConfinement

noncomputable section

-- ============================================================================
-- 1. Трёхфазный трансформатор T(3,2), заряд +1 и конфайнмент gcd(3,2) = 1
-- ============================================================================

def phase_cos1 : ℝ := 1
def phase_cos2 : ℝ := - (1 / 2)
def phase_cos3 : ℝ := - (1 / 2)
def phase_sin1 : ℝ := 0
def phase_sin2 (sqrt3 : ℝ) : ℝ := sqrt3 / 2
def phase_sin3 (sqrt3 : ℝ) : ℝ := - (sqrt3 / 2)

theorem three_phase_cos_sum_zero : phase_cos1 + phase_cos2 + phase_cos3 = 0 := by
  dsimp [phase_cos1, phase_cos2, phase_cos3]; ring

theorem three_phase_sin_sum_zero (sqrt3 : ℝ) :
    phase_sin1 + phase_sin2 sqrt3 + phase_sin3 sqrt3 = 0 := by
  dsimp [phase_sin1, phase_sin2, phase_sin3]; ring

def threePhaseSignal (cos_θ sin_θ sqrt3 : ℝ) : ℝ :=
  (cos_θ * phase_cos1 - sin_θ * phase_sin1) +
  (cos_θ * phase_cos2 - sin_θ * (phase_sin2 sqrt3)) +
  (cos_θ * phase_cos3 - sin_θ * (phase_sin3 sqrt3))

theorem three_phase_signal_cancels (cos_θ sin_θ sqrt3 : ℝ) :
    threePhaseSignal cos_θ sin_θ sqrt3 = 0 := by
  dsimp [threePhaseSignal, phase_cos1, phase_cos2, phase_cos3,
         phase_sin1, phase_sin2, phase_sin3]; ring

theorem three_phase_energy_constant
    (cos_θ sin_θ sqrt3 : ℝ) (h_circ : cos_θ ^ 2 + sin_θ ^ 2 = 1)
    (h_sqrt3 : sqrt3 ^ 2 = 3) :
    let u1 := cos_θ * phase_cos1 - sin_θ * phase_sin1
    let u2 := cos_θ * phase_cos2 - sin_θ * (phase_sin2 sqrt3)
    let u3 := cos_θ * phase_cos3 - sin_θ * (phase_sin3 sqrt3)
    u1 ^ 2 + u2 ^ 2 + u3 ^ 2 = 3 / 2 := by
  intro u1 u2 u3
  dsimp [u1, u2, u3, phase_cos1, phase_cos2, phase_cos3, phase_sin1, phase_sin2, phase_sin3]
  have h_sum :
      (cos_θ * 1 - sin_θ * 0) ^ 2 +
      (cos_θ * -(1 / 2) - sin_θ * (sqrt3 / 2)) ^ 2 +
      (cos_θ * -(1 / 2) - sin_θ * -(sqrt3 / 2)) ^ 2
        = (3 / 2) * cos_θ ^ 2 + (1 / 2) * sqrt3 ^ 2 * sin_θ ^ 2 := by ring
  rw [h_sum, h_sqrt3]
  calc (3 / 2) * cos_θ ^ 2 + (1 / 2) * 3 * sin_θ ^ 2
      = (3 / 2) * (cos_θ ^ 2 + sin_θ ^ 2) := by ring
    _ = (3 / 2) * 1 := by rw [h_circ]
    _ = 3 / 2 := by ring

def netKnotCharge (p q : ℕ) : ℤ := (p : ℤ) - (q : ℤ)
theorem proton_uncompensated_turn_charge : netKnotCharge 3 2 = 1 := by dsimp [netKnotCharge]

def lobeCharge1 : ℤ := 1
def lobeCharge2 : ℤ := 1
def lobeCharge3 : ℤ := -1

theorem internal_dipole_cancellation : lobeCharge1 + lobeCharge3 = 0 := by
  dsimp [lobeCharge1, lobeCharge3]

theorem total_proton_charge_is_one : lobeCharge1 + lobeCharge2 + lobeCharge3 = 1 := by
  dsimp [lobeCharge1, lobeCharge2, lobeCharge3]

def neutronWallCharge : ℤ := -1
def neutronTotalCharge : ℤ := netKnotCharge 3 2 + neutronWallCharge
theorem neutron_charge_is_zero : neutronTotalCharge = 0 := by
  dsimp [neutronTotalCharge, netKnotCharge, neutronWallCharge]

def torusLinkComponents (p q : ℕ) : ℕ := Nat.gcd p q
theorem quark_confinement_unbreakable : torusLinkComponents 3 2 = 1 := by
  dsimp [torusLinkComponents]

-- ============================================================================
-- 2. Симметричные составляющие Фортескью (DFT-3) и веса {1/9, 4/9, 4/9}
-- ============================================================================

def q_pos : ℚ := 1
def q_neg : ℚ := -1
def p_antinodes : ℚ := 3
def q_monopole : ℚ := (q_pos + q_pos + q_neg) / p_antinodes
def q_eff_1 : ℚ := q_pos - q_monopole
def q_eff_2 : ℚ := q_pos - q_monopole
def dipole_return_shielding : ℚ := 2 * (1 / 2 : ℚ) * (2 * q_monopole)
def q_eff_3 : ℚ := q_neg + dipole_return_shielding

theorem dipole_return_shielding_val : dipole_return_shielding = 2 / 3 := by
  norm_num [dipole_return_shielding, q_monopole, q_pos, q_neg, p_antinodes]

theorem fortescue_squares_exact :
    q_eff_1 ^ 2 = 4 / 9 ∧ q_eff_2 ^ 2 = 4 / 9 ∧ q_eff_3 ^ 2 = 1 / 9 := by
  refine ⟨?_, ?_, ?_⟩ <;>
    norm_num [q_eff_1, q_eff_2, q_eff_3, q_pos, q_neg, dipole_return_shielding, q_monopole, p_antinodes]

theorem fortescue_charge_conservation : q_eff_1 + q_eff_2 + q_eff_3 = 1 := by
  norm_num [q_eff_1, q_eff_2, q_eff_3, q_pos, q_neg, dipole_return_shielding, q_monopole, p_antinodes]

def ζ : ℂ := Complex.mk (-1 / 2) (Real.sqrt 3 / 2)
def ζ_conj : ℂ := Complex.mk (-1 / 2) (-Real.sqrt 3 / 2)

lemma ζ_add_conj : ζ + ζ_conj = -1 := by
  apply Complex.ext
  · simp [Complex.add_re, ζ, ζ_conj]
  · simp [Complex.add_im, ζ, ζ_conj]; ring

def fortescue_V0 (q : Fin 3 → ℝ) : ℂ := Complex.mk ((q 0 + q 1 + q 2) / 3) 0
def fortescue_V1 (q : Fin 3 → ℝ) : ℂ :=
  Complex.mk ((2 * q 0 - q 1 - q 2) / 6) (Real.sqrt 3 * (q 1 - q 2) / 6)
def fortescue_V2 (q : Fin 3 → ℝ) : ℂ :=
  Complex.mk ((2 * q 0 - q 1 - q 2) / 6) (- (Real.sqrt 3 * (q 1 - q 2) / 6))
def q_trefoil : Fin 3 → ℝ := ![1, 1, -1]

theorem fortescue_V0_trefoil : fortescue_V0 q_trefoil = Complex.mk (1 / 3) 0 := by
  dsimp [fortescue_V0, q_trefoil]
  apply Complex.ext
  · norm_num
  · rfl

theorem fortescue_V1_trefoil :
    fortescue_V1 q_trefoil = Complex.mk (1 / 3) (Real.sqrt 3 / 3) := by
  dsimp [fortescue_V1, q_trefoil]
  apply Complex.ext
  · norm_num
  · ring

theorem fortescue_V2_trefoil :
    fortescue_V2 q_trefoil = Complex.mk (1 / 3) (-Real.sqrt 3 / 3) := by
  dsimp [fortescue_V2, q_trefoil]
  apply Complex.ext
  · norm_num
  · ring

theorem fortescue_trefoil_squared_weights :
    Complex.normSq (fortescue_V0 q_trefoil) = 1 / 9 ∧
    Complex.normSq (fortescue_V1 q_trefoil) = 4 / 9 ∧
    Complex.normSq (fortescue_V2 q_trefoil) = 4 / 9 := by
  have h0 : Complex.normSq (fortescue_V0 q_trefoil) = 1 / 9 := by
    rw [fortescue_V0_trefoil, Complex.normSq_mk]; norm_num
  have h3 : Real.sqrt 3 * Real.sqrt 3 = 3 := Real.mul_self_sqrt (by norm_num)
  have h1 : Complex.normSq (fortescue_V1 q_trefoil) = 4 / 9 := by
    rw [fortescue_V1_trefoil, Complex.normSq_mk]
    calc (1 / 3 : ℝ) * (1 / 3) + (Real.sqrt 3 / 3) * (Real.sqrt 3 / 3)
        = 1 / 9 + (Real.sqrt 3 * Real.sqrt 3) / 9 := by ring
      _ = 1 / 9 + 3 / 9 := by rw [h3]
      _ = 4 / 9 := by norm_num
  have h2 : Complex.normSq (fortescue_V2 q_trefoil) = 4 / 9 := by
    rw [fortescue_V2_trefoil, Complex.normSq_mk]
    calc (1 / 3 : ℝ) * (1 / 3) + (-Real.sqrt 3 / 3) * (-Real.sqrt 3 / 3)
        = 1 / 9 + (Real.sqrt 3 * Real.sqrt 3) / 9 := by ring
      _ = 1 / 9 + 3 / 9 := by rw [h3]
      _ = 4 / 9 := by norm_num
  exact ⟨h0, h1, h2⟩

theorem fortescue_parseval_sum_one :
    Complex.normSq (fortescue_V0 q_trefoil) +
    Complex.normSq (fortescue_V1 q_trefoil) +
    Complex.normSq (fortescue_V2 q_trefoil) = 1 := by
  have h := fortescue_trefoil_squared_weights
  rw [h.1, h.2.1, h.2.2]; norm_num

-- ============================================================================
-- 3. Топологическая киральность, отбор распадов и экстремальное давление
-- ============================================================================

inductive KnotChirality | RightHanded | LeftHanded deriving DecidableEq
inductive ShellCirculation | ElectronShell | PositronShell deriving DecidableEq

def core_charge : KnotChirality → ℤ | .RightHanded => 1 | .LeftHanded => -1
def shell_charge : ShellCirculation → ℤ | .ElectronShell => -1 | .PositronShell => 1

inductive EmittedHelicity | LeftHelicity | RightHelicity deriving DecidableEq

@[reducible]
def is_coulomb_attracting (k : KnotChirality) (s : ShellCirculation) : Prop :=
  core_charge k * shell_charge s < 0

instance (k : KnotChirality) (s : ShellCirculation) : Decidable (is_coulomb_attracting k s) := by
  unfold is_coulomb_attracting; infer_instance

inductive PhysicalNucleon | Neutron | Antineutron deriving DecidableEq

theorem bound_states_are_only_neutron_and_antineutron
    (k : KnotChirality) (s : ShellCirculation) :
    is_coulomb_attracting k s ↔
    (k = KnotChirality.RightHanded ∧ s = ShellCirculation.ElectronShell) ∨
    (k = KnotChirality.LeftHanded  ∧ s = ShellCirculation.PositronShell) := by
  unfold is_coulomb_attracting core_charge shell_charge
  cases k <;> cases s <;> decide

theorem same_charge_configurations_repel
    (k : KnotChirality) (s : ShellCirculation)
    (h_same : (k = KnotChirality.RightHanded ∧ s = ShellCirculation.PositronShell) ∨
              (k = KnotChirality.LeftHanded  ∧ s = ShellCirculation.ElectronShell)) :
    ¬ is_coulomb_attracting k s := by
  unfold is_coulomb_attracting core_charge shell_charge
  rcases h_same with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> decide

def emission_helicity : PhysicalNucleon → EmittedHelicity
  | .Neutron => .RightHelicity
  | .Antineutron => .LeftHelicity

theorem standard_decay_helicities (n : PhysicalNucleon) :
    (n = PhysicalNucleon.Neutron → emission_helicity n = EmittedHelicity.RightHelicity) ∧
    (n = PhysicalNucleon.Antineutron → emission_helicity n = EmittedHelicity.LeftHelicity) := by
  constructor <;> (intro h; rw [h]; rfl)

structure MediumStressState where
  P_ext : ℝ
  P_coulomb : ℝ
  h_coulomb_pos : 0 < P_coulomb

def is_bound_under_stress (k : KnotChirality) (s : ShellCirculation) (m : MediumStressState) : Prop :=
  if is_coulomb_attracting k s then 0 ≤ m.P_ext else m.P_coulomb < m.P_ext

theorem vacuum_forbids_same_charge_pairs
    (k : KnotChirality) (s : ShellCirculation) (m : MediumStressState)
    (h_vac : m.P_ext = 0) (h_same : ¬ is_coulomb_attracting k s) :
    ¬ is_bound_under_stress k s m := by
  unfold is_bound_under_stress
  rw [ite_eq_right h_same]
  intro h_lt
  linarith [m.h_coulomb_pos, h_vac]

theorem extreme_pressure_allows_exotic_pairs
    (k : KnotChirality) (s : ShellCirculation) (m : MediumStressState)
    (h_dense : m.P_coulomb < m.P_ext) :
    is_bound_under_stress k s m := by
  unfold is_bound_under_stress
  by_cases h_att : is_coulomb_attracting k s
  · rw [ite_eq_left h_att]
    exact le_of_lt (lt_trans m.h_coulomb_pos h_dense)
  · rw [ite_eq_right h_att]
    exact h_dense

def navierCauchyResidual (ρ₀ G₀ : ℝ) (u_tt lap_u grad_p : Fin 3 → ℝ) (i : Fin 3) : ℝ :=
  ρ₀ * u_tt i + grad_p i - G₀ * lap_u i

theorem cpt_invariance_exact (ρ₀ G₀ : ℝ) (u_tt lap_u grad_p : Fin 3 → ℝ) (i : Fin 3) :
    navierCauchyResidual ρ₀ G₀ (-u_tt) (-lap_u) (-grad_p) i =
      - navierCauchyResidual ρ₀ G₀ u_tt lap_u grad_p i := by
  dsimp [navierCauchyResidual, Pi.neg_apply]; ring

end

end Tev.L04.ProtonConfinement
