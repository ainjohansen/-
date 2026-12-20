import Mathlib
import Mathlib.Tactic

/-!
# СЛОЙ L06: ГРАВИТАЦИЯ ЭШЕЛБИ, АКУСТИЧЕСКАЯ ОТО И КАСКАД 13 + 5 = 18
Объединяет `TevGravity`, оптическую метрику из `TevFoundations` (раздел 2),
`TevTopology`, `TevGravityCascade` и `TevGravityInterface`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L06.GravityCascade
open scoped BigOperators
noncomputable section

-- ============================================================================
-- 1. Механика Эшелби, сила Ньютона и акустическая ОТО
-- ============================================================================

def sphericalFlux (ΔV r ur : ℝ) : Prop := 4 * Real.pi * r ^ 2 * ur = ΔV

theorem eshelby_displacement_profile (ΔV r : ℝ) (hr : r ≠ 0) (ur : ℝ)
    (h_flux : sphericalFlux ΔV r ur) :
    ur = ΔV / (4 * Real.pi * r ^ 2) := by
  dsimp [sphericalFlux] at h_flux
  have h_denom : 4 * Real.pi * r ^ 2 ≠ 0 :=
    mul_ne_zero (mul_ne_zero (by norm_num) Real.pi_ne_zero) (pow_ne_zero 2 hr)
  rw [← h_flux, mul_div_cancel_left₀ ur h_denom]

def eshelbyInteractionEnergy (k_elast ΔV₁ ΔV₂ r : ℝ) : ℝ := -k_elast * (ΔV₁ * ΔV₂) / r
def eshelbyForce (k_elast ΔV₁ ΔV₂ r : ℝ) : ℝ := -(k_elast * (ΔV₁ * ΔV₂) / r ^ 2)
def newtonForce (GN M₁ M₂ r : ℝ) : ℝ := -(GN * (M₁ * M₂) / r ^ 2)

theorem newton_force_from_eshelby (k_elast ΔV₁ ΔV₂ r : ℝ) (hr : r ≠ 0) :
    eshelbyInteractionEnergy k_elast ΔV₁ ΔV₂ r = r * eshelbyForce k_elast ΔV₁ ΔV₂ r := by
  dsimp [eshelbyInteractionEnergy, eshelbyForce]; have hr2 : r ^ 2 ≠ 0 := pow_ne_zero 2 hr; field_simp

theorem gravity_is_always_attractive (k_elast ΔV₁ ΔV₂ r : ℝ)
    (hk : 0 < k_elast) (hV1 : 0 < ΔV₁) (hV2 : 0 < ΔV₂) (hr : 0 < r) :
    eshelbyForce k_elast ΔV₁ ΔV₂ r < 0 := by
  dsimp [eshelbyForce]
  have h_frac : 0 < k_elast * (ΔV₁ * ΔV₂) / r ^ 2 :=
    div_pos (mul_pos hk (mul_pos hV1 hV2)) (sq_pos_of_pos hr)
  linarith

theorem newton_gravitational_constant_bridge
    (k_elast ρ₀ M₁ M₂ r : ℝ) (hρ : ρ₀ ≠ 0) (hr : r ≠ 0) :
    eshelbyForce k_elast (M₁ / ρ₀) (M₂ / ρ₀) r =
      newtonForce (k_elast / ρ₀ ^ 2) M₁ M₂ r := by
  dsimp [eshelbyForce, newtonForce]
  have hρ2 : ρ₀ ^ 2 ≠ 0 := pow_ne_zero 2 hρ
  have hr2 : r ^ 2 ≠ 0 := pow_ne_zero 2 hr
  field_simp

def inertialMass (E_total c : ℝ) : ℝ := E_total / (c ^ 2)
def gravitationalMass (ρ₀ ΔV : ℝ) : ℝ := ρ₀ * ΔV

theorem equivalence_principle_exact (E_total c ρ₀ : ℝ) (hc : c ≠ 0) (hρ : ρ₀ ≠ 0) :
    let ΔV := E_total / (ρ₀ * c ^ 2)
    gravitationalMass ρ₀ ΔV = inertialMass E_total c := by
  intro ΔV; dsimp [gravitationalMass, inertialMass, ΔV]
  have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 hc; field_simp

def vacuumRefractiveIndex (GN M c r : ℝ) : ℝ := 1 + (GN * M) / (c ^ 2 * r)
def effectiveWaveSpeed (c GN M r : ℝ) : ℝ := c / vacuumRefractiveIndex GN M c r
def localZitterFrequency (ω₀ GN M c r : ℝ) : ℝ := ω₀ / vacuumRefractiveIndex GN M c r

theorem vacuum_index_gt_one (GN M c r : ℝ)
    (hGN : 0 < GN) (hM : 0 < M) (hc : 0 < c) (hr : 0 < r) :
    1 < vacuumRefractiveIndex GN M c r := by
  dsimp [vacuumRefractiveIndex]
  have h_frac : 0 < (GN * M) / (c ^ 2 * r) := div_pos (mul_pos hGN hM) (mul_pos (sq_pos_of_pos hc) hr)
  linarith

theorem shapiro_delay_wave_slowing (GN M c r₁ r₂ : ℝ)
    (hGN : 0 < GN) (hM : 0 < M) (hc : 0 < c) (hr1_pos : 0 < r₁) (hr12 : r₁ < r₂) :
    effectiveWaveSpeed c GN M r₁ < effectiveWaveSpeed c GN M r₂ := by
  dsimp [effectiveWaveSpeed, vacuumRefractiveIndex]
  have hc2_pos : 0 < c ^ 2 := sq_pos_of_pos hc
  have h_num : 0 < GN * M := mul_pos hGN hM
  have h_frac_gt : (GN * M) / (c ^ 2 * r₂) < (GN * M) / (c ^ 2 * r₁) :=
    div_lt_div_of_pos_left h_num (mul_pos hc2_pos hr1_pos) (by nlinarith)
  have h_index2_pos : 0 < 1 + (GN * M) / (c ^ 2 * r₂) := by
    have : 0 < (GN * M) / (c ^ 2 * r₂) := div_pos h_num (mul_pos hc2_pos (by linarith))
    linarith
  exact div_lt_div_of_pos_left hc h_index2_pos (by linarith)

theorem gravitational_redshift_frequency_drop (ω₀ GN M c r₁ r₂ : ℝ)
    (hω : 0 < ω₀) (hGN : 0 < GN) (hM : 0 < M) (hc : 0 < c) (hr1_pos : 0 < r₁) (hr12 : r₁ < r₂) :
    localZitterFrequency ω₀ GN M c r₁ < localZitterFrequency ω₀ GN M c r₂ := by
  dsimp [localZitterFrequency, vacuumRefractiveIndex]
  have hc2_pos : 0 < c ^ 2 := sq_pos_of_pos hc
  have h_num : 0 < GN * M := mul_pos hGN hM
  have h_frac_gt : (GN * M) / (c ^ 2 * r₂) < (GN * M) / (c ^ 2 * r₁) :=
    div_lt_div_of_pos_left h_num (mul_pos hc2_pos hr1_pos) (by nlinarith)
  have h_index2_pos : 0 < 1 + (GN * M) / (c ^ 2 * r₂) := by
    have : 0 < (GN * M) / (c ^ 2 * r₂) := div_pos h_num (mul_pos hc2_pos (by linarith))
    linarith
  exact div_lt_div_of_pos_left hω h_index2_pos (by linarith)

-- ============================================================================
-- 2. Двухблочный каскад 13 + 5 = 18, интерфейс 21/5 и субгармоника α_G
-- ============================================================================

def spatial_dimension : ℕ := 3
def p_wind : ℕ := 3
def q_wind : ℕ := 2
def N_basis : ℕ := p_wind ^ 2 + q_wind ^ 2
def N_deviator (d : ℕ) : ℕ := (d * (d + 1)) / 2 - 1
def frenet_serret_dof : ℕ := spatial_dimension

theorem cascade_exponent_eq_18 : N_basis + N_deviator spatial_dimension = 18 := rfl
theorem three_generations_bound : frenet_serret_dof = 3 := rfl

def CascadeChain (n : ℕ) (α : ℝ) : ℝ :=
  match n with | 0 => 1 | k + 1 => CascadeChain k α * α

theorem cascade_chain_is_multiplicative (n : ℕ) (α : ℝ) : CascadeChain n α = α ^ n := by
  induction n with
  | zero => rfl
  | succ k ih => dsimp [CascadeChain]; rw [ih]; exact (pow_succ α k).symm

def N_3D : ℕ := 3 * (3 + 1) / 2 - 1
theorem cascade_power_is_two_p_squared : (3 ^ 2 + 2 ^ 2) + N_3D = 2 * (3 ^ 2) := by decide

theorem trefoil_diophantine_uniqueness (p q : ℕ) (hq : 2 ≤ q) (hpq : q < p)
    (h : p ^ 2 - q ^ 2 = N_3D) : p = 3 ∧ q = 2 := by
  have h_add : p ^ 2 = q ^ 2 + 5 := by dsimp [N_3D] at h; omega
  by_cases hp4 : 4 ≤ p
  · by_cases hpq2 : q + 2 ≤ p
    · have h1 : (q + 2) ^ 2 ≤ p ^ 2 := by nlinarith
      nlinarith
    · have hp_eq : p = q + 1 := by omega
      subst hp_eq; nlinarith
  · have hp3 : p = 3 := by omega
    subst hp3
    have hq2 : q ≤ 2 := by nlinarith
    have hq_eq : q = 2 := by omega
    exact ⟨rfl, hq_eq⟩

def cliffordBlockDim : ℕ := p_wind ^ 2 + q_wind ^ 2
def deviatorBlockDim : ℕ := 3 * (3 + 1) / 2 - 1
def cascadeTotalDim : ℕ := cliffordBlockDim + deviatorBlockDim
def dim_1D_filament : ℕ := 3
def interfaceCouplingCoeff : ℚ := 2 * (dim_1D_filament : ℚ) / (deviatorBlockDim : ℚ)
def bulkStokesCoeff : ℚ := 3
def totalScreeningCoeff : ℚ := bulkStokesCoeff + interfaceCouplingCoeff

theorem clifford_block_is_13 : cliffordBlockDim = 13 := rfl
theorem deviator_block_is_5 : deviatorBlockDim = 5 := rfl
theorem cascade_total_is_18 : cascadeTotalDim = 18 := rfl

theorem two_block_cascade_factorization (α : ℝ) :
    (α ^ cliffordBlockDim) * (α ^ deviatorBlockDim) = α ^ 18 := by
  rw [clifford_block_is_13, deviator_block_is_5]; exact (pow_add α 13 5).symm

theorem interface_coupling_exact : interfaceCouplingCoeff = 6 / 5 := by
  norm_num [interfaceCouplingCoeff, dim_1D_filament, deviatorBlockDim]

theorem total_screening_coeff_exact : totalScreeningCoeff = 21 / 5 := by
  norm_num [totalScreeningCoeff, bulkStokesCoeff, interfaceCouplingCoeff, dim_1D_filament, deviatorBlockDim]

theorem total_screening_coeff_real : (totalScreeningCoeff : ℝ) = 21 / 5 := by
  rw [show totalScreeningCoeff = 21 / 5 from total_screening_coeff_exact]; norm_num

def alphaG_refined (α : ℝ) : ℝ :=
  Real.sqrt 3 * (α ^ 18) * (1 - (totalScreeningCoeff : ℝ) * (α / Real.pi))

theorem alphaG_refined_positive (α : ℝ) (hα_pos : 0 < α)
    (hα_small : (21 / 5 : ℝ) * (α / Real.pi) < 1) :
    0 < alphaG_refined α := by
  dsimp [alphaG_refined]
  have h_bracket : 0 < 1 - (totalScreeningCoeff : ℝ) * (α / Real.pi) := by
    rw [total_screening_coeff_real]; linarith
  positivity

def protonToPlanckMassRatio (α : ℝ) : ℝ := Real.sqrt (alphaG_refined α)

theorem manifest_planck_subharmonic (α : ℝ) (hα_pos : 0 < α) :
    protonToPlanckMassRatio α =
      Real.sqrt (Real.sqrt 3) * α ^ 9 * Real.sqrt (1 - (21 / 5 : ℝ) * (α / Real.pi)) ∧
    (Real.sqrt (Real.sqrt 3)) ^ 4 = 3 := by
  constructor
  · dsimp [protonToPlanckMassRatio, alphaG_refined]
    rw [total_screening_coeff_real]
    have h_a18 : α ^ 18 = (α ^ 9) ^ 2 := by ring
    rw [h_a18, Real.sqrt_mul (by positivity), Real.sqrt_mul (by positivity),
        Real.sqrt_sq (pow_nonneg (le_of_lt hα_pos) 9)]
  · calc (Real.sqrt (Real.sqrt 3)) ^ 4 = ((Real.sqrt (Real.sqrt 3)) ^ 2) ^ 2 := by ring
      _ = (Real.sqrt 3) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg 3)]
      _ = 3 := Real.sq_sqrt (by norm_num)

-- ============================================================================
-- 3. Явная трёхдиагональная матрица Крылова — Ланцоша для α¹⁸, α⁵ и 21/5
-- ============================================================================

/-- Свойство точной трёхдиагональности матрицы (отсутствие нелокальных связей |i - j| > 1) -/
def IsTridiagonalMat {M : ℕ} (T : Fin M → Fin M → ℝ) : Prop :=
  ∀ i j : Fin M, i.val + 1 < j.val ∨ j.val + 1 < i.val → T i j = 0

/-- Трёхдиагональный оператор Ланцоша размерности (N + 1) × (N + 1)
    с источником в k = 0 и импедансным замыканием в k = N -/
def lanczosMatrix (N : ℕ) (α : ℝ) (i j : Fin (N + 1)) : ℝ :=
  (if i = j then (if i.val = 0 then 1 else if i.val = N then α⁻¹ else α + α⁻¹) else 0) +
  (if 0 < i.val then (if i.val - 1 = j.val then -1 else 0) else 0) +
  (if 0 < i.val ∧ i.val < N then (if i.val + 1 = j.val then -1 else 0) else 0)

/-- [КЛАСС I] Матрица Ланцоша не содержит нелокальных связей |i - j| > 1 -/
theorem lanczosMatrix_is_tridiagonal (N : ℕ) (α : ℝ) :
    IsTridiagonalMat (lanczosMatrix N α) := by
  intro i j hij
  unfold lanczosMatrix
  have h1 : i ≠ j := by intro h; subst h; omega
  have h2 : i.val - 1 ≠ j.val := by intro h; omega
  have h3 : i.val + 1 ≠ j.val := by intro h; omega
  have t2 : (if 0 < i.val then (if i.val - 1 = j.val then (-1 : ℝ) else 0) else 0) = 0 := by
    by_cases h0 : 0 < i.val
    · rw [ite_eq_left h0, ite_eq_right h2]
    · rw [ite_eq_right h0]
  have t3 : (if 0 < i.val ∧ i.val < N then (if i.val + 1 = j.val then (-1 : ℝ) else 0) else 0) = 0 := by
    by_cases h0 : 0 < i.val ∧ i.val < N
    · rw [ite_eq_left h0, ite_eq_right h3]
    · rw [ite_eq_right h0]
  rw [ite_eq_right h1, t2, t3]
  ring

private lemma sum_fin_eq_of_val {M : ℕ} (a : ℕ) (ha : a < M) (f : Fin M → ℝ) :
    (∑ j : Fin M, (if a = j.val then f j else 0)) = f ⟨a, ha⟩ := by
  have h_eq : (fun j : Fin M => if a = j.val then f j else 0) =
      (fun j : Fin M => if (⟨a, ha⟩ : Fin M) = j then f j else 0) := by
    ext j
    have h_iff : a = j.val ↔ (⟨a, ha⟩ : Fin M) = j := by
      constructor
      · intro h; ext; exact h
      · intro h; exact congrArg Fin.val h
    simp_rw [h_iff]
  rw [h_eq, Finset.sum_ite_eq Finset.univ ⟨a, ha⟩ f, ite_eq_left (Finset.mem_univ _)]

private lemma lanczos_row_0 (N : ℕ) (α : ℝ) (x : Fin (N + 1) → ℝ) :
    (∑ j : Fin (N + 1), lanczosMatrix N α 0 j * x j) = x 0 := by
  have h0 : (0 : Fin (N + 1)).val = 0 := rfl
  have hn0 : ¬ (0 < (0 : Fin (N + 1)).val) := by omega
  have hn0a : ¬ (0 < (0 : Fin (N + 1)).val ∧ (0 : Fin (N + 1)).val < N) := by omega
  have h_rew : (fun j : Fin (N + 1) => lanczosMatrix N α 0 j * x j) =
      (fun j : Fin (N + 1) => if (0 : Fin (N + 1)) = j then x j else 0) := by
    ext j
    unfold lanczosMatrix
    rw [ite_eq_right hn0, ite_eq_right hn0a]
    by_cases h1 : (0 : Fin (N + 1)) = j
    · rw [ite_eq_left h1, ite_eq_left h0, ite_eq_left h1]; ring
    · rw [ite_eq_right h1, ite_eq_right h1]; ring
  rw [h_rew, Finset.sum_ite_eq Finset.univ (0 : Fin (N + 1)) x, ite_eq_left (Finset.mem_univ _)]

private lemma lanczos_row_N (N : ℕ) (hN : 1 ≤ N) (α : ℝ) (x : Fin (N + 1) → ℝ) :
    (∑ j : Fin (N + 1), lanczosMatrix N α ⟨N, Nat.lt_succ_self N⟩ j * x j) =
      - x ⟨N - 1, by omega⟩ + α⁻¹ * x ⟨N, Nat.lt_succ_self N⟩ := by
  have hN_pos : 0 < (⟨N, Nat.lt_succ_self N⟩ : Fin (N + 1)).val := hN
  have hN0 : (⟨N, Nat.lt_succ_self N⟩ : Fin (N + 1)).val ≠ 0 := Nat.ne_of_gt hN
  have hN_eq : (⟨N, Nat.lt_succ_self N⟩ : Fin (N + 1)).val = N := rfl
  have h_not : ¬ (0 < (⟨N, Nat.lt_succ_self N⟩ : Fin (N + 1)).val ∧
      (⟨N, Nat.lt_succ_self N⟩ : Fin (N + 1)).val < N) := by omega
  have h_sub : (⟨N, Nat.lt_succ_self N⟩ : Fin (N + 1)).val - 1 = N - 1 := rfl
  have h_rew : (fun j : Fin (N + 1) => lanczosMatrix N α ⟨N, Nat.lt_succ_self N⟩ j * x j) =
      (fun j : Fin (N + 1) =>
        (if (⟨N, Nat.lt_succ_self N⟩ : Fin (N + 1)) = j then α⁻¹ * x j else 0) +
        (if N - 1 = j.val then -1 * x j else 0)) := by
    ext j
    unfold lanczosMatrix
    rw [ite_eq_left hN_pos, ite_eq_right h_not, h_sub]
    by_cases h1 : (⟨N, Nat.lt_succ_self N⟩ : Fin (N + 1)) = j
    · rw [ite_eq_left h1, ite_eq_right hN0, ite_eq_left hN_eq]; split_ifs <;> ring
    · rw [ite_eq_right h1]; split_ifs <;> ring
  rw [h_rew, Finset.sum_add_distrib,
      Finset.sum_ite_eq Finset.univ ⟨N, Nat.lt_succ_self N⟩ (fun j => α⁻¹ * x j),
      ite_eq_left (Finset.mem_univ _),
      sum_fin_eq_of_val (N - 1) (by omega) (fun j => -1 * x j)]
  ring

private lemma lanczos_row_mid (N : ℕ) (α : ℝ) (x : Fin (N + 1) → ℝ)
    (i : Fin (N + 1)) (hi0 : 0 < i.val) (hiN : i.val < N) :
    (∑ j : Fin (N + 1), lanczosMatrix N α i j * x j) =
      - x ⟨i.val - 1, by omega⟩ + (α + α⁻¹) * x i - x ⟨i.val + 1, by omega⟩ := by
  have h_ne0 : i.val ≠ 0 := by omega
  have h_neN : i.val ≠ N := by omega
  have h_and : 0 < i.val ∧ i.val < N := ⟨hi0, hiN⟩
  have h_rew : (fun j : Fin (N + 1) => lanczosMatrix N α i j * x j) =
      (fun j : Fin (N + 1) =>
        (if i = j then (α + α⁻¹) * x j else 0) +
        ((if i.val - 1 = j.val then -1 * x j else 0) +
         (if i.val + 1 = j.val then -1 * x j else 0))) := by
    ext j
    unfold lanczosMatrix
    rw [ite_eq_left hi0, ite_eq_left h_and]
    by_cases h1 : i = j
    · rw [ite_eq_left h1, ite_eq_right h_ne0, ite_eq_right h_neN]; split_ifs <;> ring
    · rw [ite_eq_right h1]; split_ifs <;> ring
  rw [h_rew, Finset.sum_add_distrib, Finset.sum_add_distrib,
      Finset.sum_ite_eq Finset.univ i (fun j => (α + α⁻¹) * x j),
      ite_eq_left (Finset.mem_univ i),
      sum_fin_eq_of_val (i.val - 1) (by omega) (fun j => -1 * x j),
      sum_fin_eq_of_val (i.val + 1) (by omega) (fun j => -1 * x j)]
  ring

/-- [КЛАСС I] Существование и единственность решения трёхдиагональной цепи Крылова — Ланцоша:
    любая последовательность амплитуд x ∈ ℝ^(N+1), удовлетворяющая
      T_N(α) x = e₀  (x₀ = 1 на источнике и 0 на всех звеньях k ≥ 1),
    существует и единственным образом равна x_k = α^k на каждом звене цепи. -/
theorem krylov_lanczos_unique_cascade (N : ℕ) (hN : 1 ≤ N) (α : ℝ) (hα : α ≠ 0) :
    let x_sol : Fin (N + 1) → ℝ := fun k => α ^ k.val
    (∀ i : Fin (N + 1),
      (∑ j : Fin (N + 1), lanczosMatrix N α i j * x_sol j) = (if i.val = 0 then 1 else 0)) ∧
    (∀ x : Fin (N + 1) → ℝ,
      (∀ i : Fin (N + 1),
        (∑ j : Fin (N + 1), lanczosMatrix N α i j * x j) = (if i.val = 0 then 1 else 0)) →
      ∀ k : Fin (N + 1), x k = α ^ k.val) := by
  intro x_sol
  have hz : (0 : Fin (N + 1)).val = 0 := rfl
  have hN0 : (⟨N, Nat.lt_succ_self N⟩ : Fin (N + 1)).val ≠ 0 := Nat.ne_of_gt hN
  constructor
  · intro i
    by_cases hi0 : i.val = 0
    · have hi_eq : i = 0 := Fin.ext hi0
      rw [hi_eq, lanczos_row_0, ite_eq_left hz]
      dsimp [x_sol]; norm_num
    · have hi_pos : 0 < i.val := Nat.pos_of_ne_zero hi0
      by_cases hiN : i.val = N
      · have hi_eq : i = ⟨N, Nat.lt_succ_self N⟩ := Fin.ext hiN
        rw [hi_eq, lanczos_row_N N hN, ite_eq_right hN0]
        dsimp [x_sol]
        have h_pow : α ^ N = α ^ (N - 1) * α := by
          rw [← pow_succ]; congr 1; omega
        rw [h_pow]
        calc - α ^ (N - 1) + α⁻¹ * (α ^ (N - 1) * α)
            = α ^ (N - 1) * (α⁻¹ * α - 1) := by ring
          _ = α ^ (N - 1) * (1 - 1) := by rw [inv_mul_cancel₀ hα]
          _ = 0 := by ring
      · have hi_lt : i.val < N := by omega
        rw [lanczos_row_mid N α x_sol i hi_pos hi_lt, ite_eq_right hi0]
        dsimp [x_sol]
        have h_p1 : α ^ i.val = α ^ (i.val - 1) * α := by
          rw [← pow_succ]; congr 1; omega
        have h_p2 : α ^ (i.val + 1) = α ^ (i.val - 1) * α ^ 2 := by
          rw [← pow_add]; congr 1; omega
        rw [h_p2, h_p1]
        calc - α ^ (i.val - 1) + (α + α⁻¹) * (α ^ (i.val - 1) * α) - α ^ (i.val - 1) * α ^ 2
            = α ^ (i.val - 1) * (α⁻¹ * α - 1) := by ring
          _ = α ^ (i.val - 1) * (1 - 1) := by rw [inv_mul_cancel₀ hα]
          _ = 0 := by ring
  · intro x hx
    have hx0 : x 0 = 1 := by
      have h0 := hx 0
      rw [lanczos_row_0, ite_eq_left hz] at h0
      exact h0
    have h_back : ∀ m : ℕ, m ≤ N - 1 →
        x ⟨N - m, by omega⟩ = α * x ⟨N - m - 1, by omega⟩ := by
      intro m hm
      induction m with
      | zero =>
          have hrow := hx ⟨N, Nat.lt_succ_self N⟩
          rw [lanczos_row_N N hN, ite_eq_right hN0] at hrow
          have h_eq : α⁻¹ * x ⟨N, Nat.lt_succ_self N⟩ = x ⟨N - 1, by omega⟩ := by linarith
          have h_mul := congrArg (fun t => α * t) h_eq
          rw [← mul_assoc, mul_inv_cancel₀ hα, one_mul] at h_mul
          exact h_mul
      | succ m ih =>
          have hm_le : m ≤ N - 1 := by omega
          have ih_m := ih hm_le
          set k : ℕ := N - (m + 1)
          have hk_pos : 0 < k := by omega
          have hk_lt : k < N := by omega
          have h_succ_eq : N - m = k + 1 := by omega
          have h_prev_eq : N - m - 1 = k := by omega
          have ih_k : x ⟨k + 1, by omega⟩ = α * x ⟨k, by omega⟩ := by
            have h_arg1 : (⟨N - m, by omega⟩ : Fin (N + 1)) = ⟨k + 1, by omega⟩ :=
              Fin.ext h_succ_eq
            have h_arg2 : (⟨N - m - 1, by omega⟩ : Fin (N + 1)) = ⟨k, by omega⟩ :=
              Fin.ext h_prev_eq
            rw [h_arg1, h_arg2] at ih_m
            exact ih_m
          have hrow := hx ⟨k, by omega⟩
          have hk0 : (⟨k, by omega⟩ : Fin (N + 1)).val ≠ 0 := Nat.ne_of_gt hk_pos
          rw [lanczos_row_mid N α x ⟨k, by omega⟩ hk_pos hk_lt, ite_eq_right hk0] at hrow
          rw [ih_k] at hrow
          have h_exp : - x ⟨k - 1, by omega⟩ + (α + α⁻¹) * x ⟨k, by omega⟩ - α * x ⟨k, by omega⟩ =
              α⁻¹ * x ⟨k, by omega⟩ - x ⟨k - 1, by omega⟩ := by ring
          have h_red : α⁻¹ * x ⟨k, by omega⟩ = x ⟨k - 1, by omega⟩ := by linarith
          have h_mul := congrArg (fun t => α * t) h_red
          rw [← mul_assoc, mul_inv_cancel₀ hα, one_mul] at h_mul
          exact h_mul
    have h_step : ∀ k : ℕ, 1 ≤ k → (hk : k ≤ N) →
        x ⟨k, by omega⟩ = α * x ⟨k - 1, by omega⟩ := by
      intro k hk1 hkN
      have hm : N - k ≤ N - 1 := by omega
      have hb := h_back (N - k) hm
      have h_k : N - (N - k) = k := by omega
      have h_arg1 : (⟨N - (N - k), by omega⟩ : Fin (N + 1)) = ⟨k, by omega⟩ := Fin.ext h_k
      have h_arg2 : (⟨N - (N - k) - 1, by omega⟩ : Fin (N + 1)) = ⟨k - 1, by omega⟩ :=
        Fin.ext (by dsimp; rw [h_k])
      rw [h_arg1, h_arg2] at hb
      exact hb
    have h_fwd : ∀ k : ℕ, (hk : k ≤ N) → x ⟨k, by omega⟩ = α ^ k := by
      intro k
      induction k with
      | zero => intro _; rw [pow_zero]; exact hx0
      | succ j ih =>
          intro hj
          have hs := h_step (j + 1) (by omega) hj
          have h_sub : (⟨j + 1 - 1, by omega⟩ : Fin (N + 1)) = ⟨j, by omega⟩ := rfl
          rw [h_sub, ih (by omega)] at hs
          exact hs.trans (pow_succ' α j).symm
    intro k
    exact h_fwd k.val (Nat.lt_succ_iff.mp k.isLt)

/-- [КЛАСС I + КЛАСС II] Следствия цепи Крылова — Ланцоша для гравитационного каскада
    (N = 18 = 13 ⊕ 5) и нейтринного переноса (N = 5):
    - в 18-звенной цепи выход 13-го тороидального блока равен α¹³,
      выход 18-го девиаторного звена равен α¹⁸ = α¹³ · α⁵;
    - в 5-звенной цепи девиатора выход равен α⁵;
    - произведение объёмного экранирования (1 - 3x) и интерфейсной поправки стыка (1 - (6/5)x)
      имеет в нуле точную первую вариацию -(21/5). -/
theorem krylov_lanczos_gravity_and_neutrino_cascades (α : ℝ) (hα : α ≠ 0) :
    (∀ x : Fin 19 → ℝ,
      (∀ i : Fin 19,
        (∑ j : Fin 19, lanczosMatrix 18 α i j * x j) = (if i.val = 0 then 1 else 0)) →
      x ⟨13, by decide⟩ = α ^ 13 ∧ x ⟨18, by decide⟩ = α ^ 18 ∧
      x ⟨18, by decide⟩ = x ⟨13, by decide⟩ * α ^ 5) ∧
    (∀ y : Fin 6 → ℝ,
      (∀ i : Fin 6,
        (∑ j : Fin 6, lanczosMatrix 5 α i j * y j) = (if i.val = 0 then 1 else 0)) →
      y ⟨5, by decide⟩ = α ^ 5) ∧
    HasDerivAt (fun t : ℝ => (1 - 3 * t) * (1 - (6 / 5 : ℝ) * t)) (- (21 / 5 : ℝ)) 0 := by
  refine ⟨?_, ?_, ?_⟩
  · intro x hx
    have h_uniq := (krylov_lanczos_unique_cascade 18 (by decide) α hα).2 x hx
    have hx13 : x ⟨13, by decide⟩ = α ^ 13 := h_uniq ⟨13, by decide⟩
    have hx18 : x ⟨18, by decide⟩ = α ^ 18 := h_uniq ⟨18, by decide⟩
    refine ⟨hx13, hx18, ?_⟩
    rw [hx18, hx13, ← pow_add]
  · intro y hy
    exact (krylov_lanczos_unique_cascade 5 (by decide) α hα).2 y hy ⟨5, by decide⟩
  · have h1 : HasDerivAt (fun t : ℝ => 1 - 3 * t) (-3) 0 := by
      have h := (hasDerivAt_const (0 : ℝ) (1 : ℝ)).sub ((hasDerivAt_id (0 : ℝ)).const_mul 3)
      have heq : (0 : ℝ) - 3 * 1 = -3 := by ring
      rw [heq] at h; exact h
    have h2 : HasDerivAt (fun t : ℝ => 1 - (6 / 5 : ℝ) * t) (- (6 / 5 : ℝ)) 0 := by
      have h := (hasDerivAt_const (0 : ℝ) (1 : ℝ)).sub
        ((hasDerivAt_id (0 : ℝ)).const_mul (6 / 5 : ℝ))
      have heq : (0 : ℝ) - (6 / 5 : ℝ) * 1 = - (6 / 5 : ℝ) := by ring
      rw [heq] at h; exact h
    have h_mul := h1.mul h2
    have h_val : (-3 : ℝ) * (1 - (6 / 5 : ℝ) * 0) + (1 - 3 * 0) * (- (6 / 5 : ℝ)) =
        - (21 / 5 : ℝ) := by norm_num
    rw [h_val] at h_mul
    exact h_mul

theorem interface_junction_quadratic_expansion (x : ℝ) :
    (1 - 3 * x) * (1 - (6 / 5 : ℝ) * x) =
      1 - (21 / 5 : ℝ) * x + (18 / 5 : ℝ) * x ^ 2 := by ring

-- ============================================================================
-- Закрытие Пунктов 19 и 20: вывод формы матрицы Ланцоша и факторизации α_G
-- ============================================================================

/-- Диагональный элемент разностного волнового оператора с отношением импедансов α -/
def waveImpedanceDiag (α : ℝ) : ℝ := α + α⁻¹

/-- [КЛАСС I] Корни характеристического полинома разностного оператора r² - (α + α⁻¹)r + 1 = 0
    равны в точности r = α и r = α⁻¹ -/
theorem wave_impedance_poly_roots (α r : ℝ) (hα : α ≠ 0) :
    r ^ 2 - waveImpedanceDiag α * r + 1 = 0 ↔ (r = α ∨ r = α⁻¹) := by
  dsimp [waveImpedanceDiag]
  have h_id : r ^ 2 - (α + α⁻¹) * r + 1 = (r - α) * (r - α⁻¹) := by
    field_simp [hα]
    ring
  rw [h_id, mul_eq_zero, sub_eq_zero, sub_eq_zero]

/-- [КЛАСС I + КЛАСС II] Полная факторизация гравитационной константы α_G:
    произведение тензорного фактора Мизеса √3, выхода 13-й моды тора (α¹³),
    выхода 5D-девиатора (α⁵) и линейного экранирования (1 - (21/5)(α/π))
    тождественно совпадает с определением alphaG_refined α -/
theorem alpha_G_exact_four_factor_decomposition (α : ℝ) :
    let x_13 := α ^ 13
    let x_5 := α ^ 5
    let mises_factor := Real.sqrt 3
    let screening := 1 - (21 / 5 : ℝ) * (α / Real.pi)
    mises_factor * (x_13 * x_5) * screening = alphaG_refined α := by
  dsimp [alphaG_refined]
  have h_coeff : (totalScreeningCoeff : ℝ) = 21 / 5 := total_screening_coeff_real
  rw [h_coeff]
  have h_pow : α ^ 13 * α ^ 5 = α ^ 18 := by
    rw [← pow_add]
  rw [h_pow]

end

end Tev.L06.GravityCascade
