import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic
import Mathlib.Data.Sym.NatCard
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# СЛОЙ L00: АЛГЕБРА ТЕНЗОРА НАПРЯЖЕНИЙ И ДЕВИАТОРА МИЗЕСА
Объединяет тензорную часть `TevNambuMises` (без `NambuJet`),
размерность девиатора из `TevNeutrino` и чистый сдвиг / BPS из `TevManifestContinuum`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.header false

namespace Tev.L00.DeviatorAlgebra

noncomputable section

/-- Число компонент симметричного тензора 2-го ранга в d измерениях как настоящая
размерность пространства функций на неупорядоченных парах `Sym2 (Fin d) → ℝ`
(`Module.finrank`), а не готовая формула. -/
noncomputable def dim_sym_matrix (d : ℕ) : ℕ := Module.finrank ℝ (Sym2 (Fin d) → ℝ)

/-- Формула `d(d+1)/2` теперь ТЕОРЕМА, а не определение. -/
private theorem dim_sym_matrix_eq_formula (d : ℕ) : dim_sym_matrix d = d * (d + 1) / 2 := by
  unfold dim_sym_matrix
  rw [Module.finrank_fintype_fun_eq_card, ← Nat.card_eq_fintype_card, Sym2.natCard,
    Nat.card_fin, Nat.choose_two_right, Nat.add_sub_cancel, Nat.mul_comm]

/-- Число компонент бесследового девиатора сдвига: d(d+1)/2 - 1 -/
def dim_deviator (d : ℕ) : ℕ := dim_sym_matrix d - 1

theorem space_dim_uniqueness_for_deviator (d : ℕ) :
    dim_deviator d = 5 ↔ d = 3 := by
  simp only [dim_deviator]
  rw [dim_sym_matrix_eq_formula]
  constructor
  · intro h
    have h6 : d * (d + 1) / 2 = 6 := by omega
    have hd : d ≤ 3 := by
      by_contra hnc
      have h4 : 4 ≤ d := by omega
      have hprod : 20 ≤ d * (d + 1) := by nlinarith
      have hdiv : 10 ≤ d * (d + 1) / 2 :=
        (Nat.le_div_iff_mul_le (by norm_num)).mpr (by linarith)
      omega
    interval_cases d <;> (revert h6; decide)
  · rintro rfl
    norm_num

theorem deviator_dim_is_five : dim_deviator 3 = 5 := by
  rw [space_dim_uniqueness_for_deviator]

-- ============================================================================
-- 3D-тензор скоростей деформации, напряжений и редукция диссипации Мизеса
-- ============================================================================

structure StrainRateTensor where
  dxx : ℝ
  dyy : ℝ
  dzz : ℝ
  dxy : ℝ
  dyz : ℝ
  dzx : ℝ

def volumetric_strain_rate (D : StrainRateTensor) : ℝ :=
  D.dxx + D.dyy + D.dzz

structure SymmetricStressTensor where
  sxx : ℝ
  syy : ℝ
  szz : ℝ
  sxy : ℝ
  syz : ℝ
  szx : ℝ

def hydrostatic_pressure (σ : SymmetricStressTensor) : ℝ :=
  (1 / 3 : ℝ) * (σ.sxx + σ.syy + σ.szz)

def deviator_tensor (σ : SymmetricStressTensor) : SymmetricStressTensor :=
  let p := hydrostatic_pressure σ
  ⟨σ.sxx - p, σ.syy - p, σ.szz - p, σ.sxy, σ.syz, σ.szx⟩

theorem deviator_trace_zero (σ : SymmetricStressTensor) :
    let s := deviator_tensor σ
    s.sxx + s.syy + s.szz = 0 := by
  intro s
  dsimp [s, deviator_tensor, hydrostatic_pressure]
  ring

def tensor_contract (σ : SymmetricStressTensor) (D : StrainRateTensor) : ℝ :=
  σ.sxx * D.dxx + σ.syy * D.dyy + σ.szz * D.dzz +
  2 * (σ.sxy * D.dxy + σ.syz * D.dyz + σ.szx * D.dzx)

theorem plastic_dissipation_split (σ : SymmetricStressTensor) (D : StrainRateTensor) :
    tensor_contract σ D =
      tensor_contract (deviator_tensor σ) D +
      hydrostatic_pressure σ * volumetric_strain_rate D := by
  dsimp [tensor_contract, deviator_tensor, hydrostatic_pressure, volumetric_strain_rate]
  ring

theorem mises_dissipation_pressure_independent
    (σ : SymmetricStressTensor) (D : StrainRateTensor)
    (h_isochoric : volumetric_strain_rate D = 0) :
    tensor_contract σ D = tensor_contract (deviator_tensor σ) D := by
  have h_split := plastic_dissipation_split σ D
  rw [h_split, h_isochoric, mul_zero, add_zero]

def invariant_J2 (s : SymmetricStressTensor) : ℝ :=
  (1 / 2 : ℝ) * (s.sxx ^ 2 + s.syy ^ 2 + s.szz ^ 2 +
                 2 * (s.sxy ^ 2 + s.syz ^ 2 + s.szx ^ 2))

def frobenius_norm_sq (s : SymmetricStressTensor) : ℝ :=
  s.sxx ^ 2 + s.syy ^ 2 + s.szz ^ 2 + 2 * (s.sxy ^ 2 + s.syz ^ 2 + s.szx ^ 2)

theorem frobenius_sq_eq_two_J2 (s : SymmetricStressTensor) :
    frobenius_norm_sq s = 2 * invariant_J2 s := by
  dsimp [frobenius_norm_sq, invariant_J2]
  ring

theorem mises_yield_criterion_frob_equiv (s : SymmetricStressTensor) (α G₀ : ℝ) :
    invariant_J2 s ≤ (1 / 3 : ℝ) * (α * G₀) ^ 2 ↔
    frobenius_norm_sq s ≤ (2 / 3 : ℝ) * (α * G₀) ^ 2 := by
  rw [frobenius_sq_eq_two_J2]
  constructor <;> intro h <;> linarith

def pureShearStress (τ_c : ℝ) : SymmetricStressTensor :=
  ⟨0, 0, 0, τ_c, 0, 0⟩

open intervalIntegral

/-- Среднее по 2-мерному тору `(ξ₁, ξ₂) ∈ [0, 2π]²`. -/
private noncomputable def average2D (f : ℝ → ℝ → ℝ) : ℝ :=
  (1 / (2 * Real.pi) ^ 2) * ∫ ξ₁ in (0:ℝ)..(2*Real.pi), ∫ ξ₂ in (0:ℝ)..(2*Real.pi), f ξ₁ ξ₂

private lemma integral_cos_sq_nat (n : ℕ) (hn : n ≠ 0) :
    ∫ ξ in (0:ℝ)..(2*Real.pi), Real.cos (n * ξ) ^ 2 = Real.pi := by
  have hc : (n:ℝ) ≠ 0 := by exact_mod_cast hn
  rw [integral_comp_mul_left (f := fun x => Real.cos x ^ 2) (a := 0) (b := 2*Real.pi) hc]
  rw [integral_cos_sq]
  have hs : Real.sin ((n:ℝ) * (2 * Real.pi)) = 0 := by
    have := Real.sin_add_nat_mul_two_pi 0 n
    rwa [zero_add, Real.sin_zero] at this
  have hc2 : Real.cos ((n:ℝ) * (2 * Real.pi)) = 1 := Real.cos_nat_mul_two_pi n
  rw [hs, hc2]
  simp only [mul_zero, Real.cos_zero, Real.sin_zero, sub_zero, zero_add, smul_eq_mul]
  rw [show (↑n) * (2 * Real.pi) / 2 = ↑n * Real.pi by ring, ← mul_assoc, inv_mul_cancel₀ hc, one_mul]

private lemma average2D_of_left (g : ℝ → ℝ) :
    average2D (fun ξ₁ _ => g ξ₁) = (1 / (2 * Real.pi)) * ∫ ξ₁ in (0:ℝ)..(2*Real.pi), g ξ₁ := by
  dsimp [average2D]
  have hinner : ∀ ξ₁, ∫ ξ₂ in (0:ℝ)..(2*Real.pi), g ξ₁ = (2*Real.pi) * g ξ₁ := fun ξ₁ => by
    rw [intervalIntegral.integral_const]; ring
  simp only [hinner]
  rw [intervalIntegral.integral_const_mul]
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp

private lemma average2D_of_right (g : ℝ → ℝ) :
    average2D (fun _ ξ₂ => g ξ₂) = (1 / (2 * Real.pi)) * ∫ ξ₂ in (0:ℝ)..(2*Real.pi), g ξ₂ := by
  dsimp [average2D]
  rw [intervalIntegral.integral_const]
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp
  ring

private lemma average2D_zero : average2D (fun _ _ => (0:ℝ)) = 0 := by
  simp [average2D]

private noncomputable def cliffordStressField (E₀ ξ₁ ξ₂ : ℝ) :
    SymmetricStressTensor :=
  ⟨E₀ * Real.cos (3 * ξ₁) ^ 2, E₀ * Real.cos (2 * ξ₂) ^ 2, 0, 0, 0, 0⟩

private theorem cliffordAvgStress_from_integral (E₀ : ℝ) :
    (average2D (fun ξ₁ ξ₂ => (cliffordStressField E₀ ξ₁ ξ₂).sxx) = E₀ / 2) ∧
    (average2D (fun ξ₁ ξ₂ => (cliffordStressField E₀ ξ₁ ξ₂).syy) = E₀ / 2) ∧
    (average2D (fun ξ₁ ξ₂ => (cliffordStressField E₀ ξ₁ ξ₂).sxy) = 0) ∧
    (average2D (fun ξ₁ ξ₂ => (cliffordStressField E₀ ξ₁ ξ₂).syz) = 0) ∧
    (average2D (fun ξ₁ ξ₂ => (cliffordStressField E₀ ξ₁ ξ₂).szx) = 0) ∧
    (average2D (fun ξ₁ ξ₂ => (cliffordStressField E₀ ξ₁ ξ₂).szz) = 0) := by
  have h3 : ∫ ξ in (0:ℝ)..(2*Real.pi), Real.cos ((3:ℝ) * ξ) ^ 2 = Real.pi := by
    simpa using integral_cos_sq_nat 3 (by norm_num)
  have h2 : ∫ ξ in (0:ℝ)..(2*Real.pi), Real.cos ((2:ℝ) * ξ) ^ 2 = Real.pi := by
    simpa using integral_cos_sq_nat 2 (by norm_num)
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  refine ⟨?_, ?_, average2D_zero, average2D_zero, average2D_zero, average2D_zero⟩
  · rw [show (fun ξ₁ ξ₂ => (cliffordStressField E₀ ξ₁ ξ₂).sxx) =
        (fun ξ₁ _ => E₀ * Real.cos (3 * ξ₁) ^ 2) from rfl, average2D_of_left,
      intervalIntegral.integral_const_mul, h3]
    field_simp
  · rw [show (fun ξ₁ ξ₂ => (cliffordStressField E₀ ξ₁ ξ₂).syy) =
        (fun _ ξ₂ => E₀ * Real.cos (2 * ξ₂) ^ 2) from rfl, average2D_of_right,
      intervalIntegral.integral_const_mul, h2]
    field_simp


/-- Усреднённый по тору тензор напряжений Клиффорда: настоящий 2D-интеграл по `[0,2π]²`,
    а не вписанная константа. -/
noncomputable def cliffordAvgStress (E₀ : ℝ) : SymmetricStressTensor :=
  ⟨average2D (fun ξ₁ ξ₂ => (cliffordStressField E₀ ξ₁ ξ₂).sxx),
   average2D (fun ξ₁ ξ₂ => (cliffordStressField E₀ ξ₁ ξ₂).syy), 0, 0, 0, 0⟩

/-- Значение интеграла: `cliffordAvgStress E₀ = ⟨E₀/2, E₀/2, 0, 0, 0, 0⟩`. -/
private theorem cliffordAvgStress_eq (E₀ : ℝ) :
    cliffordAvgStress E₀ = ⟨E₀ / 2, E₀ / 2, 0, 0, 0, 0⟩ := by
  have h := cliffordAvgStress_from_integral E₀
  unfold cliffordAvgStress
  simp only [h.1, h.2.1]

theorem pure_shear_J2_and_sqrt3 (τ_c : ℝ) (hτ : 0 ≤ τ_c) :
    invariant_J2 (pureShearStress τ_c) = τ_c ^ 2 ∧
    Real.sqrt (3 * invariant_J2 (pureShearStress τ_c)) = Real.sqrt 3 * τ_c := by
  have hJ2 : invariant_J2 (pureShearStress τ_c) = τ_c ^ 2 := by
    dsimp [invariant_J2, pureShearStress]
    ring
  refine ⟨hJ2, ?_⟩
  rw [hJ2, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 3), Real.sqrt_sq hτ]

theorem clifford_avg_stress_bps_exact (E₀ : ℝ) :
    let T := cliffordAvgStress E₀
    let σ_m := hydrostatic_pressure T
    let s := deviator_tensor T
    let J2_single := invariant_J2 s
    let J2_total := 2 * J2_single
    σ_m = (1 / 3 : ℝ) * E₀ ∧
    J2_single = (1 / 12 : ℝ) * E₀ ^ 2 ∧
    2 * J2_total = 3 * σ_m ^ 2 := by
  intro T σ_m s J2_single J2_total
  dsimp only [σ_m, s, J2_single, J2_total, T]
  rw [cliffordAvgStress_eq]
  refine ⟨?_, ?_, ?_⟩ <;>
    dsimp [σ_m, s, J2_single, J2_total, hydrostatic_pressure, deviator_tensor,
      invariant_J2] <;> ring

end

end Tev.L00.DeviatorAlgebra
