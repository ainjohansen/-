import Mathlib
import tev.L00_Basis.DeviatorAlgebra
import tev.L01_Continuum.DimensionDeduction

/-!
# Задание 2: дуальность Ходжа и размерность девиатора при d = 3

Реальные объекты вместо зашитых констант:
* `curlFinrank d` — размерность пространства 2-форм `Λ²(ℝᵈ)`, вычисленная
  через `Module.finrank`, а не заданная формулой `d(d-1)/2`;
* `SymSpace d` / `traceSym d` / `deviatorFinrank d` — пространство симметричных
  `(d×d)`-матриц (отождествлённых с функциями на неупорядоченных парах `Sym2`),
  его след и размерность ядра следа (девиатора сдвига).

Из этих настоящих объектов заново выводится единственность `d = 3`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L01.Continuum.DimensionDuality

open Tev.L00

/-! ## 1. Дуальность МакКуллага через внешнюю степень -/

/-- Размерность пространства 2-форм (ротор как антисимметричный тензор)
как настоящий `Module.finrank` внешней степени `Λ²(ℝᵈ)`. -/
noncomputable def curlFinrank (d : ℕ) : ℕ :=
  Module.finrank ℝ (⋀[ℝ]^2 (Fin d → ℝ))

/-- Размерность `Λ²(ℝᵈ)` равна `d(d-1)/2` (это теорема, а не определение). -/
theorem curlFinrank_eq (d : ℕ) : curlFinrank d = d * (d - 1) / 2 := by
  unfold curlFinrank
  rw [exteriorPower.finrank_eq, Module.finrank_fin_fun, Nat.choose_two_right]

/-- Размерность `Λ²` совпадает с исходной размерностью `d` тогда и только
тогда, когда `d = 3`: вектор и 2-форма изоморфны только в трёхмерном
пространстве. -/
theorem curl_duality_iff (d : ℕ) (hd : 1 ≤ d) : curlFinrank d = d ↔ d = 3 := by
  rw [curlFinrank_eq]
  constructor
  · intro h
    by_cases h4 : 4 ≤ d
    · have hd1 : 3 ≤ d - 1 := by omega
      have h_le : (d + 1) * 2 ≤ d * (d - 1) := by nlinarith
      have h_div : d + 1 ≤ d * (d - 1) / 2 :=
        (Nat.le_div_iff_mul_le (by norm_num : 0 < 2)).mpr h_le
      omega
    · interval_cases d <;> (revert h; decide)
  · rintro rfl
    norm_num

/-! ## 2. Девиатор как ядро следа на симметричных матрицах -/

/-- Пространство симметричных `(d×d)`-матриц как функции на неупорядоченных
парах `Sym2 (Fin d)` (запись `A (i, j)` соответствует `Aᵢⱼ = Aⱼᵢ`). -/
abbrev SymSpace (d : ℕ) : Type := Sym2 (Fin d) → ℝ

/-- Линейный след симметричной матрицы: сумма диагональных элементов. -/
noncomputable def traceSym (d : ℕ) : SymSpace d →ₗ[ℝ] ℝ where
  toFun f := ∑ i : Fin d, f (Sym2.mk i i)
  map_add' f g := by simp [Finset.sum_add_distrib]
  map_smul' c f := by simp [Finset.mul_sum]

/-- Размерность пространства симметричных матриц `d(d+1)/2`. -/
theorem symSpace_finrank (d : ℕ) : Module.finrank ℝ (SymSpace d) = d * (d + 1) / 2 := by
  dsimp [SymSpace]
  rw [Module.finrank_fintype_fun_eq_card, ← Nat.card_eq_fintype_card, Sym2.natCard,
    Nat.card_fin, Nat.choose_two_right, Nat.add_sub_cancel, Nat.mul_comm]

/-- След базисного (одного диагонального входа) элемента равен его коэффициенту. -/
theorem trace_single (d : ℕ) (hd : 0 < d) (c : ℝ) :
    traceSym d (Finsupp.single (Sym2.mk (⟨0, hd⟩ : Fin d) (⟨0, hd⟩ : Fin d)) c) = c := by
  dsimp [traceSym]
  rw [Finset.sum_eq_single (⟨0, hd⟩ : Fin d)]
  · simp
  · intro b _ hb
    rw [Finsupp.single_apply, ite_eq_right (by
      intro he
      rw [Sym2.eq_iff] at he
      rcases he with ⟨h1, _⟩ | ⟨h1, _⟩
      · exact hb h1.symm
      · exact hb h1.symm)]
  · intro h; exact absurd (Finset.mem_univ _) h

/-- След сюръективен (при `d ≥ 1`). -/
theorem trace_surjective (d : ℕ) (hd : 0 < d) : Function.Surjective (traceSym d) :=
  fun c => ⟨_, trace_single d hd c⟩

/-- Размерность девиатора сдвига как размерность ядра следа на симметричных матрицах. -/
noncomputable def deviatorFinrank (d : ℕ) : ℕ :=
  Module.finrank ℝ (LinearMap.ker (traceSym d))

theorem deviatorFinrank_zero : deviatorFinrank 0 = 0 := by
  have : Subsingleton (SymSpace 0) := by dsimp [SymSpace]; infer_instance
  have : Subsingleton (LinearMap.ker (traceSym 0)) := inferInstance
  dsimp [deviatorFinrank]
  exact Module.finrank_zero_of_subsingleton

/-- Шаг для `d ≥ 1`: ранг-нульность для сюръективного следа даёт `dim = d(d+1)/2 - 1`. -/
theorem deviatorFinrank_pos (d : ℕ) (hd : 0 < d) :
    deviatorFinrank d = d * (d + 1) / 2 - 1 := by
  have hrn := LinearMap.finrank_range_add_finrank_ker (traceSym d)
  have hrange : LinearMap.range (traceSym d) = ⊤ :=
    LinearMap.range_eq_top.mpr (trace_surjective d hd)
  have htop : Module.finrank ℝ (⊤ : Submodule ℝ ℝ) = 1 := by
    rw [finrank_top]; exact CommSemiring.finrank_self ℝ
  rw [hrange, htop, symSpace_finrank] at hrn
  dsimp [deviatorFinrank]
  omega

/-- Итоговая размерность девиатора `d(d+1)/2 - 1` для всех `d`. -/
theorem deviatorFinrank_eq (d : ℕ) : deviatorFinrank d = d * (d + 1) / 2 - 1 := by
  rcases Nat.eq_zero_or_pos d with h | h
  · subst h; exact deviatorFinrank_zero
  · exact deviatorFinrank_pos d h

/-- Связь с прежним определением `dim_deviator` (через число компонент). -/
theorem deviatorFinrank_eq_legacy (d : ℕ) :
    deviatorFinrank d = DeviatorAlgebra.dim_deviator d := by
  rw [deviatorFinrank_eq, DeviatorAlgebra.dim_deviator, DeviatorAlgebra.dim_sym_matrix]
  congr 1
  rw [Module.finrank_fintype_fun_eq_card, ← Nat.card_eq_fintype_card, Sym2.natCard,
    Nat.card_fin, Nat.choose_two_right, Nat.add_sub_cancel, Nat.mul_comm]

/-- Главный результат задания 2: девиатор имеет размерность 5 тогда и только
тогда, когда `d = 3`. -/
theorem deviator_dim_five_iff_three (d : ℕ) : deviatorFinrank d = 5 ↔ d = 3 := by
  rw [deviatorFinrank_eq_legacy]
  exact DeviatorAlgebra.space_dim_uniqueness_for_deviator d



open intervalIntegral

noncomputable def average2D (f : ℝ → ℝ → ℝ) : ℝ :=
  (1 / (2 * Real.pi) ^ 2) * ∫ ξ₁ in (0:ℝ)..(2*Real.pi), ∫ ξ₂ in (0:ℝ)..(2*Real.pi), f ξ₁ ξ₂

lemma integral_cos_sq_nat (n : ℕ) (hn : n ≠ 0) :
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

lemma average2D_of_left (g : ℝ → ℝ) :
    average2D (fun ξ₁ _ => g ξ₁) = (1 / (2 * Real.pi)) * ∫ ξ₁ in (0:ℝ)..(2*Real.pi), g ξ₁ := by
  dsimp [average2D]
  have hinner : ∀ ξ₁, ∫ ξ₂ in (0:ℝ)..(2*Real.pi), g ξ₁ = (2*Real.pi) * g ξ₁ := fun ξ₁ => by
    rw [intervalIntegral.integral_const]; ring
  simp only [hinner]
  rw [intervalIntegral.integral_const_mul]
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp

lemma average2D_of_right (g : ℝ → ℝ) :
    average2D (fun _ ξ₂ => g ξ₂) = (1 / (2 * Real.pi)) * ∫ ξ₂ in (0:ℝ)..(2*Real.pi), g ξ₂ := by
  dsimp [average2D]
  rw [intervalIntegral.integral_const]
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp
  ring

lemma average2D_zero : average2D (fun _ _ => (0:ℝ)) = 0 := by
  simp [average2D]

noncomputable def cliffordStressField (E₀ ξ₁ ξ₂ : ℝ) :
    Tev.L00.DeviatorAlgebra.SymmetricStressTensor :=
  ⟨E₀ * Real.cos (3 * ξ₁) ^ 2, E₀ * Real.cos (2 * ξ₂) ^ 2, 0, 0, 0, 0⟩

theorem cliffordAvgStress_from_integral (E₀ : ℝ) :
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


/-! ## 3. Дуальность Ходжа `Λᵏ ≃ Λ^{d-k}` -/

/-- Оператор Ходжа как линейная эквивалентность `Λᵏ(ℝᵈ) ≃ₗ Λ^{d-k}(ℝᵈ)`:
обе стороны имеют размерность `C(d,k)` (`Nat.choose_symm`). -/
theorem hodge_duality (d k : ℕ) (hk : k ≤ d) :
    Nonempty ((⋀[ℝ]^k (Fin d → ℝ)) ≃ₗ[ℝ] (⋀[ℝ]^(d - k) (Fin d → ℝ))) := by
  refine ⟨LinearEquiv.ofFinrankEq _ _ ?_⟩
  rw [exteriorPower.finrank_eq, exteriorPower.finrank_eq, Module.finrank_fin_fun]
  exact (Nat.choose_symm hk).symm

/-- В размерности `d = 3` дуальность Ходжа связывает 2-формы и векторы:
`Λ²(ℝ³) ≃ₗ Λ¹(ℝ³)` (ротор как вектор). -/
theorem hodge_duality_3 :
    Nonempty ((⋀[ℝ]^2 (Fin 3 → ℝ)) ≃ₗ[ℝ] (⋀[ℝ]^1 (Fin 3 → ℝ))) :=
  hodge_duality 3 2 (by norm_num)

end Tev.L01.Continuum.DimensionDuality
