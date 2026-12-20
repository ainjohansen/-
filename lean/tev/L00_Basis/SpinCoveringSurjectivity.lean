import Mathlib
import Mathlib.Analysis.Quaternion
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.LinearAlgebra.CrossProduct
import Mathlib.LinearAlgebra.Matrix.ToLinearEquiv
import tev.L00_Basis.SpinCoveringQuat

/-!
# Задание 1 (продолжение): сюръективность `S³ → SO(3)`

Отдельная сборка поверх `Task01_SpinCovering`: из существования оси
(`exists_fixed_vector`) строятся ортонормированный базис `(u, w, u × w)`,
угол поворота и, наконец, кватернион `q` с `conjAct q = A`.

После отладки этот модуль интегрируется в `Task01_SpinCovering`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
set_option linter.unreachableTactic false
set_option linter.style.setOption false
set_option linter.flexible false
set_option linter.style.header false
set_option linter.unusedVariables false
set_option maxHeartbeats 1000000

open scoped Matrix
open Matrix

namespace Tev.L00.SpinCovering.Surjectivity

open Tev.L00.SpinCovering.Quat

abbrev H := Quaternion ℝ

/-! ## 1. Единичная ось `u` с `A u = u` -/

lemma dot_self_nonneg (v : Fin 3 → ℝ) : 0 ≤ v ⬝ᵥ v := by
  simpa using dotProduct_self_star_nonneg (R := ℝ) v

lemma dot_self_pos (v : Fin 3 → ℝ) (hv : v ≠ 0) : 0 < v ⬝ᵥ v := by
  simpa using (dotProduct_self_star_pos_iff (R := ℝ)).mpr hv

/-- Нормировка оси: `u = (√(u₀·u₀))⁻¹ • u₀` имеет `u·u = 1`. -/
lemma normalized_dot (u0 : Fin 3 → ℝ) (h0 : u0 ≠ 0) :
    ((√(u0 ⬝ᵥ u0))⁻¹ • u0) ⬝ᵥ ((√(u0 ⬝ᵥ u0))⁻¹ • u0) = 1 := by
  have hpos : 0 < u0 ⬝ᵥ u0 := dot_self_pos u0 h0
  rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
  set r := √(u0 ⬝ᵥ u0) with hr
  have hr2 : r ^ 2 = u0 ⬝ᵥ u0 := Real.sq_sqrt (le_of_lt hpos)
  have hr0 : r ≠ 0 := by positivity
  field_simp
  linarith [hr2]

/-- Нормированная ось по-прежнему неподвижна. -/
lemma normalized_fixed (A : Matrix (Fin 3) (Fin 3) ℝ) (u0 : Fin 3 → ℝ) (hfix : A *ᵥ u0 = u0) :
    A *ᵥ ((√(u0 ⬝ᵥ u0))⁻¹ • u0) = (√(u0 ⬝ᵥ u0))⁻¹ • u0 := by
  rw [mulVec_smul, hfix]



/-! ## 2. Единичный `w ⊥ u` явной координатной конструкцией -/

lemma exists_coord_ne_zero {u : Fin 3 → ℝ} (h : u ≠ 0) : ∃ i, u i ≠ 0 := by
  by_contra hc
  push Not at hc
  exact h (by funext i; exact hc i)

/-- `Pi.single i 1 ⊥`-candidate: `w₀ = eᵢ - (u i)·u` ортогонален `u`. -/
lemma unit_perp_aux (u : Fin 3 → ℝ) (hu1 : u ⬝ᵥ u = 1) (i : Fin 3) :
    u ⬝ᵥ (Pi.single i 1 - (u i) • u) = 0 := by
  rw [dotProduct_sub, dotProduct_smul, dotProduct_single, smul_eq_mul, hu1, mul_one, sub_self]

/-- Существование единичного `w`, ортогонального единичному `u`. -/
lemma exists_unit_perp (u : Fin 3 → ℝ) (hu : u ≠ 0) (hu1 : u ⬝ᵥ u = 1) :
    ∃ w : Fin 3 → ℝ, w ⬝ᵥ w = 1 ∧ u ⬝ᵥ w = 0 := by
  obtain ⟨i, hi⟩ := exists_coord_ne_zero hu
  by_cases hw0 : Pi.single i 1 - (u i) • u = 0
  · -- тогда `u = ± eᵢ`, берём другой координатный вектор
    set j : Fin 3 := if i = 0 then 1 else 0 with hj
    have hji : j ≠ i := by
      rw [hj]
      split_ifs with h0
      · rw [h0]; decide
      · exact fun h => h0 h.symm
    have huj : u j = 0 := by
      have h := congrFun hw0 j
      simp only [Pi.sub_apply, Pi.smul_apply, Pi.zero_apply, smul_eq_mul] at h
      have hsj : (Pi.single i (1 : ℝ) : Fin 3 → ℝ) j = 0 := by
        simp [Pi.single_apply, hji]
      rw [hsj] at h
      exact (mul_eq_zero.mp (by linarith)).resolve_left hi
    refine ⟨Pi.single j 1, ?_, ?_⟩
    · rw [dotProduct_single, Pi.single_eq_same, mul_one]
    · rw [dotProduct_single, huj, mul_one]
  · refine ⟨(√((Pi.single i 1 - (u i) • u) ⬝ᵥ (Pi.single i 1 - (u i) • u)))⁻¹ •
        (Pi.single i 1 - (u i) • u), normalized_dot _ hw0, ?_⟩
    rw [dotProduct_smul, unit_perp_aux u hu1 i, smul_eq_mul, mul_zero]

/-! ## 3. Третий базисный вектор `w₂ = u × w` -/

/-! ## 3. Третий базисный вектор `w₂ = u × w` (чистые тождества × и ·) -/

section Basis3

variable {u w : Fin 3 → ℝ}

lemma cross_perp_left (hu1 : u ⬝ᵥ u = 1) (hw1 : w ⬝ᵥ w = 1) (huw : u ⬝ᵥ w = 0) :
    (u ⨯₃ w) ⬝ᵥ (u ⨯₃ w) = 1 := by
  rw [cross_dot_self, hu1, hw1, huw]; norm_num

/-- `w × (u × w) = u`: нормаль к плоскости поворачивается обратно в ось. -/
lemma cross_cross' (huw : u ⬝ᵥ w = 0) (hw1 : w ⬝ᵥ w = 1) : w ⨯₃ (u ⨯₃ w) = u := by
  rw [cross_cross_eq_smul_sub_smul']
  rw [hw1, huw, one_smul, zero_smul, sub_zero]

/-- `(u × w) × u = w`. -/
lemma cross_cross'' (hu1 : u ⬝ᵥ u = 1) (huw : u ⬝ᵥ w = 0) : (u ⨯₃ w) ⨯₃ u = w := by
  rw [cross_cross_eq_smul_sub_smul]
  rw [dotProduct_comm w u, huw, hu1, one_smul, zero_smul, sub_zero]

/-- `u × (u × w) = -w`. -/
lemma u_cross_w2 (hu1 : u ⬝ᵥ u = 1) (huw : u ⬝ᵥ w = 0) : u ⨯₃ (u ⨯₃ w) = -w := by
  rw [cross_cross_eq_smul_sub_smul']
  rw [huw, hu1, zero_smul, one_smul, zero_sub]

/-- `u × w` перпендикулярен оси `u`. -/
lemma dot_cross_w_u (u w : Fin 3 → ℝ) : (u ⨯₃ w) ⬝ᵥ u = 0 := by
  rw [dotProduct_comm, dot_self_cross]

/-- `u × w` перпендикулярен `w`. -/
lemma dot_cross_w_w (u w : Fin 3 → ℝ) : (u ⨯₃ w) ⬝ᵥ w = 0 := by
  rw [dotProduct_comm, dot_cross_self]

/-- Тройка `(u, w, u × w)` линейно независима (попарно ортогональна и ненулевая,
доказано прямым «скалярным умножением» на базисные векторы). -/
lemma linearIndependent_uvw (hu1 : u ⬝ᵥ u = 1) (hw1 : w ⬝ᵥ w = 1) (huw : u ⬝ᵥ w = 0) :
    LinearIndependent ℝ ![u, w, u ⨯₃ w] := by
  rw [Fintype.linearIndependent_iff]
  intro g hg i
  have hdot : (∑ j, g j • ![u, w, u ⨯₃ w] j) ⬝ᵥ ![u, w, u ⨯₃ w] i = 0 := by
    rw [hg]; simp
  have hw2 : (u ⨯₃ w) ⬝ᵥ (u ⨯₃ w) = 1 := cross_perp_left hu1 hw1 huw
  have heval : (∑ j, g j • ![u, w, u ⨯₃ w] j) ⬝ᵥ ![u, w, u ⨯₃ w] i = g i := by
    rw [sum_dotProduct, Fin.sum_univ_three]
    fin_cases i <;>
      simp [smul_dotProduct, smul_eq_mul, hu1, hw1, huw, hw2, dotProduct_comm,
        dot_cross_w_u, dot_cross_w_w]
  rw [heval] at hdot
  exact hdot

/-- Если `r` ортогонален всем трём базисным векторам, то `r = 0`. -/
lemma eq_zero_of_orthogonal_uvw (hu1 : u ⬝ᵥ u = 1) (hw1 : w ⬝ᵥ w = 1) (huw : u ⬝ᵥ w = 0)
    {r : Fin 3 → ℝ} (hru : r ⬝ᵥ u = 0) (hrw : r ⬝ᵥ w = 0) (hrw2 : r ⬝ᵥ (u ⨯₃ w) = 0) :
    r = 0 := by
  have hli := linearIndependent_uvw hu1 hw1 huw
  have hcard : Fintype.card (Fin 3) = Module.finrank ℝ (Fin 3 → ℝ) := by
    rw [Module.finrank_fin_fun]; simp
  set b := basisOfLinearIndependentOfCardEqFinrank hli hcard with hb
  have hbi : ∀ i, b i = ![u, w, u ⨯₃ w] i := fun i => by
    rw [hb]
    exact congrFun (coe_basisOfLinearIndependentOfCardEqFinrank hli hcard) i
  have hsum : ∑ i, (b.repr r) i • b i = r := b.sum_repr r
  have hrr : r ⬝ᵥ r = 0 := by
    nth_rewrite 2 [← hsum]
    rw [dotProduct_sum]
    apply Finset.sum_eq_zero
    intro i _
    rw [dotProduct_smul, smul_eq_mul]
    have hbr : r ⬝ᵥ b i = 0 := by
      rw [hbi i]; fin_cases i <;> simp [hru, hrw, hrw2]
    rw [hbr, mul_zero]
  exact (dotProduct_self_eq_zero).mp hrr

/-- Если `r ⊥ u`, то `r` раскладывается по `(w, u × w)`. -/
lemma eq_coord_of_perp (hu1 : u ⬝ᵥ u = 1) (hw1 : w ⬝ᵥ w = 1) (huw : u ⬝ᵥ w = 0)
    {r : Fin 3 → ℝ} (hru : r ⬝ᵥ u = 0) :
    r = (r ⬝ᵥ w) • w + (r ⬝ᵥ (u ⨯₃ w)) • (u ⨯₃ w) := by
  have h2 : (u ⨯₃ w) ⬝ᵥ (u ⨯₃ w) = 1 := cross_perp_left hu1 hw1 huw
  have hwu : w ⬝ᵥ u = 0 := by rw [dotProduct_comm]; exact huw
  have h' := eq_zero_of_orthogonal_uvw hu1 hw1 huw
    (r := r - (r ⬝ᵥ w) • w - (r ⬝ᵥ (u ⨯₃ w)) • (u ⨯₃ w))
    (by simp [dotProduct_sub, dotProduct_smul, smul_eq_mul, hru, huw, hwu, dot_cross_w_u])
    (by simp [dotProduct_sub, dotProduct_smul, smul_eq_mul, hw1, dotProduct_comm])
    (by simp [dotProduct_sub, dotProduct_smul, smul_eq_mul, h2, dot_cross_w_u, dotProduct_comm])
  have h1 : r - (r ⬝ᵥ w) • w = (r ⬝ᵥ (u ⨯₃ w)) • (u ⨯₃ w) := sub_eq_zero.mp h'
  rw [← h1]
  abel

end Basis3

/-! ## 4. Билинейность `×₃` и коэффициенты поворота -/

section Bilinear

lemma cross_add (x y z : Fin 3 → ℝ) : (x + y) ⨯₃ z = x ⨯₃ z + y ⨯₃ z := by
  show (crossProduct (x + y)) z = _
  rw [map_add, LinearMap.add_apply]

lemma add_cross (x y z : Fin 3 → ℝ) : x ⨯₃ (y + z) = x ⨯₃ y + x ⨯₃ z :=
  map_add (crossProduct x) y z

lemma cross_smul (r : ℝ) (x y : Fin 3 → ℝ) : (r • x) ⨯₃ y = r • (x ⨯₃ y) := by
  show (crossProduct (r • x)) y = _
  rw [map_smul, LinearMap.smul_apply]

lemma smul_cross (r : ℝ) (x y : Fin 3 → ℝ) : x ⨯₃ (r • y) = r • (x ⨯₃ y) :=
  map_smul (crossProduct x) r y

end Bilinear

section RotationCoeff

variable {u w : Fin 3 → ℝ}

/-- Если `w₂ = u × w`, то `w × w₂ = u` и `w₂ × w = -u`. -/
lemma cross_basis_expand (huw : u ⬝ᵥ w = 0) (hw1 : w ⬝ᵥ w = 1) (a b c d : ℝ) :
    (a • w + b • (u ⨯₃ w)) ⨯₃ (c • w + d • (u ⨯₃ w)) = (a * d - b * c) • u := by
  have hww2 : w ⨯₃ (u ⨯₃ w) = u := cross_cross' huw hw1
  have hw2w : (u ⨯₃ w) ⨯₃ w = -u := by
    have h := cross_anticomm' (u ⨯₃ w) w
    rw [hww2] at h
    linear_combination h
  simp only [cross_add, add_cross, cross_smul, smul_cross, cross_self, hww2, hw2w,
    smul_zero, zero_add, add_zero, smul_neg]
  rw [smul_smul, smul_smul]
  rw [show (a*d - b*c) = d*a - c*b by ring, sub_smul]
  abel

end RotationCoeff

/-! ## 5. Коэффициенты ограничения `A` на плоскость `u⊥` -/

section RotationA

variable {A : Matrix (Fin 3) (Fin 3) ℝ} {u w : Fin 3 → ℝ}

lemma A_perp (hA : Aᵀ * A = 1) (hfix : A *ᵥ u = u) {z : Fin 3 → ℝ} (hz : z ⬝ᵥ u = 0) :
    (A *ᵥ z) ⬝ᵥ u = 0 := by
  rw [← hfix, dot_mulVec_mulVec A hA z u]
  exact hz

/-- Разложение `A w` по `(w, u × w)`. -/
lemma Aw_expand (hA : Aᵀ * A = 1) (hfix : A *ᵥ u = u) (hu1 : u ⬝ᵥ u = 1)
    (hw1 : w ⬝ᵥ w = 1) (huw : u ⬝ᵥ w = 0) :
    A *ᵥ w = ((A *ᵥ w) ⬝ᵥ w) • w + ((A *ᵥ w) ⬝ᵥ (u ⨯₃ w)) • (u ⨯₃ w) :=
  eq_coord_of_perp hu1 hw1 huw
    (A_perp hA hfix (by rw [dotProduct_comm]; exact huw))

/-- Разложение `A (u × w)` по `(w, u × w)`. -/
lemma Aw2_expand (hA : Aᵀ * A = 1) (hfix : A *ᵥ u = u) (hu1 : u ⬝ᵥ u = 1)
    (hw1 : w ⬝ᵥ w = 1) (huw : u ⬝ᵥ w = 0) :
    A *ᵥ (u ⨯₃ w) = ((A *ᵥ (u ⨯₃ w)) ⬝ᵥ w) • w
      + ((A *ᵥ (u ⨯₃ w)) ⬝ᵥ (u ⨯₃ w)) • (u ⨯₃ w) :=
  eq_coord_of_perp hu1 hw1 huw
    (A_perp hA hfix (dot_cross_w_u u w))

/-- `|A w|² = 1` в координатах: `a² + b² = 1`. -/
lemma Aw_norm (hA : Aᵀ * A = 1) (hfix : A *ᵥ u = u) (hu1 : u ⬝ᵥ u = 1)
    (hw1 : w ⬝ᵥ w = 1) (huw : u ⬝ᵥ w = 0) :
    ((A *ᵥ w) ⬝ᵥ w) ^ 2 + ((A *ᵥ w) ⬝ᵥ (u ⨯₃ w)) ^ 2 = 1 := by
  have hnorm : (A *ᵥ w) ⬝ᵥ (A *ᵥ w) = 1 := by rw [dot_mulVec_mulVec A hA, hw1]
  rw [← hnorm, Aw_expand hA hfix hu1 hw1 huw]
  have h2 : (u ⨯₃ w) ⬝ᵥ (u ⨯₃ w) = 1 := cross_perp_left hu1 hw1 huw
  have hww2 : w ⬝ᵥ (u ⨯₃ w) = 0 := by rw [dotProduct_comm]; exact dot_cross_w_w u w
  simp only [dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul,
    hw1, h2, dot_cross_w_w, hww2, dotProduct_comm u w, huw]
  ring

/-- Определитель ограничения: `a d - b c = 1` (сохранение векторного произведения). -/
lemma det_relation (hA : Aᵀ * A = 1) (hdet : A.det = 1) (hfix : A *ᵥ u = u)
    (hu1 : u ⬝ᵥ u = 1) (hu0 : u ≠ 0) (hw1 : w ⬝ᵥ w = 1) (huw : u ⬝ᵥ w = 0) :
    ((A *ᵥ w) ⬝ᵥ w) * ((A *ᵥ (u ⨯₃ w)) ⬝ᵥ (u ⨯₃ w))
      - ((A *ᵥ w) ⬝ᵥ (u ⨯₃ w)) * ((A *ᵥ (u ⨯₃ w)) ⬝ᵥ w) = 1 := by
  have hcross : (A *ᵥ w) ⨯₃ (A *ᵥ (u ⨯₃ w)) = u := by
    rw [cross_mulVec A hA hdet, cross_cross' huw hw1, hfix]
  rw [Aw_expand hA hfix hu1 hw1 huw, Aw2_expand hA hfix hu1 hw1 huw,
    cross_basis_expand huw hw1] at hcross
  exact (smul_left_inj hu0).mp (by rw [hcross, one_smul])

/-- `|A (u × w)|² = 1` в координатах: `c² + d² = 1`. -/
lemma Aw2_norm (hA : Aᵀ * A = 1) (hfix : A *ᵥ u = u) (hu1 : u ⬝ᵥ u = 1)
    (hw1 : w ⬝ᵥ w = 1) (huw : u ⬝ᵥ w = 0) :
    ((A *ᵥ (u ⨯₃ w)) ⬝ᵥ w) ^ 2 + ((A *ᵥ (u ⨯₃ w)) ⬝ᵥ (u ⨯₃ w)) ^ 2 = 1 := by
  have hnorm : (A *ᵥ (u ⨯₃ w)) ⬝ᵥ (A *ᵥ (u ⨯₃ w)) = 1 := by
    rw [dot_mulVec_mulVec A hA, cross_perp_left hu1 hw1 huw]
  rw [← hnorm, Aw2_expand hA hfix hu1 hw1 huw]
  have h2 : (u ⨯₃ w) ⬝ᵥ (u ⨯₃ w) = 1 := cross_perp_left hu1 hw1 huw
  have hww2 : w ⬝ᵥ (u ⨯₃ w) = 0 := by rw [dotProduct_comm]; exact dot_cross_w_w u w
  simp only [dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul,
    hw1, h2, dot_cross_w_w, hww2, dotProduct_comm u w, huw]
  ring

/-- `(A w) · (A (u × w)) = w · (u × w) = 0` в координатах: `a c + b d = 0`. -/
lemma Aw_dot_Aw2 (hA : Aᵀ * A = 1) (hfix : A *ᵥ u = u) (hu1 : u ⬝ᵥ u = 1)
    (hw1 : w ⬝ᵥ w = 1) (huw : u ⬝ᵥ w = 0) :
    ((A *ᵥ w) ⬝ᵥ w) * ((A *ᵥ (u ⨯₃ w)) ⬝ᵥ w)
      + ((A *ᵥ w) ⬝ᵥ (u ⨯₃ w)) * ((A *ᵥ (u ⨯₃ w)) ⬝ᵥ (u ⨯₃ w)) = 0 := by
  have h0 : (A *ᵥ w) ⬝ᵥ (A *ᵥ (u ⨯₃ w)) = 0 := by
    rw [dot_mulVec_mulVec A hA]
    rw [dotProduct_comm]
    exact dot_cross_w_w u w
  rw [← h0, Aw_expand hA hfix hu1 hw1 huw, Aw2_expand hA hfix hu1 hw1 huw]
  have h2 : (u ⨯₃ w) ⬝ᵥ (u ⨯₃ w) = 1 := cross_perp_left hu1 hw1 huw
  have hww2 : w ⬝ᵥ (u ⨯₃ w) = 0 := by rw [dotProduct_comm]; exact dot_cross_w_w u w
  simp only [dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul,
    hw1, h2, dot_cross_w_w, hww2, dotProduct_comm u w, huw]
  ring

/-- Из соотношений `a² + b² = 1`, `c² + d² = 1`, `a c + b d = 0`, `a d - b c = 1`
следует `d = a`, `c = -b` (матрица есть поворот). -/
lemma coeffs_eq (a b c d : ℝ) (h1 : a ^ 2 + b ^ 2 = 1) (_h2 : c ^ 2 + d ^ 2 = 1)
    (h3 : a * c + b * d = 0) (h4 : a * d - b * c = 1) : d = a ∧ c = -b := by
  have hd : d = a := by
    have key : d - a = b * (a * c + b * d) := by linear_combination a * h4 - d * h1
    rw [h3] at key; linarith
  have hc : c = -b := by
    have key : c + b = a * (a * c + b * d) := by linear_combination -c * h1 - b * h4
    rw [h3] at key; linarith
  exact ⟨hd, hc⟩

end RotationA

/-! ## 6. Сборка: `A = conjAct q` -/

section Assembly

/-- `ofVec u · ofVec u = -1` для единичного `u`. -/
lemma ofVec_self_mul (u : Fin 3 → ℝ) (hu1 : u ⬝ᵥ u = 1) : ofVec u * ofVec u = -1 := by
  rw [ofVec_mul_ofVec, cross_self]
  ext <;> simp [hu1]

/-- `q = c + s·u` коммутирует с чистым кватернионом `u`. -/
lemma rotQ_mul_comm (c s : ℝ) (u : Fin 3 → ℝ) (hu1 : u ⬝ᵥ u = 1) :
    (⟨c, s * u 0, s * u 1, s * u 2⟩ : H) * ofVec u
      = ofVec u * ⟨c, s * u 0, s * u 1, s * u 2⟩ := by
  ext <;>
  simp [ofVec, Matrix.vec3_dotProduct] at hu1 ⊢ <;>
  nlinarith [hu1]

/-- Линейное отображение `v ↦ im(q·v·q̄)` для кватерниона `q`. -/
noncomputable def conjLin (q : H) : (Fin 3 → ℝ) →ₗ[ℝ] (Fin 3 → ℝ) where
  toFun v := imVec (conjAct q (ofVec v))
  map_add' v w := by simp only [ofVec_add, imVec_add, map_add]
  map_smul' c v := by simp only [ofVec_smul, imVec_smul, map_smul, RingHom.id_apply]

@[simp] lemma conjLin_apply (q : H) (v : Fin 3 → ℝ) :
    conjLin q v = imVec (conjAct q (ofVec v)) := rfl

lemma cos_half_sub (θ : ℝ) :
    Real.cos (θ / 2) ^ 2 - Real.sin (θ / 2) ^ 2 = Real.cos θ := by
  have h := Real.cos_two_mul (θ / 2)
  rw [show 2 * (θ / 2) = θ by ring] at h
  have h2 := Real.sin_sq_add_cos_sq (θ / 2)
  linarith [h, h2]

lemma two_sin_cos_half (θ : ℝ) :
    2 * Real.sin (θ / 2) * Real.cos (θ / 2) = Real.sin θ := by
  rw [← Real.sin_two_mul (θ / 2)]; congr 1; ring

/-- **Сюръективность** `S³ → SO(3)`: для любой ортогональной `A` с `det A = 1`
существует единичный кватернион `q` с `conjAct q = A` на векторах. -/
theorem conjAct_surjective (A : Matrix (Fin 3) (Fin 3) ℝ) (horth : A * Aᵀ = 1)
    (hdet : A.det = 1) :
    ∃ q : H, Quaternion.normSq q = 1 ∧ ∀ v : Fin 3 → ℝ, imVec (conjAct q (ofVec v)) = A *ᵥ v := by
  have hA : Aᵀ * A = 1 := mul_eq_one_comm.mp horth
  obtain ⟨u0, hu0ne, hu0fix⟩ := exists_fixed_vector A horth hdet
  set u := (√(u0 ⬝ᵥ u0))⁻¹ • u0 with hudef
  have hu1 : u ⬝ᵥ u = 1 := normalized_dot u0 hu0ne
  have hufix : A *ᵥ u = u := normalized_fixed A u0 hu0fix
  have hu0 : u ≠ 0 := by intro h; rw [h] at hu1; simp at hu1
  obtain ⟨w, hw1, huw⟩ := exists_unit_perp u hu0 hu1
  set a := (A *ᵥ w) ⬝ᵥ w with hadef
  set b := (A *ᵥ w) ⬝ᵥ (u ⨯₃ w) with hbdef
  set c := (A *ᵥ (u ⨯₃ w)) ⬝ᵥ w with hcdef
  set d := (A *ᵥ (u ⨯₃ w)) ⬝ᵥ (u ⨯₃ w) with hddef
  have ha : a ^ 2 + b ^ 2 = 1 := Aw_norm hA hufix hu1 hw1 huw
  have hc : c ^ 2 + d ^ 2 = 1 := Aw2_norm hA hufix hu1 hw1 huw
  have hac : a * c + b * d = 0 := Aw_dot_Aw2 hA hufix hu1 hw1 huw
  have had : a * d - b * c = 1 := det_relation hA hdet hufix hu1 hu0 hw1 huw
  obtain ⟨hda, hcb⟩ := coeffs_eq a b c d ha hc hac had
  obtain ⟨θ, hcos, hsin⟩ := exists_cos_eq_sin_eq a b ha
  refine ⟨⟨Real.cos (θ / 2), Real.sin (θ / 2) * u 0, Real.sin (θ / 2) * u 1,
    Real.sin (θ / 2) * u 2⟩, ?_, ?_⟩
  · rw [Quaternion.normSq_def']
    have h2 := Real.cos_sq_add_sin_sq (θ / 2)
    have hu : u 0 ^ 2 + u 1 ^ 2 + u 2 ^ 2 = 1 := by
      rw [Matrix.vec3_dotProduct] at hu1; nlinarith [hu1]
    nlinarith [h2, hu]
  · have hqcomm : (⟨Real.cos (θ / 2), Real.sin (θ / 2) * u 0, Real.sin (θ / 2) * u 1,
        Real.sin (θ / 2) * u 2⟩ : H) * ofVec u
        = ofVec u * ⟨Real.cos (θ / 2), Real.sin (θ / 2) * u 0, Real.sin (θ / 2) * u 1,
          Real.sin (θ / 2) * u 2⟩ :=
      rotQ_mul_comm _ _ u hu1
    have hqnorm : Quaternion.normSq (⟨Real.cos (θ / 2), Real.sin (θ / 2) * u 0,
        Real.sin (θ / 2) * u 1, Real.sin (θ / 2) * u 2⟩ : H) = 1 := by
      rw [Quaternion.normSq_def']
      have h2 := Real.cos_sq_add_sin_sq (θ / 2)
      have hu : u 0 ^ 2 + u 1 ^ 2 + u 2 ^ 2 = 1 := by
        rw [Matrix.vec3_dotProduct] at hu1; nlinarith [hu1]
      nlinarith [h2, hu]
    have hRu : conjLin (⟨Real.cos (θ / 2), Real.sin (θ / 2) * u 0, Real.sin (θ / 2) * u 1,
        Real.sin (θ / 2) * u 2⟩ : H) u = A *ᵥ u := by
      rw [hufix, conjLin_apply, conjAct_eq_of_comm _ u hqnorm hqcomm, imVec_ofVec]
    have hRw : conjLin (⟨Real.cos (θ / 2), Real.sin (θ / 2) * u 0, Real.sin (θ / 2) * u 1,
        Real.sin (θ / 2) * u 2⟩ : H) w = A *ᵥ w := by
      rw [conjLin_apply, rodrigues_perp _ _ u w huw, hu1, mul_one,
        cos_half_sub, show 2 * Real.cos (θ / 2) * Real.sin (θ / 2) = Real.sin θ by
          rw [show 2 * Real.cos (θ / 2) * Real.sin (θ / 2)
              = 2 * Real.sin (θ / 2) * Real.cos (θ / 2) by ring, two_sin_cos_half],
        hcos, hsin, Aw_expand hA hufix hu1 hw1 huw]
    have hRw2 : conjLin (⟨Real.cos (θ / 2), Real.sin (θ / 2) * u 0, Real.sin (θ / 2) * u 1,
        Real.sin (θ / 2) * u 2⟩ : H) (u ⨯₃ w) = A *ᵥ (u ⨯₃ w) := by
      rw [conjLin_apply, rodrigues_perp _ _ u (u ⨯₃ w) (by rw [dotProduct_comm]; exact dot_cross_w_u u w),
        hu1, mul_one, cos_half_sub,
        show 2 * Real.cos (θ / 2) * Real.sin (θ / 2) = Real.sin θ by
          rw [show 2 * Real.cos (θ / 2) * Real.sin (θ / 2)
              = 2 * Real.sin (θ / 2) * Real.cos (θ / 2) by ring, two_sin_cos_half],
        hcos, hsin, u_cross_w2 hu1 huw, Aw2_expand hA hufix hu1 hw1 huw,
        ← hcdef, ← hddef, hda, hcb]
      module
    have hli := linearIndependent_uvw hu1 hw1 huw
    have hcard : Fintype.card (Fin 3) = Module.finrank ℝ (Fin 3 → ℝ) := by
      rw [Module.finrank_fin_fun]; simp
    set bb := basisOfLinearIndependentOfCardEqFinrank hli hcard with hbb
    have hbi : ∀ i, bb i = ![u, w, u ⨯₃ w] i := fun i => by
      rw [hbb]
      exact congrFun (coe_basisOfLinearIndependentOfCardEqFinrank hli hcard) i
    have hLM : conjLin (⟨Real.cos (θ / 2), Real.sin (θ / 2) * u 0, Real.sin (θ / 2) * u 1,
        Real.sin (θ / 2) * u 2⟩ : H) = A.mulVecLin := by
      apply bb.ext
      intro i
      rw [hbi i]
      fin_cases i
      · simpa using hRu
      · simpa using hRw
      · simpa using hRw2
    intro v
    simpa using LinearMap.congr_fun hLM v

end Assembly

end Tev.L00.SpinCovering.Surjectivity
