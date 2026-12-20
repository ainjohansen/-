import Mathlib
import Mathlib.Analysis.Quaternion
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.LinearAlgebra.CrossProduct
import Mathlib.LinearAlgebra.Matrix.ToLinearEquiv

/-!
# Задание 1: накрытие Spin(3) ≅ S³ → SO(3) через кватернионы

Сопряжение единичным кватернионом `q ↦ (v ↦ q · v · q̄)` реализовано как
настоящий линейный оператор `conjAct q`. Доказано:

* `conjAct` — гомоморфизм `S³ → O(3)`: `conjAct (q·r) = conjAct q · conjAct r`;
* чисто мнимые (векторные) кватернионы `v` (`v̄ = -v`) переходят в чисто мнимые,
  а квадрат нормы сохраняется (`conjAct_normSq`) — то есть это изометрия
  трёхмерного векторного подпространства;
* ядро на единичных кватернионах ровно `{±1}` (`eq_pm_one_of_conjAct_id`);
* подъём поворота: `rot θ = cos(θ/2) + sin(θ/2)·i` действует как поворот на
  угол `θ` в плоскости `(j, k)` (`conjAct_rot_j`), при этом
  `rot (2π) = -1`, а `rot (4π) = 1`: полный оборот на `2π` поднимается в `-1`,
  а на `4π` — обратно в `1` (`rot_two_pi`, `rot_four_pi`, `conjAct_rot_two_pi`).

## Векторная алгебра кватернионов (вклад в ось–угол)

Векторная часть кватерниона `q` отождествляется с элементом `Fin 3 → ℝ`
(`imVec`, `ofVec`). Доказаны:

* формула умножения векторных частей `im (a·b) = a.re·b.im + b.re·a.im + a.im × b.im`;
* произведение двух чистых кватернионов `v·w = -⟨v,w⟩ + (v × w)` (`ofVec_mul_ofVec`),
  где скалярная часть — минус скалярное произведение, векторная — векторное;
* **формула Родрига** для сопряжения `imVec_conjAct`:
  `im(q·v·q̄) = (q.re² - |im q|²)·v + 2(im q·v)·im q + 2·q.re·(im q × v)`;
* если `q` коммутирует с `v`, то `conjAct q` фиксирует `v` (`conjAct_eq_of_comm`);
* **плоскостная формула Родрига** `rodrigues_perp`: для `q = c + s·u` и `w ⊥ u`
  имеем `im(q·w·q̄) = (c² - s²|u|²)·w + 2cs·(u × w)` — вращение в плоскости
  `(w, u × w)`; вспомогательные тождества для векторного произведения
  (`cross_dot_self`, `dot_cross_left`, `dot_cross_right`).

## Геометрия `SO(3)`: существование оси

Через ортогональность (`Aᵀ·A = 1`) доказаны сохранение скалярного произведения
(`dot_mulVec_mulVec`) и векторного произведения (`cross_mulVec`) при `det A = 1`.
Из `det(A - 1) = 0` выводится, что у `A ∈ SO(3)` есть ненулевой неподвижный
вектор — ось вращения (`exists_fixed_vector`, теорема Эйлера о вращении, часть
«существование оси»).

Полная сюръективность `S³ → SO(3)` (угол поворота и сборка `A = conjAct q`)
формализована в модуле `Task01b_Surjectivity`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
set_option linter.unreachableTactic false
set_option linter.style.setOption false
set_option linter.flexible false

namespace Tev.L00.SpinCovering.Quat

/-- Кватернионы над `ℝ`. -/
abbrev H := Quaternion ℝ

/-- Базисные мнимые единицы. -/
def iQ : H := ⟨0, 1, 0, 0⟩
def jQ : H := ⟨0, 0, 1, 0⟩
def kQ : H := ⟨0, 0, 0, 1⟩

/-- Сопряжение кватернионом `q`: `v ↦ q · v · q̄` как линейный оператор. -/
noncomputable def conjAct (q : H) : H →ₗ[ℝ] H := LinearMap.mulLeftRight ℝ (q, star q)

lemma conjAct_apply (q v : H) : conjAct q v = q * v * star q := by
  simp [conjAct, LinearMap.mulLeftRight_apply]

lemma conjAct_one : conjAct (1 : H) = 1 := by
  ext v <;> rw [conjAct_apply, star_one, mul_one, one_mul] <;> rfl

lemma conjAct_neg_one : conjAct (-1 : H) = 1 := by
  ext v <;> rw [conjAct_apply] <;> simp

/-- `conjAct` — гомоморфизм по умножению. -/
lemma conjAct_mul (q r : H) : conjAct (q * r) = conjAct q * conjAct r := by
  apply LinearMap.ext
  intro v
  change conjAct (q * r) v = conjAct q (conjAct r v)
  rw [conjAct_apply, conjAct_apply, conjAct_apply, star_mul]
  noncomm_ring

lemma conjAct_star_self (q : H) (hq : Quaternion.normSq q = 1) :
    conjAct q * conjAct (star q) = 1 := by
  rw [← conjAct_mul, Quaternion.self_mul_star, hq]
  norm_num
  exact conjAct_one

lemma conjAct_neg (q : H) : conjAct (-q) = conjAct q := by
  apply LinearMap.ext; intro v
  change conjAct (-q) v = conjAct q v
  rw [conjAct_apply, conjAct_apply, star_neg]
  noncomm_ring

/-! ## Сохранение векторного подпространства и нормы -/

/-- Для чисто мнимого `v` (`v̄ = -v`) сопряжение снова чисто мнимое. -/
lemma star_conj_pure (q v : H) (hv : star v = -v) :
    star (q * v * star q) = - (q * v * star q) := by
  rw [star_mul, star_mul, star_star, hv, neg_mul, mul_neg, mul_assoc]

lemma conjAct_pure_re (q v : H) (hv : star v = -v) : (q * v * star q).re = 0 :=
  Quaternion.star_eq_neg.mp (star_conj_pure q v hv)

/-- Единичный кватернион сохраняет квадрат нормы (изометрия). -/
lemma conjAct_normSq (q v : H) (hq : Quaternion.normSq q = 1) :
    Quaternion.normSq (conjAct q v) = Quaternion.normSq v := by
  rw [conjAct_apply, map_mul, map_mul, Quaternion.normSq_star, hq]
  ring

/-! ## Ядро на единичных кватернионах равно `{±1}` -/

lemma commute_of_conjAct_id (q : H) (hq : Quaternion.normSq q = 1) (h : conjAct q = 1) (v : H) :
    q * v = v * q := by
  have hv : q * v * star q = v := by
    have := congrArg (fun f : H →ₗ[ℝ] H => f v) h
    rw [conjAct_apply] at this
    change q * v * star q = v at this
    exact this
  have hthis := congrArg (fun w => w * q) hv
  have hleft : q * v * star q * q = q * v := by
    rw [mul_assoc (q * v) (star q) q, Quaternion.star_mul_self, hq]
    simp
  rw [hleft] at hthis
  exact hthis

lemma im_zero_of_comm (q : H) (hi : q * iQ = iQ * q) (hj : q * jQ = jQ * q) :
    q.imI = 0 ∧ q.imJ = 0 ∧ q.imK = 0 := by
  have h1 : q.imK = 0 := by
    have := congrArg (fun x : H => x.imJ) hi
    simp [iQ, Quaternion.imJ_mul] at this
    linarith
  have h2 : q.imJ = 0 := by
    have := congrArg (fun x : H => x.imK) hi
    simp [iQ, Quaternion.imK_mul] at this
    linarith
  have h3 : q.imI = 0 := by
    have := congrArg (fun x : H => x.imK) hj
    simp [jQ, Quaternion.imK_mul] at this
    linarith
  exact ⟨h3, h2, h1⟩

/-- Ядро гомоморфизма `S³ → O(3)` состоит ровно из `±1`. -/
lemma eq_pm_one_of_conjAct_id (q : H) (hq : Quaternion.normSq q = 1) (h : conjAct q = 1) :
    q = 1 ∨ q = -1 := by
  have hi := commute_of_conjAct_id q hq h iQ
  have hj := commute_of_conjAct_id q hq h jQ
  obtain ⟨hI, hJ, hK⟩ := im_zero_of_comm q hi hj
  have hqeq : q = (q.re : H) := by
    ext <;> simp [hI, hJ, hK]
  have hre : q.re ^ 2 = 1 := by
    have := hq
    rw [hqeq, Quaternion.normSq_coe] at this
    exact this
  rcases sq_eq_one_iff.mp hre with h1 | h1
  · left; rw [hqeq, h1]; simp
  · right; rw [hqeq, h1]; simp [Quaternion.coe_neg]

/-! ## Подъём поворота: `2π ↦ -1`, `4π ↦ 1` -/

/-- Единичный кватернион `cos(θ/2) + sin(θ/2)·i`. -/
noncomputable def rot (θ : ℝ) : H := ⟨Real.cos (θ / 2), Real.sin (θ / 2), 0, 0⟩

lemma normSq_rot (θ : ℝ) : Quaternion.normSq (rot θ) = 1 := by
  rw [Quaternion.normSq_def']
  simp [rot, Real.cos_sq_add_sin_sq]

lemma rot_two_pi : rot (2 * Real.pi) = -1 := by
  ext <;> simp [rot, Real.cos_pi, Real.sin_pi]

lemma rot_four_pi : rot (4 * Real.pi) = 1 := by
  have h : 4 * Real.pi / 2 = 2 * Real.pi := by ring
  ext <;> simp [rot, h, Real.cos_two_pi, Real.sin_two_pi]

lemma rot_two_pi_ne_one : rot (2 * Real.pi) ≠ 1 := by
  rw [rot_two_pi]
  intro h
  have := congrArg (fun q : H => q.re) h
  norm_num at this

/-- Поворот на `2π` действует тождественно, хотя сам кватернион равен `-1`. -/
lemma conjAct_rot_two_pi : conjAct (rot (2 * Real.pi)) = 1 := by
  rw [rot_two_pi, conjAct_neg_one]

/-- `conjAct (rot θ)` поворачивает плоскость `(j, k)` на угол `θ`. -/
lemma conjAct_rot_j (θ : ℝ) :
    conjAct (rot θ) jQ = Real.cos θ • jQ + Real.sin θ • kQ := by
  have hθ : θ = 2 * (θ / 2) := by ring
  have hc : Real.cos θ = Real.cos (θ/2) ^ 2 - Real.sin (θ/2) ^ 2 := by
    nth_rewrite 1 [hθ]; rw [Real.cos_two_mul]
    have := Real.cos_sq_add_sin_sq (θ/2); linarith
  have hs : Real.sin θ = 2 * Real.sin (θ/2) * Real.cos (θ/2) := by
    nth_rewrite 1 [hθ]; rw [Real.sin_two_mul]
  ext <;>
    simp [conjAct_apply, rot, jQ, kQ, Quaternion.re_mul, Quaternion.imI_mul,
      Quaternion.imJ_mul, Quaternion.imK_mul] <;>
    (try rw [hc]) <;> (try rw [hs]) <;> ring

/-- `conjAct (rot θ)` действует на `k` как поворот на `θ` в плоскости `(j, k)`. -/
lemma conjAct_rot_k (θ : ℝ) :
    conjAct (rot θ) kQ = - Real.sin θ • jQ + Real.cos θ • kQ := by
  have hθ : θ = 2 * (θ / 2) := by ring
  have hc : Real.cos θ = Real.cos (θ/2) ^ 2 - Real.sin (θ/2) ^ 2 := by
    nth_rewrite 1 [hθ]; rw [Real.cos_two_mul]
    have := Real.cos_sq_add_sin_sq (θ/2); linarith
  have hs : Real.sin θ = 2 * Real.sin (θ/2) * Real.cos (θ/2) := by
    nth_rewrite 1 [hθ]; rw [Real.sin_two_mul]
  ext <;>
    simp [conjAct_apply, rot, jQ, kQ, Quaternion.re_mul, Quaternion.imI_mul,
      Quaternion.imJ_mul, Quaternion.imK_mul] <;>
    (try rw [hc]) <;> (try rw [hs]) <;> ring

/-- Матрица действия `conjAct (rot θ)` в базисе `(j, k)` — стандартный поворот. -/
theorem conjAct_rot_rotation_matrix (θ : ℝ) :
    conjAct (rot θ) jQ = Real.cos θ • jQ + Real.sin θ • kQ ∧
    conjAct (rot θ) kQ = - Real.sin θ • jQ + Real.cos θ • kQ :=
  ⟨conjAct_rot_j θ, conjAct_rot_k θ⟩

/-- Шаг «ось–угол», часть 4: для любых `a, b` с `a² + b² = 1` существует угол `θ`
с `cos θ = a` и `sin θ = b`. Через сюръективность показательной карты окружности
`Circle.exp : ℝ → Circle`. -/
theorem exists_cos_eq_sin_eq (a b : ℝ) (h : a ^ 2 + b ^ 2 = 1) :
    ∃ θ : ℝ, Real.cos θ = a ∧ Real.sin θ = b := by
  have hz : ‖Complex.mk a b‖ = 1 := by
    rw [Complex.norm_def]
    have : Complex.normSq (Complex.mk a b) = 1 := by
      rw [Complex.normSq_apply]; simpa [pow_two] using h
    rw [this]; simp
  let z : Circle := ⟨Complex.mk a b, mem_sphere_zero_iff_norm.mpr hz⟩
  obtain ⟨θ, hθ⟩ := Circle.exp_surjective z
  have hc : (Circle.exp θ : ℂ) = Complex.mk a b := by rw [hθ]
  have hexp : Complex.exp (θ * Complex.I) = Complex.mk a b := by
    rw [← Circle.coe_exp]; exact hc
  refine ⟨θ, ?_, ?_⟩
  · have := congrArg Complex.re hexp
    rw [Complex.exp_ofReal_mul_I_re] at this; simpa using this
  · have := congrArg Complex.im hexp
    rw [Complex.exp_ofReal_mul_I_im] at this; simpa using this

/-- `rot θ` коммутирует с `i`, поэтому `conjAct (rot θ)` фиксирует ось `i`. -/
lemma conjAct_rot_i (θ : ℝ) : conjAct (rot θ) iQ = iQ := by
  rw [conjAct_apply]
  have hcomm : iQ * rot θ = rot θ * iQ := by
    ext <;> simp [iQ, rot, Quaternion.re_mul, Quaternion.imI_mul, Quaternion.imJ_mul,
      Quaternion.imK_mul] <;> ring
  have hnorm : rot θ * star (rot θ) = 1 := by
    rw [Quaternion.self_mul_star, normSq_rot]; norm_num
  rw [← hcomm, mul_assoc, hnorm, mul_one]

/-- Двойное накрытие: добавление `2π` к углу меняет знак кватерниона. -/
lemma rot_add_two_pi (θ : ℝ) : rot (θ + 2 * Real.pi) = - rot θ := by
  ext <;> simp [rot, show (θ + 2 * Real.pi) / 2 = θ / 2 + Real.pi by ring,
    Real.cos_add_pi, Real.sin_add_pi]

/-- Период `4π`: добавление `4π` возвращает тот же кватернион. -/
lemma rot_add_four_pi (θ : ℝ) : rot (θ + 4 * Real.pi) = rot θ := by
  have h := rot_add_two_pi (θ + 2 * Real.pi)
  rw [show θ + 2 * Real.pi + 2 * Real.pi = θ + 4 * Real.pi by ring] at h
  rw [h, rot_add_two_pi, neg_neg]

/-! ## Фактор перестановки из накрытия (вместо постулата `cos(2πS)`) -/

/-- Фактор голономии перестановки как скалярная часть поднятого поворота
`rot (4πS)` (спинорная фаза полного оборота `2π` на спин `S`). -/
noncomputable def exchangeFromCovering (S : ℝ) : ℝ := (rot (4 * Real.pi * S)).re

/-- Он совпадает с классической формулой `cos(2πS)`, но теперь это *теорема*. -/
lemma exchangeFromCovering_eq (S : ℝ) :
    exchangeFromCovering S = Real.cos (2 * Real.pi * S) := by
  dsimp [exchangeFromCovering, rot]
  rw [show 4 * Real.pi * S / 2 = 2 * Real.pi * S by ring]

/-- При полуцелом спине `S = 1/2` фактор равен `-1`. -/
lemma exchangeFromCovering_half : exchangeFromCovering (1 / 2) = -1 := by
  dsimp [exchangeFromCovering]
  have h : 4 * Real.pi * (1 / 2 : ℝ) = 2 * Real.pi := by ring
  rw [h, rot_two_pi]; rfl

/-- При `S = 1` фактор равен `+1` (поворот на `4π`). -/
lemma exchangeFromCovering_one : exchangeFromCovering 1 = 1 := by
  dsimp [exchangeFromCovering]
  have h : 4 * Real.pi * (1 : ℝ) = 4 * Real.pi := by ring
  rw [h, rot_four_pi]; rfl

/-- Сводка ключевых фактов двулистного накрытия. -/
theorem spin_double_cover :
    conjAct (rot (2 * Real.pi)) = 1 ∧ rot (2 * Real.pi) = -1 ∧ rot (2 * Real.pi) ≠ 1 ∧
    conjAct (rot (4 * Real.pi)) = 1 ∧ rot (4 * Real.pi) = 1 ∧
    (∀ q : H, Quaternion.normSq q = 1 → conjAct q = 1 → q = 1 ∨ q = -1) := by
  refine ⟨conjAct_rot_two_pi, rot_two_pi, rot_two_pi_ne_one, ?_, rot_four_pi, ?_⟩
  · rw [rot_four_pi, conjAct_one]
  · intro q hq h
    exact eq_pm_one_of_conjAct_id q hq h





open scoped Matrix

/-- Vector part of a quaternion as an element of `Fin 3 → ℝ`. -/
def imVec (q : H) : Fin 3 → ℝ := ![q.imI, q.imJ, q.imK]

/-- Pure quaternion from a vector. -/
def ofVec (v : Fin 3 → ℝ) : H := ⟨0, v 0, v 1, v 2⟩

@[simp] lemma imVec_ofVec (v : Fin 3 → ℝ) : imVec (ofVec v) = v := by
  ext i; fin_cases i <;> rfl

lemma re_ofVec (v : Fin 3 → ℝ) : (ofVec v).re = 0 := rfl

lemma star_ofVec (v : Fin 3 → ℝ) : star (ofVec v) = - ofVec v := by
  ext <;> simp [ofVec]

lemma imVec_add (q r : H) : imVec (q + r) = imVec q + imVec r := by
  ext i; fin_cases i <;> simp [imVec]

lemma imVec_smul (c : ℝ) (q : H) : imVec (c • q) = c • imVec q := by
  ext i; fin_cases i <;> simp [imVec]

lemma imVec_neg (q : H) : imVec (-q) = - imVec q := by
  ext i; fin_cases i <;> simp [imVec]

lemma imVec_star (q : H) : imVec (star q) = - imVec q := by
  ext i; fin_cases i <;> simp [imVec]

lemma ofVec_add (v w : Fin 3 → ℝ) : ofVec (v + w) = ofVec v + ofVec w := by
  ext <;> simp [ofVec]

lemma ofVec_smul (c : ℝ) (v : Fin 3 → ℝ) : ofVec (c • v) = c • ofVec v := by
  ext <;> simp [ofVec]

lemma ofVec_neg (v : Fin 3 → ℝ) : ofVec (-v) = - ofVec v := by
  ext <;> simp [ofVec]

/-- Decomposition of a quaternion into its real and vector parts. -/
lemma ofVec_imVec_add_re (q : H) : ofVec (imVec q) + (q.re : H) = q := by
  ext <;> simp [ofVec, imVec]

/-- Vector-part multiplication: `im (a * b) = a.re • b.im + b.re • a.im + a.im × b.im`. -/
lemma imVec_mul (a b : H) :
    imVec (a * b) = a.re • imVec b + b.re • imVec a + imVec a ⨯₃ imVec b := by
  ext i
  fin_cases i <;>
  simp [imVec, Quaternion.imI_mul, Quaternion.imJ_mul, Quaternion.imK_mul, cross_apply] <;> ring

/-- Real part of a product of two vectors: `-(inner product)`. -/
lemma re_ofVec_mul_ofVec (v w : Fin 3 → ℝ) :
    (ofVec v * ofVec w).re = - (v ⬝ᵥ w) := by
  simp [ofVec, Quaternion.re_mul, Matrix.vec3_dotProduct]
  ring

lemma normSq_ofVec (v : Fin 3 → ℝ) : Quaternion.normSq (ofVec v) = v ⬝ᵥ v := by
  rw [Quaternion.normSq_def', Matrix.vec3_dotProduct]
  simp [ofVec, pow_two]

set_option maxHeartbeats 800000 in
-- `ofVec_mul_ofVec` expands all 16 quaternion products; the default budget is tight.
lemma ofVec_mul_ofVec (v w : Fin 3 → ℝ) :
    ofVec v * ofVec w = ⟨- (v ⬝ᵥ w), (v ⨯₃ w) 0, (v ⨯₃ w) 1, (v ⨯₃ w) 2⟩ := by
  ext
  · simp only [ofVec, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val, Quaternion.re_mul, Matrix.vec3_dotProduct]
    ring
  · simp only [ofVec, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val, Quaternion.imI_mul, cross_apply]
    ring
  · simp only [ofVec, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val, Quaternion.imJ_mul, cross_apply]
    ring
  · simp only [ofVec, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
      Matrix.cons_val, Quaternion.imK_mul, cross_apply]
    ring

/-- Rodrigues formula for `conjAct` on a vector. -/
lemma imVec_conjAct (q : H) (v : Fin 3 → ℝ) :
    imVec (conjAct q (ofVec v)) =
      (q.re ^ 2 - imVec q ⬝ᵥ imVec q) • v + (2 * (imVec q ⬝ᵥ v)) • imVec q
        + (2 * q.re) • (imVec q ⨯₃ v) := by
  rw [conjAct_apply]
  ext i
  fin_cases i <;>
  simp only [imVec, ofVec, Pi.add_apply, Pi.smul_apply, Pi.neg_apply, smul_eq_mul,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons, Matrix.cons_val,
    Matrix.vec3_dotProduct, cross_apply, Quaternion.re_mul, Quaternion.imI_mul,
    Quaternion.imJ_mul, Quaternion.imK_mul, Quaternion.re_star, Quaternion.imI_star,
    Quaternion.imJ_star, Quaternion.imK_star, Fin.reduceFinMk] <;> ring

/-- Если единичный `q` коммутирует с чистым кватернионом `v`, то сопряжение фиксирует `v`. -/
lemma conjAct_eq_of_comm (q : H) (v : Fin 3 → ℝ) (hq : Quaternion.normSq q = 1)
    (hcomm : q * ofVec v = ofVec v * q) : conjAct q (ofVec v) = ofVec v := by
  have hqq : q * star q = 1 := by
    rw [Quaternion.normSq_def] at hq
    rw [Quaternion.mul_star_eq_coe, hq]
    simp
  rw [conjAct_apply, hcomm, mul_assoc, hqq, mul_one]



/-! ## Axis-angle core -/

open Matrix in
/-- An orthogonal matrix preserves the dot product. -/
lemma dot_mulVec_mulVec (A : Matrix (Fin 3) (Fin 3) ℝ) (hA : Aᵀ * A = 1) (x y : Fin 3 → ℝ) :
    (A *ᵥ x) ⬝ᵥ (A *ᵥ y) = x ⬝ᵥ y := by
  simp_rw [dotProduct_mulVec, ← vecMul_transpose]
  rw [vecMul_vecMul, hA]
  simp

open Matrix in
/-- Determinant of the matrix with rows `x, y, z`. -/
noncomputable def det3 (x y z : Fin 3 → ℝ) : ℝ := Matrix.det (Matrix.of ![x, y, z])

open Matrix in
/-- `x ⬝ᵥ y ⨯₃ z` is the determinant of the matrix with rows `x, y, z`. -/
lemma triple_eq_det3 (x y z : Fin 3 → ℝ) : x ⬝ᵥ y ⨯₃ z = det3 x y z := by
  rw [triple_product_eq_det]
  unfold det3
  rfl

open Matrix in
/-- Rows transform as `row_i(X) ↦ A *ᵥ row_i(X)`, hence the determinant picks up `det A`. -/
lemma det3_rows (A : Matrix (Fin 3) (Fin 3) ℝ) (x y z : Fin 3 → ℝ) :
    det3 (A *ᵥ x) (A *ᵥ y) (A *ᵥ z) = A.det * det3 x y z := by
  have hmat : (Matrix.of ![A *ᵥ x, A *ᵥ y, A *ᵥ z] : Matrix (Fin 3) (Fin 3) ℝ)
      = Matrix.of ![x, y, z] * Aᵀ := by
    ext i j
    fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, Matrix.cons_val, Fin.sum_univ_three, mulVec, dotProduct,
      Matrix.transpose_apply] <;> ring
  unfold det3
  rw [hmat, Matrix.det_mul, Matrix.det_transpose, mul_comm]


open Matrix in
/-- An orthogonal matrix with determinant `1` preserves the cross product. -/
lemma cross_mulVec (A : Matrix (Fin 3) (Fin 3) ℝ) (hA : Aᵀ * A = 1) (hdet : A.det = 1)
    (x y : Fin 3 → ℝ) : (A *ᵥ x) ⨯₃ (A *ᵥ y) = A *ᵥ (x ⨯₃ y) := by
  have horth : A * Aᵀ = 1 := (mul_eq_one_comm.mp hA)
  ext k
  have key : ∀ w : Fin 3 → ℝ, w k = w ⬝ᵥ Pi.single k 1 := fun w => by
    rw [dotProduct_single, mul_one]
  set v : Fin 3 → ℝ := Aᵀ *ᵥ Pi.single k 1 with hvdef
  have hv : A *ᵥ v = Pi.single k 1 := by rw [hvdef, mulVec_mulVec, horth, one_mulVec]
  rw [key ((A *ᵥ x) ⨯₃ (A *ᵥ y)), key (A *ᵥ (x ⨯₃ y)), ← hv]
  have h1 : ((A *ᵥ x) ⨯₃ (A *ᵥ y)) ⬝ᵥ (A *ᵥ v) = det3 v x y := by
    rw [dotProduct_comm, triple_eq_det3, det3_rows, hdet, one_mul]
  have h2 : (A *ᵥ (x ⨯₃ y)) ⬝ᵥ (A *ᵥ v) = det3 v x y := by
    rw [dot_mulVec_mulVec A hA, dotProduct_comm, triple_eq_det3]
  rw [h1, h2]

open Matrix in
/-- An element of `SO(3)` (orthogonal, `det = 1`) has a nonzero fixed vector: its axis. -/
theorem exists_fixed_vector (A : Matrix (Fin 3) (Fin 3) ℝ)
    (horth : A * Aᵀ = 1) (hdet : A.det = 1) :
    ∃ u : Fin 3 → ℝ, u ≠ 0 ∧ A *ᵥ u = u := by
  have hAinv : Aᵀ * A = 1 := mul_eq_one_comm.mp horth
  have hdet0 : (A - 1).det = 0 := by
    have h1 : A - 1 = A * (1 - Aᵀ) := by rw [mul_sub, mul_one, horth]
    have heq : (A - 1).det = (1 - A).det := by
      rw [h1, Matrix.det_mul, hdet, one_mul]
      rw [← Matrix.det_transpose (1 - Aᵀ)]
      simp [Matrix.transpose_sub, Matrix.transpose_one]
    have hneg : (1 - A).det = - (A - 1).det := by
      rw [show (1 - A) = -(A - 1) by abel, Matrix.det_neg]
      norm_num
    rw [hneg] at heq
    linarith
  obtain ⟨u, hu0, hu⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hdet0
  refine ⟨u, hu0, ?_⟩
  rw [sub_mulVec, one_mulVec, sub_eq_zero] at hu
  exact hu



/-! ## Плоскостная формула Родрига -/


/-- Norm squared of a cross product (Binet–Cauchy). -/
lemma cross_dot_self (u w : Fin 3 → ℝ) :
    (u ⨯₃ w) ⬝ᵥ (u ⨯₃ w) = (u ⬝ᵥ u) * (w ⬝ᵥ w) - (u ⬝ᵥ w) ^ 2 := by
  have := cross_dot_cross u w u w
  rw [dotProduct_comm w u] at this
  rw [pow_two]
  exact this

/-- `u × w` is orthogonal to `u`. -/
lemma dot_cross_left (u w : Fin 3 → ℝ) : u ⬝ᵥ (u ⨯₃ w) = 0 := dot_self_cross u w

/-- `u × w` is orthogonal to `w`. -/
lemma dot_cross_right (u w : Fin 3 → ℝ) : w ⬝ᵥ (u ⨯₃ w) = 0 := dot_cross_self u w

/-- Rodrigues formula for a unit quaternion `q = c + s·u` (`c² + s²|u|² = 1`): the vector
`w ⊥ u` is rotated by angle `2·arctan(s/c)` in the plane spanned by `w` and `u × w`. -/
lemma rodrigues_perp (c s : ℝ) (u w : Fin 3 → ℝ) (huw : u ⬝ᵥ w = 0) :
    imVec (conjAct ⟨c, s * u 0, s * u 1, s * u 2⟩ (ofVec w)) =
      (c ^ 2 - s ^ 2 * (u ⬝ᵥ u)) • w + (2 * c * s) • (u ⨯₃ w) := by
  have h1 := imVec_conjAct ⟨c, s * u 0, s * u 1, s * u 2⟩ w
  have him : imVec (⟨c, s * u 0, s * u 1, s * u 2⟩ : H) = s • u := by
    ext i; fin_cases i <;> simp [imVec]
  have hre : (⟨c, s * u 0, s * u 1, s * u 2⟩ : H).re = c := rfl
  have hdot : imVec (⟨c, s * u 0, s * u 1, s * u 2⟩ : H) ⬝ᵥ w = 0 := by
    rw [him]; simp [huw]
  have hdot2 : imVec (⟨c, s * u 0, s * u 1, s * u 2⟩ : H) ⬝ᵥ
      imVec (⟨c, s * u 0, s * u 1, s * u 2⟩ : H) = s ^ 2 * (u ⬝ᵥ u) := by
    rw [him]
    simp only [smul_dotProduct, dotProduct_smul, smul_eq_mul]
    ring
  rw [h1, hdot, hdot2, hre, him]
  simp only [map_smul, mul_zero, zero_mul, zero_smul, add_zero]
  rw [LinearMap.smul_apply, smul_smul, show (2 * c) * s = 2 * c * s by ring]


end Tev.L00.SpinCovering.Quat
