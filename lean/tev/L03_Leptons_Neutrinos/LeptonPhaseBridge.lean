import Mathlib
import tev.L02_Topology_Quantum.CliffordTorus

/-!
# Тестовая ветка L08: лагранжиан фазовой моды `θ`

Явный лагранжиан `L(θ, θ̇) = ½ θ̇² − V(θ)`, где потенциал
`V(θ) = ½ p² θ² − q θ` (упругая жёсткость `p²` от полоидальной моды тора,
работа `q θ` тороидального винтового числа). Из него выводим:
* уравнение движения `θ̈ = −V'(θ) = −p² θ + q`;
* условную квадратичную параметризацию `θ* = q / p²` и её устойчивость (`V'' = p² > 0`);
* жёсткость `p²` совпадает с собственным значением лапласиана тора по `θ₁`;
* при `(p,q) = (3,2)` из этой параметризации следует `θ* = 2/9`; это [КЛАСС III]
  условная квадратичная параметризация, а НЕ вывод лептонного угла из протонного узла.

Модуль не подключён к ядру (`TevMaster`).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.header false

namespace Tev.L08.Bridge.ThetaLagrangian

/-- Потенциал фазовой моды: упругая энергия `½ p² θ²` минус работа `q θ`. -/
noncomputable def V (p q : ℝ) : ℝ → ℝ := fun θ => (1 / 2) * p ^ 2 * θ ^ 2 - q * θ

/-- Лагранжиан `L(θ, θ̇) = ½ θ̇² − V(θ)`. -/
noncomputable def L (p q : ℝ) : ℝ → ℝ → ℝ := fun θ θdot => (1 / 2) * θdot ^ 2 - V p q θ

/-- Производная потенциала: `V'(θ) = p² θ − q`. -/
theorem V_hasDerivAt (p q θ : ℝ) : HasDerivAt (V p q) (p ^ 2 * θ - q) θ := by
  have h1 : HasDerivAt (fun θ : ℝ => (1 / 2) * p ^ 2 * θ ^ 2) ((1 / 2) * p ^ 2 * (2 * θ)) θ := by
    have h := (hasDerivAt_pow 2 θ).const_mul ((1 / 2) * p ^ 2)
    simpa using h
  have h2 : HasDerivAt (fun θ : ℝ => q * θ) q θ := by
    simpa using (hasDerivAt_id θ).const_mul q
  have h := h1.sub h2
  have hval : (1 / 2) * p ^ 2 * (2 * θ) - q = p ^ 2 * θ - q := by ring
  rw [hval] at h
  have hfun : ((fun θ => (1 / 2) * p ^ 2 * θ ^ 2) - fun θ => q * θ) = V p q := by
    funext θ; simp only [Pi.sub_apply]; unfold V; ring
  rwa [hfun] at h

/-- Вторая производная потенциала: `V'' = p² > 0` (устойчивость). -/
theorem V_second_deriv (p q θ : ℝ) :
    HasDerivAt (fun θ => p ^ 2 * θ - q) (p ^ 2) θ := by
  simpa using ((hasDerivAt_id θ).const_mul (p ^ 2)).sub_const q

/-- Уравнение движения (Эйлер–Лагранж для `L`): из `θ̈ = −V'(θ)` и `V'(θ)=p²θ−q`
следует `θ̈ = −p²θ + q`. -/
theorem equation_of_motion (p q : ℝ) (θ : ℝ → ℝ) (t : ℝ)
    (hEL : deriv (deriv θ) t = - deriv (V p q) (θ t))
    (hV : deriv (V p q) (θ t) = p ^ 2 * θ t - q) :
    deriv (deriv θ) t = -p ^ 2 * θ t + q := by
  rw [hEL, hV]; ring

/-- Единственное равновесие `θ* = q / p²` (при `p ≠ 0`). -/
theorem equilibrium_unique (p q : ℝ) (hp : p ≠ 0) (θ : ℝ) :
    p ^ 2 * θ - q = 0 ↔ θ = q / p ^ 2 := by
  have hp2 : (0:ℝ) < p ^ 2 := by positivity
  constructor
  · intro h; field_simp; linarith
  · intro h; rw [h]; field_simp; ring

/-- Глобальный минимум потенциала при `θ* = q / p²`. -/
theorem V_min (p q : ℝ) (hp : p ≠ 0) (θ : ℝ) : V p q (q / p ^ 2) ≤ V p q θ := by
  have hp2 : (0:ℝ) < p ^ 2 := by positivity
  have key : V p q θ - V p q (q / p ^ 2) = (1 / 2) * p ^ 2 * (θ - q / p ^ 2) ^ 2 := by
    unfold V; field_simp; ring
  nlinarith [sq_nonneg (θ - q / p ^ 2), hp2, key]

/-- Строгий минимум: единственная точка минимума. -/
theorem V_strict_min (p q : ℝ) (hp : p ≠ 0) {θ : ℝ} (hθ : θ ≠ q / p ^ 2) :
    V p q (q / p ^ 2) < V p q θ := by
  have hp2 : (0:ℝ) < p ^ 2 := by positivity
  have key : V p q θ - V p q (q / p ^ 2) = (1 / 2) * p ^ 2 * (θ - q / p ^ 2) ^ 2 := by
    unfold V; field_simp; ring
  have hne : (0:ℝ) < (θ - q / p ^ 2) ^ 2 :=
    sq_pos_of_ne_zero (sub_ne_zero.mpr hθ)
  nlinarith [key, hp2, hne]

/-- Жёсткость `p²` θ-моды есть собственное значение лапласиана тора по `θ₁`
    (из волнового уравнения `torusMode_d2_theta1`). -/
theorem stiffness_eq_torus_eigenvalue (p n θ₁ θ₂ : ℝ) :
    deriv (fun t => deriv (fun s => Tev.L02.CliffordTorus.torusMode p n s θ₂) t) θ₁
      = - (p ^ 2) * Tev.L02.CliffordTorus.torusMode p n θ₁ θ₂ :=
  Tev.L02.CliffordTorus.torusMode_d2_theta1 p n θ₁ θ₂

/-- [КЛАСС III: условная квадратичная параметризация] Для `T(3,2)` формальный минимум
    `θ* = q / p² = 2/9`. Это не вывод лептонного угла из протонного узла: `(p,q) = (3,2)`
    и квадратичная энергия введены как анзац (Уровень Б). -/
theorem lode_angle : (2 : ℝ) / 3 ^ 2 = 2 / 9 := by norm_num

/-! ## Циклическая координата: `−qθ` как член Рауса -/

/-- Двухмодовая система на торе: `θ` (медленная фаза) и `φ` (циклическая, тороидальная),
    с голономной связью Берри `θ·φ̇` и голой жёсткостью `S`. -/
noncomputable def L2 (S : ℝ) : ℝ → ℝ → ℝ → ℝ → ℝ := fun θ _φ θdot φdot =>
  (1 / 2) * θdot ^ 2 + (1 / 2) * φdot ^ 2 - (1 / 2) * S * θ ^ 2 + θ * φdot

/-- Канонический тороидальный импульс `p_φ = ∂L/∂φ̇ = φ̇ + θ`; `φ` циклическая, значит `p_φ`
    сохраняется и равен заряду `q`. -/
def pPhi (θ φdot : ℝ) : ℝ := φdot + θ

/-- Рауссиан `R = L − q·φ̇` при фиксированном `q = p_φ` (циклическая координата исключена). -/
noncomputable def Routhian (S q : ℝ) : ℝ → ℝ → ℝ := fun θ θdot =>
  L2 S θ (q - θ) θdot (q - θ) - q * (q - θ)

/-- ВЫВОД: после исключения `φ` линейный член `−qθ` возникает как член Рауса (не вписан),
    а эффективная жёсткость равна `S + 1 = p²`. -/
theorem routhian_eq (S q θ θdot : ℝ) :
    Routhian S q θ θdot
      = (1 / 2) * θdot ^ 2 - ((1 / 2) * (S + 1) * θ ^ 2 - q * θ) - (1 / 2) * q ^ 2 := by
  unfold Routhian L2
  ring

/-- Эффективный потенциал, извлекаемый из Рауссиана: `R = ½θ̇² − V_eff(θ) − ½q²`. -/
theorem routhian_effective_potential (S q θ : ℝ) :
    Routhian S q θ 0 = - ((1 / 2) * (S + 1) * θ ^ 2 - q * θ) - (1 / 2) * q ^ 2 := by
  rw [routhian_eq]; ring

/-- ВЫВОД: равновесие `θ* = q / (S + 1) = q / p²` минимизирует эффективный потенциал,
    возникший из Рауссиана (а не заданный вручную). -/
theorem routhian_equilibrium (S q : ℝ) (hS : 0 < S + 1) (θ : ℝ) :
    (1 / 2) * (S + 1) * (q / (S + 1)) ^ 2 - q * (q / (S + 1))
      ≤ (1 / 2) * (S + 1) * θ ^ 2 - q * θ := by
  have key : (1 / 2) * (S + 1) * θ ^ 2 - q * θ
      - ((1 / 2) * (S + 1) * (q / (S + 1)) ^ 2 - q * (q / (S + 1)))
      = (1 / 2) * (S + 1) * (θ - q / (S + 1)) ^ 2 := by
    field_simp
    ring
  nlinarith [sq_nonneg (θ - q / (S + 1)), hS, key]

/-! ## Мёбиусова голономия поляризации -/

/-- Сечение мёбиусова расслоения над `S¹`: антипериодичность `f(x + 2π) = −f x`
    (после одного обхода поляризация меняет знак — полуоборот). -/
def IsMobiusSection (f : ℝ → ℝ) : Prop := ∀ x, f (x + 2 * Real.pi) = - f x

/-- Голономия за `n` обходов: `f(x + 2π n) = (−1)ⁿ f x`. -/
theorem mobius_holonomy_pow (f : ℝ → ℝ) (hf : IsMobiusSection f) (n : ℕ) (x : ℝ) :
    f (x + n * (2 * Real.pi)) = (-1) ^ n * f x := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hstep : x + ↑(n + 1) * (2 * Real.pi) = (x + ↑n * (2 * Real.pi)) + 2 * Real.pi := by
      push_cast; ring
    rw [hstep, hf, ih, pow_succ]
    ring

/-- Монодромия за один обход есть `−1` (Z₂-полуоборот). -/
theorem mobius_monodromy (f : ℝ → ℝ) (hf : IsMobiusSection f) (x : ℝ) :
    f (x + 2 * Real.pi) = - f x := hf x

/-- Фаза полуоборота есть `π`: `−1 = cos π` (множитель `e^{iπ}`), т.е. мёбиусова
    голономия даёт полуцелое число квантов `2π`. -/
theorem mobius_phase_half_turn : Real.cos Real.pi = -1 := Real.cos_pi

/-- [КЛАСС I] Замыкание мёбиусова сечения: первый возврат --- через два обхода, `N_rev = 2`.
    Нечётное число обходов меняет знак поляризации, чётное --- нет. Связка с основной модой
    кольца `T(1,1)` (`electron_winding`, `gcd(1,1) = 1`, один замкнутый контур): спин `1/2` и
    `|q| = 1` возникают из удвоения накрытия (`lepton_spin_is_half`, `charge_is_unit_iff_two_sheeted`). -/
theorem mobius_closure_period_two (f : ℝ → ℝ) (hf : IsMobiusSection f) (h0 : f 0 ≠ 0) :
    f (0 + 2 * (2 * Real.pi)) = f 0 ∧
      ∀ n : ℕ, 0 < n → f (0 + n * (2 * Real.pi)) = f 0 → 2 ∣ n := by
  constructor
  · simpa using mobius_holonomy_pow f hf 2 0
  · intro n _ hcl
    have h := mobius_holonomy_pow f hf n 0
    have h1 : (-1 : ℝ) ^ n = 1 := by
      have hm : ((-1 : ℝ) ^ n) * f 0 = 1 * f 0 := by
        rw [one_mul]
        exact h.symm.trans hcl
      exact mul_right_cancel₀ h0 hm
    exact even_iff_two_dvd.mp ((neg_one_pow_eq_one_iff_even (by norm_num)).mp h1)

/-! ## Уравнение переноса поляризации и связность -/

/-- Поляризация после накопленной фазы `θ(s)`: `ψ(s) = ψ₀·exp(i·θ(s))`. -/
noncomputable def pol (ψ0 : ℂ) (θ : ℝ → ℝ) (s : ℝ) : ℂ := ψ0 * Complex.exp (Complex.I * θ s)

/-- Закон переноса `dψ/ds = i·κ(s)·ψ`, где связность `κ = θ'`. Это и есть строгий
    смысл того, что фаза есть интеграл связности: `θ(s) = θ(0) + ∫ κ`. -/
theorem pol_hasDerivAt (ψ0 : ℂ) (θ : ℝ → ℝ) (θ' s : ℝ) (hθ : HasDerivAt θ θ' s) :
    HasDerivAt (pol ψ0 θ) (Complex.I * θ' * pol ψ0 θ s) s := by
  have h2 : HasDerivAt (fun s => Complex.I * θ s) (Complex.I * θ') s :=
    hθ.ofReal_comp.const_mul Complex.I
  have hexp : HasDerivAt (fun s => Complex.exp (Complex.I * θ s))
      (Complex.exp (Complex.I * θ s) * (Complex.I * θ')) s := h2.cexp
  have h := hexp.const_mul ψ0
  have hval : ψ0 * (Complex.exp (Complex.I * θ s) * (Complex.I * θ'))
      = Complex.I * θ' * (ψ0 * Complex.exp (Complex.I * θ s)) := by ring
  rw [hval] at h
  exact h

/-! ## Несовместимость Уилмор-якоря и вихревого минимума -/

/-- [КЛАСС I] При `κ ≠ 0` функционал `V(3,2,θ) + κ·W(3θ)` не стационарен в точке
    `θ = q/p² = 2/9`: вклад Уилмора сдвигает минимум, поскольку `W'(2/3) ≠ 0`. -/
theorem willmore_shifts_twist_minimum (κ : ℝ) (hκ : κ ≠ 0) :
    ¬ HasDerivAt (fun θ => V 3 2 θ + κ * Tev.L02.CliffordTorus.willmoreEnergy (3 * θ))
      0 (2 / 9) := by
  intro h
  have hs : Real.sin (2 * (2 / 3)) ≠ 0 :=
    ne_of_gt (Real.sin_pos_of_pos_of_lt_pi (by norm_num) (by linarith [Real.pi_gt_three]))
  have hd : HasDerivAt Tev.L02.CliffordTorus.willmoreEnergy
      (-4 * Real.pi ^ 2 * Real.cos (2 * (2 / 3)) * (1 + Real.sin (2 * (2 / 3)) ^ 2) /
        Real.sin (2 * (2 / 3)) ^ 2) (3 * (2 / 9)) := by
    have h := Tev.L02.CliffordTorus.willmoreEnergy_hasDerivAt (2 / 3) hs
    simpa only [show (3:ℝ) * (2 / 9) = 2 / 3 by norm_num] using h
  have hmul : HasDerivAt (fun θ : ℝ => 3 * θ) 3 (2 / 9) := by
    simpa using (hasDerivAt_id (2 / 9 : ℝ)).const_mul 3
  have hW : HasDerivAt (fun θ => Tev.L02.CliffordTorus.willmoreEnergy (3 * θ))
      ((-4 * Real.pi ^ 2 * Real.cos (2 * (2 / 3)) * (1 + Real.sin (2 * (2 / 3)) ^ 2) /
        Real.sin (2 * (2 / 3)) ^ 2) * 3) (2 / 9) :=
    hd.comp (2 / 9) hmul
  have hV : HasDerivAt (fun θ => V 3 2 θ) 0 (2 / 9) := by
    have h := V_hasDerivAt 3 2 (2 / 9)
    convert h using 1
    norm_num
  have hsum : HasDerivAt (fun θ => V 3 2 θ + κ * Tev.L02.CliffordTorus.willmoreEnergy (3 * θ))
      (0 + κ * ((-4 * Real.pi ^ 2 * Real.cos (2 * (2 / 3)) * (1 + Real.sin (2 * (2 / 3)) ^ 2) /
        Real.sin (2 * (2 / 3)) ^ 2) * 3)) (2 / 9) :=
    hV.add (hW.const_mul κ)
  have hne : 0 + κ * ((-4 * Real.pi ^ 2 * Real.cos (2 * (2 / 3)) *
      (1 + Real.sin (2 * (2 / 3)) ^ 2) / Real.sin (2 * (2 / 3)) ^ 2) * 3) ≠ 0 := by
    have hc : 0 < Real.cos (2 * (2 / 3)) :=
      Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_pos], by linarith [Real.pi_gt_three]⟩
    have hsn : 0 < Real.sin (2 * (2 / 3)) :=
      Real.sin_pos_of_pos_of_lt_pi (by norm_num) (by linarith [Real.pi_gt_three])
    have hpi : Real.pi ≠ 0 := Real.pi_pos.ne'
    have h1 : (0:ℝ) < 1 + Real.sin (2 * (2 / 3)) ^ 2 := by positivity
    have hd0 : -4 * Real.pi ^ 2 * Real.cos (2 * (2 / 3)) * (1 + Real.sin (2 * (2 / 3)) ^ 2) /
        Real.sin (2 * (2 / 3)) ^ 2 ≠ 0 :=
      div_ne_zero
        (mul_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num) (pow_ne_zero 2 hpi)) hc.ne') h1.ne')
        (pow_ne_zero 2 hsn.ne')
    rw [zero_add]
    exact mul_ne_zero hκ (mul_ne_zero hd0 (by norm_num))
  exact hne (h.unique hsum).symm

/-! ## Согласованность `2/9` с «одетой» жёсткостью Рауссиана -/

/-- [КЛАСС I] Из рауссиановой редукции следует, что эффективная жёсткость равна
    `S + 1` (`routhian_eq`), поэтому `θ* = q/(S+1)`. Для `q = 2` угол `2/9`
    получается ТОЛЬКО при голой жёсткости `S = 8`, а не при `S = p² = 9`. -/
theorem lode_angle_iff_bare_stiffness_eight (S : ℝ) (hS : S + 1 ≠ 0) :
    (2 : ℝ) / (S + 1) = 2 / 9 ↔ S = 8 := by
  constructor
  · intro h
    field_simp at h
    linarith
  · intro h
    rw [h]
    norm_num

/-- [КЛАСС I] Если отождествить голую жёсткость с полоидальным собственным значением
    `p² = 9`, рауссианова редукция даёт `θ* = 2/10 = 1/5`, а не `2/9`. Это и есть
    содержание недоказанного моста `p² = S + 1` (реестр §2.1). -/
theorem lode_angle_from_poloidal_stiffness_one_fifth :
    (2 : ℝ) / (3 ^ 2 + 1) = 1 / 5 := by norm_num

/-! ## Якорь Уилмора и целое число витков несовместимы -/

/-- [КЛАСС I] В точке `θ = π/12` (безмассовая точка Лоде, `3θ = π/4` --- минимум
    энергии Уилмора) производная энергии Уилмора равна нулю. Поэтому стационарность
    полного функционала `V(3,q,θ) + κ·W(3θ)` в `π/12` при ЛЮБОМ `κ` требует
    `q = 3π/4`, а не целого `q = 2`. Значит `π/12` не является равновесием
    вихревой модели с целым винтовым числом: `Δθ = π/12 − 2/9` не есть малая
    Уилмор-поправка к `π/12`. -/
theorem willmore_anchor_requires_twist_three_pi_div_four (q κ : ℝ)
    (h : HasDerivAt
      (fun θ => V 3 q θ + κ * Tev.L02.CliffordTorus.willmoreEnergy (3 * θ)) 0 (Real.pi / 12)) :
    q = 3 * Real.pi / 4 := by
  have hV : HasDerivAt (fun θ => V 3 q θ) (3 * Real.pi / 4 - q) (Real.pi / 12) := by
    have h' := V_hasDerivAt 3 q (Real.pi / 12)
    convert h' using 1
    ring
  have hW : HasDerivAt (fun θ => Tev.L02.CliffordTorus.willmoreEnergy (3 * θ)) (0 * 3)
      (Real.pi / 12) := by
    have hd : HasDerivAt Tev.L02.CliffordTorus.willmoreEnergy 0 (3 * (Real.pi / 12)) := by
      have hpt : 3 * (Real.pi / 12) = Real.pi / 4 := by ring
      rw [hpt]
      exact Tev.L02.CliffordTorus.willmoreEnergy_deriv_pi_div_four
    have hm : HasDerivAt (fun θ : ℝ => 3 * θ) 3 (Real.pi / 12) := by
      simpa using (hasDerivAt_id (Real.pi / 12)).const_mul 3
    exact hd.comp (Real.pi / 12) hm
  have hsum := hV.add (hW.const_mul κ)
  have hzero := h.unique hsum
  linarith

/-! ## Масштаб ячейки: C₃-симметричное разбиение -/

/-- [КЛАСС I] Если энергия трёх пучностей `C₃`-симметрична (`E 0 = E 1 = E 2`),
    то каждая равна трети полной: `E k = (∑ E)/3`. Это формальный шаг
    `M_cell = M_p/3`; остаются две физические предпосылки: полная энергия
    протонного трилистника равна `M_p` и лептонная ячейка --- одна пучность. -/
theorem c3_equal_partition (E : Fin 3 → ℝ) (h : E 0 = E 1 ∧ E 1 = E 2) :
    ∀ k, E k = (∑ j, E j) / 3 := by
  have h1 : E 1 = E 0 := h.1.symm
  have h2 : E 2 = E 0 := h.2.symm.trans h.1.symm
  intro k
  fin_cases k <;> simp [Fin.sum_univ_three, h1, h2] <;> ring

/-! ## Спектральные комбинации: что даёт `2/9`, а что нет -/

/-- Перебор мод `0 ≤ m,n ≤ 4`: значение `λ(m,n) = m² + n² = 2` достигается только
    при `(1,1)`. -/
theorem torus_eigenvalue_two_unique :
    ∀ m n : Fin 5, ((m : ℕ) ^ 2 + (n : ℕ) ^ 2 = 2) → (m = 1 ∧ n = 1) := by decide

/-- Перебор мод `0 ≤ m,n ≤ 4`: значение `λ(m,n) = 9` достигается только при
    `(3,0)` и `(0,3)`. -/
theorem torus_eigenvalue_nine_modes :
    ∀ m n : Fin 5, ((m : ℕ) ^ 2 + (n : ℕ) ^ 2 = 9) →
      ((m = 3 ∧ n = 0) ∨ (m = 0 ∧ n = 3)) := by decide

/-- Собственное значение `(2,2)`-моды тора: `λ = 2² + 2² = 8`
    (частный случай `torus_laplacian_eigenvalue`). -/
theorem torus_mode_22_eigenvalue (θ₁ θ₂ : ℝ) :
    Tev.L02.CliffordTorus.negLaplacianTorus (Tev.L02.CliffordTorus.torusMode 2 2) θ₁ θ₂ =
      8 * Tev.L02.CliffordTorus.torusMode 2 2 θ₁ θ₂ := by
  rw [Tev.L02.CliffordTorus.torus_laplacian_eigenvalue]
  norm_num

/-- Собственное значение `(3,0)`-моды тора: `λ = 3² + 0² = 9`. -/
theorem torus_mode_30_eigenvalue (θ₁ θ₂ : ℝ) :
    Tev.L02.CliffordTorus.negLaplacianTorus (Tev.L02.CliffordTorus.torusMode 3 0) θ₁ θ₂ =
      9 * Tev.L02.CliffordTorus.torusMode 3 0 θ₁ θ₂ := by
  rw [Tev.L02.CliffordTorus.torus_laplacian_eigenvalue]
  norm_num

/-- Отношение собственных значений тора `λ(1,1)/λ(3,0) = 2/9`. Совпадение, а не вывод:
    числитель равен `q` только потому, что `q = 2` (`torus_eigenvalue_two_unique`),
    а знаменатель равен `p²` только потому, что `p = 3` (`torus_eigenvalue_nine_modes`). -/
theorem lode_angle_eq_lambda_ratio :
    (((1 : ℝ) ^ 2 + 1 ^ 2) / ((3 : ℝ) ^ 2 + 0 ^ 2)) = 2 / 9 := by norm_num

/-- Комбинация `2/9 = 1/2 − 5/18`, где `5 = λ(3,2) − λ(2,2)` --- спектральная щель
    трилистника, а `18 = λ(3,3) = 2·3²`. Тождество верно, но не выводит `2/9`:
    оно лишь переписывает его через другие числа ядра. -/
theorem lode_angle_eq_half_sub_gap_over_lambda_33 :
    (2 : ℝ) / 9 =
      1 / 2 - (((3 : ℝ) ^ 2 + 2 ^ 2) - ((2 : ℝ) ^ 2 + 2 ^ 2)) / ((3 : ℝ) ^ 2 + 3 ^ 2) := by
  norm_num

/-- В рамках рауссиановой редукции (`routhian_eq`: одетая жёсткость `S + 1`)
    условие `θ* = 2/9` равносильно ГОЛОЙ жёсткости `S = λ(2,2) = 8`: `2/(8+1) = 2/9`.
    Это спектральное отождествление требует физической предпосылки, что θ-мода ---
    это `(2,2)`-мода тора; в ядре такая предпосылка не доказана. -/
theorem lode_angle_iff_22_stiffness (S : ℝ) (hS : S + 1 ≠ 0) :
    (2 : ℝ) / (S + 1) = 2 / 9 ↔ S = (2 : ℝ) ^ 2 + 2 ^ 2 := by
  rw [lode_angle_iff_bare_stiffness_eight S hS]
  norm_num

/-- Трилистник `T(3,2)` имеет `λ(3,2) = 13`, поэтому `2/λ(3,2) = 2/13 ≠ 2/9`:
    формула `θ = q/p²` с `p² = λ(3,2)` угла `2/9` не даёт. -/
theorem lode_angle_ne_from_trefoil_stiffness :
    (∀ θ₁ θ₂ : ℝ,
      Tev.L02.CliffordTorus.negLaplacianTorus (Tev.L02.CliffordTorus.torusMode 3 2) θ₁ θ₂ =
        13 * Tev.L02.CliffordTorus.torusMode 3 2 θ₁ θ₂) ∧
    (2 : ℝ) / 13 ≠ 2 / 9 :=
  ⟨Tev.L02.CliffordTorus.trefoil_torus_eigenvalue_13, by norm_num⟩

/-- Точка Уилмора `π/12` (критическая точка, где амплитуда электрона равна нулю,
    `koide_critical_zero_electron_pi_div_12`) не совпадает с `2/9`. -/
theorem pi_div_twelve_ne_lode_angle : Real.pi / 12 ≠ 2 / 9 := by
  intro h
  have hpi : Real.pi = 8 / 3 := by linarith
  have h3 := Real.pi_gt_three
  linarith

/-- Угол смешивания `φ` двумерной секулярной задачи с щелью `d` и связью `v`
    (`tan 2φ = 2v/d`) при `2v > d` больше `π/8`, а значит и больше `2/9`.
    Проверенная и отброшенная комбинация: `2/9` не является углом смешивания
    при сильной связи. -/
theorem secular_mixing_angle_gt_lode (φ : ℝ) (h0 : 0 < φ) (h1 : φ < Real.pi / 4)
    (h2 : 1 < Real.tan (2 * φ)) : 2 / 9 < φ := by
  have h2φ : Real.pi / 4 < 2 * φ := by
    by_contra hle
    have hle' : 2 * φ ≤ Real.pi / 4 := le_of_not_gt hle
    rcases lt_or_eq_of_le hle' with hlt | heq
    · have hmono : Real.tan (2 * φ) < Real.tan (Real.pi / 4) :=
        Real.tan_lt_tan_of_lt_of_lt_pi_div_two (by linarith [Real.pi_pos])
          (by linarith [Real.pi_pos]) hlt
      rw [Real.tan_pi_div_four] at hmono
      linarith
    · rw [heq, Real.tan_pi_div_four] at h2
      linarith
  have hπ8 : Real.pi / 8 > 2 / 9 := by nlinarith [Real.pi_gt_three]
  linarith

end Tev.L08.Bridge.ThetaLagrangian



