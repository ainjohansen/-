import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.Alessandrini
import tev.L01_Continuum.Calderon.BoundaryAsymptotics
import tev.L01_Continuum.Calderon.BoundaryShearRecovery
import tev.L01_Continuum.Calderon.BoundaryBulkRecovery
import tev.L01_Continuum.Calderon.GlobalUniqueness

/-!
# Шаг 2E: нормальные струи на границе

Этот модуль формализует аналитическое ядро шага 2E линии `O2`: восстановление
первой и второй нормальных производных модулей `(K, G)` на `frontier Ω` по
оператору `DN`.

Логика шага (Кона--Фогелиуса):

1. Нулевой порядок уже даёт `(K₁, G₁) = (K₂, G₂)` на `frontier Ω`
   (`boundary_elastic_moduli_unique_of_asymptotic` в `BoundaryBulkRecovery`).
   Поэтому разности `δK = K₁ - K₂` и `δG = G₁ - G₂` зануляются на границе и в
   нормальной координате `y₀` ортонормированной карты `orthoChart` имеют вид
   `δG(y₀, y') = y₀ · g(y)` с `g(y) → ∂_ν G(x₀)` при `y → x₀`.
2. Поперечный пакет `u_c = e^{-c y₀} cos (c y₁) a` подставляется в тождество
   Алессандрини; главный член разности энергий равен
   `2 ∫ δG |∇u_c|² = 2 ∫ δG c² e^{-2 c y₀}` (с точным сокращением
   `(∂₀u)² + (∂₁u)² = c² e^{-2 c y₀}`), и после умножения на `c` и перехода
   `c → ∞` мы получаем `∂_ν G₁(x₀) = ∂_ν G₂(x₀)`.
3. Нормальный пакет Папковича--Нейбера (его ведущее сокращение оператора Ламэ
   доказано в `BoundaryBulkRecovery.lame_annihilation`) даёт тем же механизмом
   `∂_ν K₁(x₀) = ∂_ν K₂(x₀)`.
4. Индукция: если разность зануляется с производными до порядка `k`, то
   переход к следующей производной использует момент `y₀ᵏ` с весом
   `e^{-2 c y₀}` и даёт `∂_ν^{k+1}(K₁, G₁) = ∂_ν^{k+1}(K₂, G₂)`.

В этом файле доказаны безусловные аналитические кирпичи этого механизма:

* `normalDirection`, `normalJet` --- нормальное направление ортонормированной
  карты и `k`-я нормальная струя поля;
* точные моменты с параметром:
  `c^{m+1} ∫₀^∞ y^m e^{-2 c y} dy = ∫₀^∞ s^m e^{-2 s} ds`, в частности
  `∫₀^∞ c² y e^{-2 c y} dy = 1 / 4`;
* `tendsto_moment_integral` --- локализация с весом `yᵏ`:
  `(2c)^{k+1} ∫₀^∞ yᵏ e^{-2 c y} g(y) dy → (∫₀^∞ tᵏ e^{-t} dt) g(0)`
  для непрерывной ограниченной `g`;
* `normal_jet_eq_of_moment_eq` --- обнаружение нормальной производной:
  равенство взвешенных интегралов при всех `c > 0` влечёт `g₁(0) = g₂(0)`
  (для любого `k`, с конкретными формами при `k = 1` и `k = 2`);
* `abs_integral_exp_neg_two_mul_mul_le` --- равномерная оценка разности:
  `|∫₀^∞ e^{-2 c y} y g(y) dy| ≤ M / (4 c²)` при `|g| ≤ M`;
* `transverseModelEnergy_linear` --- точная энергия поперечного пакета при
  линейном профиле `G(y) = G₀ + G₁ y`:
  `∫₀^∞ G(y) c² e^{-2 c y} dy = G₀ c / 2 + G₁ / 4`, откуда коэффициент при
  `c⁰` однозначно определяет `G₁` при известном `G₀ = G(x₀)`
  (`normal_deriv_eq_of_linear_energy`);
* `tendsto_two_c_integral_exp_mul_sq_mul` --- субглавная поправка
  `c⁻¹ y² q(y)` исчезает в нормированном моменте:
  `(2c) ∫₀^∞ e^{-2 c y} y² q(y) dy → 0`;
* `first_normal_jet_eq_of_corrected_moment_eq` --- поправка не меняет предел,
  то есть первая нормальная производная восстанавливается по главному члену
  и при наличии субглавной поправки.

* раздел 14: вариационное сведение `DN` к энергии решения Дирихле
  (`dn_self_eq_energy_dirichletSolution`), разложение энергии разности
  (`energy_h1Sub_dirichletSolution`), оценка ошибки пакета по невязке
  (`gradNormSq_h1Sub_le_of_residual`, `abs_dn_self_sub_energy_le`) и сборка
  `dn_tendsto_of_packet`, `boundary_shear_modulus_unique_of_packet_energy`.

Блокер: улучшение `H¹`-невязки до `‖w_c‖ = O(c⁻¹)` добавлением субглавной
поправки `c⁻¹ b_corr` к пакету требует разложения якобиана карты `De'` и
коэффициентов `K, G` в точке `x₀` до второго порядка. В ядре это разложение
пока не формализовано: `BoundaryShearRecovery` берёт асимптотику `DN`
гипотезой (`boundary_shear_modulus_unique_of_asymptotic`). Предельная механика,
которая нужна после этого разложения, доказана здесь безусловно.

Раздел 14 добавляет прямое следствие доказанного `MainClaim`
(`GlobalUniqueness.mainclaim`): равенство модулей на `Ω` и равенство всех
нормальных струй на `frontier Ω` без пакетного маршрута. Пакетные теоремы
разделов 11--13 остаются как альтернативный маршрут без `MainClaim`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.haveILetI false
set_option linter.unusedVariables false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology

/-! ## 1. Нормальное направление и нормальные струи

Ортонормированная карта `orthoChart` и нормированный первый градиент
`chartRow0` построены в `BoundaryShearRecovery`. Здесь фиксируются
нормальное направление и нормальная струя поля. -/

/-- Нормальное направление ортонормированной карты: единичный вектор
`chartRow0 A`. -/
def normalDirection (A : X ≃L[ℝ] X) : X := chartRow0 A

/-- Нормальное направление имеет единичную длину. -/
theorem normalDirection_norm (A : X ≃L[ℝ] X) : ‖normalDirection A‖ = 1 :=
  chartRow0_norm A

/-- `k`-я нормальная струя поля `f` в точке `x₀`: значение `k`-й итерированной
производной на `k`-наборе из нормального направления. -/
def normalJet (A : X ≃L[ℝ] X) (f : X → ℝ) (x₀ : X) (k : ℕ) : ℝ :=
  iteratedFDeriv ℝ k f x₀ fun _ => normalDirection A

/-- Нулевая нормальная струя --- это значение поля. -/
theorem normalJet_zero (A : X ≃L[ℝ] X) (f : X → ℝ) (x₀ : X) :
    normalJet A f x₀ 0 = f x₀ := by
  simp [normalJet]

/-- Первая нормальная струя --- производная вдоль нормального направления. -/
theorem normalJet_one (A : X ≃L[ℝ] X) (f : X → ℝ) (x₀ : X) :
    normalJet A f x₀ 1 = fderiv ℝ f x₀ (normalDirection A) := by
  simp [normalJet, iteratedFDeriv_one_apply]

/-! ## 2. Моменты экспоненциального веса с параметром `c`

Вторая нормальная производная использует момент `∫₀^∞ y e^{-2 c y} dy`
с множителем `c²`: `∫₀^∞ c² y e^{-2 c y} dy = 1 / 4`. Все моменты сводятся
заменой `s = c y` к уже доказанным в `BoundaryBulkRecovery` интегралам
`∫₀^∞ s^m e^{-2 s} ds`. -/

/-- Замена масштаба в моменте: `c^{m+1} ∫₀^∞ y^m e^{-2 c y} dy` равен моменту
при `c = 1`. -/
theorem pow_mul_integral_pow_exp_neg_two_mul (m : ℕ) (c : ℝ) (hc : 0 < c) :
    c ^ (m + 1) * (∫ y : ℝ in Ioi 0, y ^ m * Real.exp (-(2 * c * y)))
      = ∫ s : ℝ in Ioi 0, s ^ m * Real.exp (-2 * s) := by
  have h := integral_comp_mul_left_Ioi' (g := fun s : ℝ =>
      s ^ m * Real.exp (-2 * s)) (a := 0) (b := c) hc
  simp only [mul_zero] at h
  rw [← h, smul_eq_mul]
  have harg : ∀ x : ℝ, (c * x) ^ m * Real.exp (-2 * (c * x))
      = c ^ m * (x ^ m * Real.exp (-(2 * c * x))) := by
    intro x
    have hexp : Real.exp (-2 * (c * x)) = Real.exp (-(2 * c * x)) := by
      congr 1
      ring
    rw [mul_pow, hexp, mul_assoc]
  rw [show (∫ x in Ioi 0, (c * x) ^ m * Real.exp (-2 * (c * x)))
      = ∫ x in Ioi 0, c ^ m * (x ^ m * Real.exp (-(2 * c * x))) from by
    apply setIntegral_congr_fun measurableSet_Ioi
    intro x _
    exact harg x]
  rw [integral_const_mul]
  ring

/-- `∫₀^∞ e^{-2 c y} dy = 1 / (2 c)`. -/
theorem integral_exp_neg_two_mul (c : ℝ) (hc : 0 < c) :
    (∫ y : ℝ in Ioi 0, Real.exp (-(2 * c * y))) = 1 / (2 * c) := by
  have h := pow_mul_integral_pow_exp_neg_two_mul 0 c hc
  simp only [pow_zero, Nat.zero_add, pow_one, one_mul] at h
  rw [integral_exp_neg_two] at h
  rw [eq_div_iff (ne_of_gt (by positivity : (0 : ℝ) < 2 * c))]
  linarith

/-- `∫₀^∞ y e^{-2 c y} dy = 1 / (4 c²)`. -/
theorem integral_id_mul_exp_neg_two_mul (c : ℝ) (hc : 0 < c) :
    (∫ y : ℝ in Ioi 0, y * Real.exp (-(2 * c * y))) = 1 / (4 * c ^ 2) := by
  have h := pow_mul_integral_pow_exp_neg_two_mul 1 c hc
  have h2 : c ^ (1 + 1) = c ^ 2 := by norm_num
  simp only [pow_one] at h
  rw [h2, integral_mul_exp_neg_two] at h
  rw [eq_div_iff (ne_of_gt (by positivity : (0 : ℝ) < 4 * c ^ 2))]
  linarith

/-- `∫₀^∞ y² e^{-2 c y} dy = 1 / (4 c³)`. -/
theorem integral_sq_mul_exp_neg_two_mul (c : ℝ) (hc : 0 < c) :
    (∫ y : ℝ in Ioi 0, y ^ 2 * Real.exp (-(2 * c * y))) = 1 / (4 * c ^ 3) := by
  have h := pow_mul_integral_pow_exp_neg_two_mul 2 c hc
  have h2 : c ^ (2 + 1) = c ^ 3 := by norm_num
  rw [h2, integral_sq_mul_exp_neg_two] at h
  rw [eq_div_iff (ne_of_gt (by positivity : (0 : ℝ) < 4 * c ^ 3))]
  linarith

/-- Ключевой момент второй нормальной производной:
`∫₀^∞ c² y e^{-2 c y} dy = 1 / 4`. -/
theorem integral_c_sq_id_mul_exp_neg_two_mul (c : ℝ) (hc : 0 < c) :
    c ^ 2 * (∫ y : ℝ in Ioi 0, y * Real.exp (-(2 * c * y))) = 1 / 4 := by
  rw [integral_id_mul_exp_neg_two_mul c hc]
  have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 hc.ne'
  field_simp

/-! ## 3. Момент `∫₀^∞ tᵏ e^{-t} dt = k!` -/

/-- Момент гамма-функции: `∫₀^∞ tᵏ e^{-t} dt = k!`. -/
theorem integral_pow_mul_exp_neg_Ioi (k : ℕ) :
    (∫ t : ℝ in Ioi 0, t ^ k * Real.exp (-t)) = (k.factorial : ℝ) := by
  have h := Real.Gamma_eq_integral (s := ((k + 1 : ℕ) : ℝ)) (by positivity)
  have hfun : (fun t : ℝ => t ^ k * Real.exp (-t))
      = fun t : ℝ => Real.exp (-t) * t ^ (((k + 1 : ℕ) : ℝ) - 1) := by
    funext t
    rw [show (((k + 1 : ℕ) : ℝ) - 1) = (k : ℝ) by push_cast; ring, Real.rpow_natCast]
    ring
  rw [show (∫ t : ℝ in Ioi 0, t ^ k * Real.exp (-t))
      = ∫ t : ℝ in Ioi 0, Real.exp (-t) * t ^ (((k + 1 : ℕ) : ℝ) - 1) from by rw [hfun]]
  rw [← h]
  have hcast : ((k + 1 : ℕ) : ℝ) = (k : ℝ) + 1 := by push_cast; ring
  rw [hcast, Real.Gamma_nat_eq_factorial]

/-! ## 4. Локализация с весом `yᵏ` -/

/-- **Локализация момента.** Для непрерывной ограниченной `g`:
`(2c)^{k+1} ∫₀^∞ yᵏ e^{-2 c y} g(y) dy → (∫₀^∞ tᵏ e^{-t} dt) g(0)`.
Это `k`-я версия ядра Лапласа: замена `t = 2 c y` выделяет значение `g(0)`. -/
theorem tendsto_moment_integral (k : ℕ) (g : ℝ → ℝ) (hg : Continuous g) (M : ℝ)
    (hb : ∀ y ≥ 0, |g y| ≤ M) :
    Tendsto (fun c : ℝ => (2 * c) ^ (k + 1) *
        ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ k * g y))
      atTop (nhds ((∫ t in Ioi 0, t ^ k * Real.exp (-t)) * g 0)) := by
  have hsub : ∀ c : ℝ, 0 < c → (2 * c) ^ (k + 1) *
      ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ k * g y) =
      ∫ t in Ioi 0, Real.exp (-t) * (t ^ k * g (t / (2 * c))) := by
    intro c hc
    have h2c : 0 < 2 * c := by positivity
    have h := integral_comp_mul_left_Ioi' (g := fun t : ℝ =>
      Real.exp (-t) * (t ^ k * g (t / (2 * c)))) (a := 0) (b := 2 * c) h2c
    simp only [mul_zero] at h
    rw [← h, smul_eq_mul]
    have harg : ∀ x : ℝ,
        Real.exp (-(2 * c * x)) * ((2 * c * x) ^ k * g (2 * c * x / (2 * c)))
          = (2 * c) ^ k * (Real.exp (-(2 * c * x)) * (x ^ k * g x)) := by
      intro x
      have hx : 2 * c * x / (2 * c) = x := mul_div_cancel_left₀ x h2c.ne'
      rw [hx, mul_pow]
      ring
    rw [show (∫ x in Ioi 0, Real.exp (-(2 * c * x)) *
          ((2 * c * x) ^ k * g (2 * c * x / (2 * c))))
        = ∫ x in Ioi 0, (2 * c) ^ k * (Real.exp (-(2 * c * x)) * (x ^ k * g x)) from by
      apply setIntegral_congr_fun measurableSet_Ioi
      intro x _
      exact harg x]
    rw [integral_const_mul]
    ring
  have hlim : Tendsto (fun c : ℝ => ∫ t in Ioi 0,
      Real.exp (-t) * (t ^ k * g (t / (2 * c))))
      atTop (nhds (∫ t in Ioi 0, Real.exp (-t) * (t ^ k * g 0))) := by
    have hInt : Integrable (fun t : ℝ => Real.exp (-t) * (t ^ k * max M 0))
        (volume.restrict (Ioi 0)) := by
      have hG := Real.GammaIntegral_convergent (s := (k : ℝ) + 1) (by positivity)
      have hfun : (fun t : ℝ => Real.exp (-t) * t ^ ((k : ℝ) + 1 - 1))
          = fun t : ℝ => Real.exp (-t) * t ^ k := by
        funext t
        rw [show (k : ℝ) + 1 - 1 = (k : ℝ) by ring, Real.rpow_natCast]
      rw [hfun] at hG
      simpa only [mul_assoc] using hG.mul_const (max M 0)
    refine tendsto_integral_filter_of_dominated_convergence
      (μ := volume.restrict (Ioi 0)) (l := (atTop : Filter ℝ))
      (F := fun (c : ℝ) (t : ℝ) => Real.exp (-t) * (t ^ k * g (t / (2 * c))))
      (f := fun t : ℝ => Real.exp (-t) * (t ^ k * g 0))
      (bound := fun t : ℝ => Real.exp (-t) * (t ^ k * max M 0)) ?_ ?_ hInt ?_
    · filter_upwards with c
      exact (by fun_prop : Continuous fun t : ℝ =>
        Real.exp (-t) * (t ^ k * g (t / (2 * c)))).aestronglyMeasurable
    · filter_upwards [eventually_gt_atTop (0 : ℝ)] with c hc
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos (Real.exp_pos _), abs_mul,
        abs_of_nonneg (pow_nonneg ht.le k)]
      have hgt : |g (t / (2 * c))| ≤ max M 0 :=
        (hb (t / (2 * c)) (div_nonneg ht.le (by positivity))).trans (le_max_left M 0)
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hgt (pow_nonneg ht.le k))
        (Real.exp_pos _).le
    · filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
      have htend : Tendsto (fun c : ℝ => t / (2 * c)) atTop (nhds 0) := by
        have h : (fun c : ℝ => t / (2 * c)) = fun c => (t / 2) / c := by
          funext c
          ring
        rw [h]
        exact tendsto_const_nhds.div_atTop tendsto_id
      exact tendsto_const_nhds.mul (tendsto_const_nhds.mul
        (hg.tendsto 0 |>.comp htend))
  have hlim' : Tendsto (fun c : ℝ => ∫ t in Ioi 0,
      Real.exp (-t) * (t ^ k * g (t / (2 * c))))
      atTop (nhds ((∫ t in Ioi 0, t ^ k * Real.exp (-t)) * g 0)) := by
    have hfin : (∫ t in Ioi 0, Real.exp (-t) * (t ^ k * g 0))
        = (∫ t in Ioi 0, t ^ k * Real.exp (-t)) * g 0 := by
      rw [← integral_mul_const (f := fun t : ℝ => t ^ k * Real.exp (-t)) (r := g 0)]
      congr 1
      ext t
      ring
    rw [hfin] at hlim
    exact hlim
  exact hlim'.congr' (by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with c hc
    exact (hsub c hc).symm)

/-! ## 5. Обнаружение нормальной производной

Равенство взвешенных интегралов при всех `c > 0` --- это модель равенства
`DN₁ = DN₂` после подстановки в тождество Алессандрини. Умножение на
`(2c)^{k+1}` и переход к пределу даёт равенство `k`-х нормальных производных. -/

/-- **Обнаружение `k`-й нормальной струи.** Если непрерывные ограниченные
`g₁, g₂` имеют одинаковые взвешенные интегралы с весом `yᵏ e^{-2 c y}` при всех
`c > 0`, то `g₁(0) = g₂(0)`. -/
theorem normal_jet_eq_of_moment_eq (k : ℕ) (g₁ g₂ : ℝ → ℝ)
    (hg₁ : Continuous g₁) (hg₂ : Continuous g₂) (M₁ M₂ : ℝ)
    (hb₁ : ∀ y ≥ 0, |g₁ y| ≤ M₁) (hb₂ : ∀ y ≥ 0, |g₂ y| ≤ M₂)
    (h : ∀ c > 0, ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ k * g₁ y) =
      ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ k * g₂ y)) :
    g₁ 0 = g₂ 0 := by
  have h₁ := tendsto_moment_integral k g₁ hg₁ M₁ hb₁
  have h₂ := tendsto_moment_integral k g₂ hg₂ M₂ hb₂
  have heq : (fun c : ℝ => (2 * c) ^ (k + 1) *
      ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ k * g₁ y))
      =ᶠ[atTop] fun c : ℝ => (2 * c) ^ (k + 1) *
      ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ k * g₂ y) := by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with c hc
    rw [h c hc]
  have huniq := tendsto_nhds_unique (h₁.congr' heq) h₂
  have hmom : (∫ t in Ioi 0, t ^ k * Real.exp (-t)) ≠ 0 := by
    rw [integral_pow_mul_exp_neg_Ioi]
    exact_mod_cast Nat.factorial_ne_zero k
  exact mul_left_cancel₀ hmom huniq

/-- Первая нормальная производная: `k = 1`, момент `∫₀^∞ t e^{-t} dt = 1`. -/
theorem first_normal_jet_eq_of_moment_eq (g₁ g₂ : ℝ → ℝ)
    (hg₁ : Continuous g₁) (hg₂ : Continuous g₂) (M₁ M₂ : ℝ)
    (hb₁ : ∀ y ≥ 0, |g₁ y| ≤ M₁) (hb₂ : ∀ y ≥ 0, |g₂ y| ≤ M₂)
    (h : ∀ c > 0, ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * g₁ y) =
      ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * g₂ y)) :
    g₁ 0 = g₂ 0 :=
  normal_jet_eq_of_moment_eq 1 g₁ g₂ hg₁ hg₂ M₁ M₂ hb₁ hb₂ (by simpa only [pow_one] using h)

/-- Вторая нормальная производная: `k = 2`, момент `∫₀^∞ t² e^{-t} dt = 2`. -/
theorem second_normal_jet_eq_of_moment_eq (g₁ g₂ : ℝ → ℝ)
    (hg₁ : Continuous g₁) (hg₂ : Continuous g₂) (M₁ M₂ : ℝ)
    (hb₁ : ∀ y ≥ 0, |g₁ y| ≤ M₁) (hb₂ : ∀ y ≥ 0, |g₂ y| ≤ M₂)
    (h : ∀ c > 0, ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ 2 * g₁ y) =
      ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ 2 * g₂ y)) :
    g₁ 0 = g₂ 0 :=
  normal_jet_eq_of_moment_eq 2 g₁ g₂ hg₁ hg₂ M₁ M₂ hb₁ hb₂ h

/-! ## 6. Равномерная оценка разности (сжатие)

Если `|g| ≤ M`, то нормированный момент `∫₀^∞ e^{-2 c y} y g(y) dy` есть
`O(c⁻²)`: множитель `c²` ограничен. Это та часть, которая не требует предела и
даёт равномерную оценку остатка при наличии только `|δG| ≤ L y₀`. -/

/-- `∫₀^∞ e^{-2 c y} y g(y) dy` оценивается как `M / (4 c²)` при `|g| ≤ M`. -/
theorem abs_integral_exp_neg_two_mul_mul_le (g : ℝ → ℝ) (M c : ℝ)
    (_hg : Continuous g) (hb : ∀ y ≥ 0, |g y| ≤ M) (hc : 0 < c) :
    |∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * g y)| ≤ M / (4 * c ^ 2) := by
  have hM : 0 ≤ M := (abs_nonneg (g 0)).trans (hb 0 le_rfl)
  have hInt : Integrable (fun y : ℝ => y * Real.exp (-(2 * c * y)))
      (volume.restrict (Ioi 0)) := by
    have hG := Real.GammaIntegral_convergent (s := (2 : ℝ)) (by norm_num)
    have hfun : (fun t : ℝ => Real.exp (-t) * t ^ ((2 : ℝ) - 1))
        = fun t : ℝ => t * Real.exp (-t) := by
      funext t
      rw [show (2 : ℝ) - 1 = 1 by norm_num, Real.rpow_one]
      ring
    rw [hfun] at hG
    have hG' : IntegrableOn (fun t : ℝ => t * Real.exp (-t)) (Ioi (2 * c * 0)) := by
      simpa only [mul_zero] using hG
    have hcomp := (integrableOn_Ioi_comp_mul_left_iff
      (fun t : ℝ => t * Real.exp (-t)) 0 (show (0 : ℝ) < 2 * c by positivity)).mpr hG'
    have hcomp' : Integrable (fun y : ℝ => (2 * c * y) * Real.exp (-(2 * c * y)))
        (volume.restrict (Ioi 0)) := hcomp
    refine (hcomp'.const_mul ((2 * c)⁻¹)).congr ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with y _
    show (2 * c)⁻¹ * ((2 * c * y) * Real.exp (-(2 * c * y)))
      = y * Real.exp (-(2 * c * y))
    field_simp
  have hmajor : Integrable (fun y : ℝ => M * (y * Real.exp (-(2 * c * y))))
      (volume.restrict (Ioi 0)) := hInt.const_mul M
  have hle : ∀ y ∈ Ioi (0 : ℝ), ‖Real.exp (-(2 * c * y)) * (y * g y)‖
      ≤ M * (y * Real.exp (-(2 * c * y))) := by
    intro y hy
    have hy0 : 0 ≤ y := le_of_lt hy
    have hgy : |g y| ≤ M := hb y hy0
    have hexp : (0 : ℝ) < Real.exp (-(2 * c * y)) := Real.exp_pos _
    rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_of_pos hexp, abs_of_nonneg hy0]
    calc Real.exp (-(2 * c * y)) * (y * |g y|)
        ≤ Real.exp (-(2 * c * y)) * (y * M) := by
          gcongr
      _ = M * (y * Real.exp (-(2 * c * y))) := by ring
  have hnorm := norm_integral_le_integral_norm
    (μ := volume.restrict (Ioi 0))
    (f := fun y : ℝ => Real.exp (-(2 * c * y)) * (y * g y))
  rw [Real.norm_eq_abs] at hnorm
  refine hnorm.trans ?_
  have hmono : (∫ y in Ioi 0, ‖Real.exp (-(2 * c * y)) * (y * g y)‖)
      ≤ ∫ y in Ioi 0, M * (y * Real.exp (-(2 * c * y))) := by
    refine integral_mono_of_nonneg ?_ hmajor ?_
    · filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
      exact norm_nonneg _
    · filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
      exact hle y hy
  refine hmono.trans ?_
  rw [integral_const_mul, integral_id_mul_exp_neg_two_mul c hc]
  rw [show M * (1 / (4 * c ^ 2)) = M / (4 * c ^ 2) by field_simp]

/-! ## 7. Модельная энергия поперечного пакета при линейном профиле

Для поперечного пакета `u_c = e^{-c y₀} cos (c y₁) a` точное тождество
`(∂₀u)² + (∂₁u)² = c² e^{-2 c y₀} ‖a‖²` убирает осцилляции, и энергия
с линейным профилем `G(y) = G₀ + G₁ y` вычисляется явно:
`∫₀^∞ G(y) c² e^{-2 c y} dy = G₀ c / 2 + G₁ / 4`. -/

/-- `∫₀^∞ c² e^{-2 c y} dy = c / 2`. -/
theorem integral_c_sq_exp_neg_two_mul (c : ℝ) (hc : 0 < c) :
    (∫ y : ℝ in Ioi 0, c ^ 2 * Real.exp (-(2 * c * y))) = c / 2 := by
  rw [integral_const_mul, integral_exp_neg_two_mul c hc]
  field_simp

/-- `∫₀^∞ c² y e^{-2 c y} dy = 1 / 4`. -/
theorem integral_c_sq_mul_id_exp_neg_two_mul (c : ℝ) (hc : 0 < c) :
    (∫ y : ℝ in Ioi 0, c ^ 2 * (y * Real.exp (-(2 * c * y)))) = 1 / 4 := by
  rw [integral_const_mul, integral_id_mul_exp_neg_two_mul c hc]
  have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 hc.ne'
  field_simp

/-- Точная энергия линейного профиля:
`∫₀^∞ (G₀ + G₁ y) c² e^{-2 c y} dy = G₀ c / 2 + G₁ / 4`. -/
theorem transverseModelEnergy_linear (G₀ G₁ c : ℝ) (hc : 0 < c) :
    (∫ y in Ioi 0, (G₀ + G₁ * y) * (c ^ 2 * Real.exp (-(2 * c * y))))
      = G₀ * c / 2 + G₁ / 4 := by
  have h1 := integral_c_sq_exp_neg_two_mul c hc
  have h2 := integral_c_sq_mul_id_exp_neg_two_mul c hc
  have hint1 : Integrable (fun y : ℝ => c ^ 2 * Real.exp (-(2 * c * y)))
      (volume.restrict (Ioi 0)) := by
    have hG := Real.GammaIntegral_convergent (s := (1 : ℝ)) (by norm_num)
    have hfun : (fun t : ℝ => Real.exp (-t) * t ^ ((1 : ℝ) - 1))
        = fun t : ℝ => Real.exp (-t) := by
      funext t
      rw [show (1 : ℝ) - 1 = 0 by norm_num, Real.rpow_zero, mul_one]
    rw [hfun] at hG
    have hG' : IntegrableOn (fun t : ℝ => Real.exp (-t)) (Ioi (2 * c * 0)) := by
      simpa only [mul_zero] using hG
    have hcomp := (integrableOn_Ioi_comp_mul_left_iff
      (fun t : ℝ => Real.exp (-t)) 0 (show (0 : ℝ) < 2 * c by positivity)).mpr hG'
    have hcomp' : Integrable (fun y : ℝ => Real.exp (-(2 * c * y)))
        (volume.restrict (Ioi 0)) := hcomp
    exact hcomp'.const_mul (c ^ 2)
  have hint2 : Integrable (fun y : ℝ => c ^ 2 * (y * Real.exp (-(2 * c * y))))
      (volume.restrict (Ioi 0)) := by
    have hG := Real.GammaIntegral_convergent (s := (2 : ℝ)) (by norm_num)
    have hfun : (fun t : ℝ => Real.exp (-t) * t ^ ((2 : ℝ) - 1))
        = fun t : ℝ => t * Real.exp (-t) := by
      funext t
      rw [show (2 : ℝ) - 1 = 1 by norm_num, Real.rpow_one]
      ring
    rw [hfun] at hG
    have hG' : IntegrableOn (fun t : ℝ => t * Real.exp (-t)) (Ioi (2 * c * 0)) := by
      simpa only [mul_zero] using hG
    have hcomp := (integrableOn_Ioi_comp_mul_left_iff
      (fun t : ℝ => t * Real.exp (-t)) 0 (show (0 : ℝ) < 2 * c by positivity)).mpr hG'
    have hcomp' : Integrable (fun y : ℝ => (2 * c * y) * Real.exp (-(2 * c * y)))
        (volume.restrict (Ioi 0)) := hcomp
    refine ((hcomp'.const_mul ((2 * c)⁻¹)).const_mul (c ^ 2)).congr ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with y _
    show c ^ 2 * ((2 * c)⁻¹ * ((2 * c * y) * Real.exp (-(2 * c * y))))
      = c ^ 2 * (y * Real.exp (-(2 * c * y)))
    field_simp
  have hsplit : (∫ y in Ioi 0, (G₀ + G₁ * y) * (c ^ 2 * Real.exp (-(2 * c * y))))
      = G₀ * (∫ y in Ioi 0, c ^ 2 * Real.exp (-(2 * c * y)))
        + G₁ * (∫ y in Ioi 0, c ^ 2 * (y * Real.exp (-(2 * c * y)))) := by
    rw [← integral_const_mul, ← integral_const_mul, ← integral_add
      (hint1.const_mul G₀) (hint2.const_mul G₁)]
    congr 1
    ext y
    ring
  rw [hsplit, h1, h2]
  ring

/-- **Восстановление первой нормальной производной `G`.** Если нулевой порядок
уже известен (`G₀ = G₀'`, то есть `G₁(x₀) = G₂(x₀)`), а модельные энергии
линейных профилей совпадают при всех `c > 0`, то совпадают и наклоны
`G₁ = G₁'` (то есть `∂_ν G₁(x₀) = ∂_ν G₂(x₀)`). -/
theorem normal_deriv_eq_of_linear_energy (G₀ G₁ G₀' G₁' : ℝ)
    (h : ∀ c > 0, G₀ * c / 2 + G₁ / 4 = G₀' * c / 2 + G₁' / 4) :
    G₀ = G₀' ∧ G₁ = G₁' := by
  have h1 := h 1 one_pos
  have h2 := h 2 (by norm_num)
  norm_num at h1 h2
  constructor <;> linarith


/-! ## 8. Субглавная поправка пакета не меняет предел

Поправка `c⁻¹ y² q(y)` к профилю пакета (компенсирующая первую производную
якобиана карты и коэффициентов `K, G`) входит в нормированный момент с
множителем `(2c)`; её вклад исчезает при `c → ∞`, поэтому нормальная
производная восстанавливается по главному члену. -/

/-- Субглавная поправка исчезает в пределе: для непрерывной ограниченной `q`
`(2c) ∫₀^∞ e^{-2 c y} y² q(y) dy → 0`. -/
theorem tendsto_two_c_integral_exp_mul_sq_mul (q : ℝ → ℝ) (N : ℝ)
    (hq : Continuous q) (hb : ∀ y ≥ 0, |q y| ≤ N) :
    Tendsto (fun c : ℝ =>
      (2 * c) * ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ 2 * q y)) atTop (nhds 0) := by
  have hmain := tendsto_moment_integral 2 q hq N hb
  have hinv : Tendsto (fun c : ℝ => (2 * c)⁻¹ ^ 2) atTop (nhds 0) := by
    have h2 : Tendsto (fun c : ℝ => 2 * c) atTop atTop :=
      tendsto_id.const_mul_atTop (by norm_num)
    have h1 : Tendsto (fun c : ℝ => (2 * c)⁻¹) atTop (nhds 0) :=
      tendsto_inv_atTop_zero.comp h2
    have h3 := h1.mul h1
    simpa [pow_two] using h3
  have hprod := hinv.mul hmain
  have heq : (fun c : ℝ =>
      (2 * c) * ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ 2 * q y))
      =ᶠ[atTop] fun c : ℝ => (2 * c)⁻¹ ^ 2 * ((2 * c) ^ 3 *
        ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ 2 * q y)) := by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with c hc
    have h2c : 2 * c ≠ 0 := by positivity
    field_simp
  have hfin := hprod.congr' heq.symm
  simpa using hfin

/-- **Обнаружение первой нормальной производной с субглавной поправкой.**
Если нормированные моменты двух профилей отличаются на исчезающий вклад
поправки `(2c) ∫ e^{-2cy} y² q`, то предельные нормальные производные равны. -/
theorem first_normal_jet_eq_of_corrected_moment_eq (g₁ g₂ q : ℝ → ℝ)
    (hg₁ : Continuous g₁) (hg₂ : Continuous g₂) (hq : Continuous q)
    (M₁ M₂ N : ℝ) (hb₁ : ∀ y ≥ 0, |g₁ y| ≤ M₁)
    (hb₂ : ∀ y ≥ 0, |g₂ y| ≤ M₂) (hqb : ∀ y ≥ 0, |q y| ≤ N)
    (h : ∀ c > 0,
      ((2 * c) ^ 2 * ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * g₁ y))
      = ((2 * c) ^ 2 * ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * g₂ y))
        + (2 * c) * ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ 2 * q y)) :
    g₁ 0 = g₂ 0 := by
  have hcorr := tendsto_two_c_integral_exp_mul_sq_mul q N hq hqb
  have h1' : Tendsto (fun c : ℝ => (2 * c) ^ 2 *
      ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * g₁ y)) atTop (nhds (g₁ 0)) := by
    have hmom := tendsto_moment_integral 1 g₁ hg₁ M₁ hb₁
    have hfac : (∫ t in Ioi 0, t ^ 1 * Real.exp (-t)) = 1 := by
      rw [integral_pow_mul_exp_neg_Ioi]
      norm_num
    rw [hfac] at hmom
    have hfun : (fun c : ℝ => (2 * c) ^ (1 + 1) *
        ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ 1 * g₁ y))
        = fun c : ℝ => (2 * c) ^ 2 *
          ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * g₁ y) := by
      funext c
      norm_num
    rw [hfun] at hmom
    simpa using hmom
  have h2'' : Tendsto (fun c : ℝ => (2 * c) ^ 2 *
      ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * g₂ y)) atTop (nhds (g₂ 0)) := by
    have hmom := tendsto_moment_integral 1 g₂ hg₂ M₂ hb₂
    have hfac : (∫ t in Ioi 0, t ^ 1 * Real.exp (-t)) = 1 := by
      rw [integral_pow_mul_exp_neg_Ioi]
      norm_num
    rw [hfac] at hmom
    have hfun : (fun c : ℝ => (2 * c) ^ (1 + 1) *
        ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ 1 * g₂ y))
        = fun c : ℝ => (2 * c) ^ 2 *
          ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * g₂ y) := by
      funext c
      norm_num
    rw [hfun] at hmom
    simpa using hmom
  have h2' : Tendsto (fun c : ℝ =>
      ((2 * c) ^ 2 * ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * g₂ y))
        + (2 * c) * ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ 2 * q y))
      atTop (nhds (g₂ 0)) := by
    have hsum := h2''.add hcorr
    simpa using hsum
  have heq : (fun c : ℝ => (2 * c) ^ 2 *
      ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * g₁ y))
      =ᶠ[atTop] fun c : ℝ =>
      ((2 * c) ^ 2 * ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * g₂ y))
        + (2 * c) * ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y ^ 2 * q y) := by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with c hc
    exact h c hc
  exact tendsto_nhds_unique (h1'.congr' heq) h2'

/-! ## 9. Разложение второго порядка вдоль нормального профиля -/

/-- **Остаток Тейлора второго порядка на отрезке.** Если `f` трижды непрерывно
дифференцируема на `[0, δ]`, а её третья производная ограничена на нём
константой `C`, то для `x ∈ [0, δ]`
`|f x - (f 0 + x f'(0) + x²/2 f''(0))| ≤ C x³ / 2`. -/
theorem second_order_taylor_bound_on_interval {f : ℝ → ℝ} {δ C x : ℝ}
    (hf : ContDiffOn ℝ 3 f (Icc 0 δ))
    (hC : ∀ y ∈ Icc 0 δ, ‖iteratedDerivWithin 3 f (Icc 0 δ) y‖ ≤ C)
    (hx : x ∈ Icc 0 δ) :
    ‖f x - (f 0 + x * iteratedDerivWithin 1 f (Icc 0 δ) 0
      + x ^ 2 / 2 * iteratedDerivWithin 2 f (Icc 0 δ) 0)‖ ≤ C * x ^ 3 / 2 := by
  have hmain := taylor_mean_remainder_bound (f := f) (a := 0) (b := δ) (C := C)
    (x := x) (n := 2) hf hx hC
  have hpoly : taylorWithinEval f 2 (Icc 0 δ) 0 x =
      f 0 + x * iteratedDerivWithin 1 f (Icc 0 δ) 0
        + x ^ 2 / 2 * iteratedDerivWithin 2 f (Icc 0 δ) 0 := by
    rw [taylor_within_apply]
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add,
      iteratedDerivWithin_zero, Nat.factorial_zero, Nat.factorial_one,
      Nat.factorial_two, Nat.cast_ofNat, Nat.cast_one, inv_one, pow_zero, mul_one,
      sub_zero, pow_one, smul_eq_mul]
    ring
  rw [hpoly] at hmain
  simpa using hmain

/-! ## 10. Субглавная поправка `c⁻¹ y₀ b` и её `H¹`-оценка -/

/-- Субглавная поправка к поперечному пакету: `c⁻¹ (χ y · y₀) • b`. -/
def transverseCorrection (χ : X → ℝ) (b : V) (c : ℝ) (y : X) : V :=
  (c⁻¹ * (χ y * y 0)) • b

/-- Координатная производная вещественной функции: `fderiv χ y (coordVector i)`. -/
def scalarCoordDeriv (χ : X → ℝ) (i : Fin 3) (y : X) : ℝ :=
  fderiv ℝ χ y (coordVector i)

lemma transverseCorrection_eq_zero_of_notMem_tsupport (χ : X → ℝ) (b : V) (c : ℝ)
    {y : X} (hy : y ∉ tsupport χ) :
    transverseCorrection χ b c y = 0 := by
  have hχ : χ y = 0 := image_eq_zero_of_notMem_tsupport hy
  simp [transverseCorrection, hχ]

lemma contDiff_transverseCorrection (χ : X → ℝ) (hχ : ContDiff ℝ (⊤ : ℕ∞) χ)
    (b : V) (c : ℝ) :
    ContDiff ℝ (⊤ : ℕ∞) (transverseCorrection χ b c) := by
  unfold transverseCorrection
  have h0 : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => y 0) :=
    (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0).contDiff
  exact ((contDiff_const.mul (hχ.mul h0)).smul contDiff_const)

lemma tsupport_transverseCorrection_subset (χ : X → ℝ) (b : V) (c : ℝ) :
    tsupport (transverseCorrection χ b c) ⊆ tsupport χ := by
  apply closure_minimal _ (isClosed_tsupport χ)
  intro y hy
  simp only [Function.mem_support, ne_eq] at hy
  by_contra hmem
  exact hy (transverseCorrection_eq_zero_of_notMem_tsupport χ b c hmem)

lemma hasCompactSupport_transverseCorrection (χ : X → ℝ) (hχcs : HasCompactSupport χ)
    (b : V) (c : ℝ) :
    HasCompactSupport (transverseCorrection χ b c) :=
  hχcs.of_isClosed_subset (isClosed_tsupport _) (tsupport_transverseCorrection_subset χ b c)

lemma norm_transverseCorrection_le (χ : X → ℝ) (b : V) (c R : ℝ) (hc : 0 < c)
    (hR0 : 0 ≤ R) (hy0 : 0 ≤ y 0) (hyR : y 0 ≤ R) (hχ : ‖χ y‖ ≤ 1) :
    ‖transverseCorrection χ b c y‖ ≤ c⁻¹ * R * ‖b‖ := by
  have habs : |y 0| ≤ R := abs_le.mpr ⟨by linarith, hyR⟩
  have hχabs : |χ y| ≤ 1 := by rwa [Real.norm_eq_abs] at hχ
  have hprod : |χ y * y 0| ≤ 1 * R := by
    rw [abs_mul]
    exact mul_le_mul hχabs habs (abs_nonneg _) zero_le_one
  unfold transverseCorrection
  rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_pos (inv_pos.mpr hc)]
  calc c⁻¹ * |χ y * y 0| * ‖b‖ ≤ c⁻¹ * (1 * R) * ‖b‖ := by gcongr
    _ = c⁻¹ * R * ‖b‖ := by ring

/-- Оценка интеграла по носителю: если `F ≥ 0`, `F = 0` вне `tsupport χ` и
`F ≤ M` на `tsupport χ`, то `∫ F ≤ M · |tsupport χ|`. -/
lemma integral_le_measure_mul_of_support_bound
    (χ : X → ℝ) (hχcs : HasCompactSupport χ) (F : X → ℝ)
    (hFnn : ∀ y, 0 ≤ F y) (hFsupp : ∀ y, y ∉ tsupport χ → F y = 0)
    (M : ℝ) (hM : 0 ≤ M) (hpoint : ∀ y ∈ tsupport χ, F y ≤ M) :
    ∫ y, F y ≤ M * (volume (tsupport χ)).toReal := by
  have hK : MeasurableSet (tsupport χ) := (isClosed_tsupport χ).measurableSet
  haveI : IsFiniteMeasure (volume.restrict (tsupport χ)) :=
    ⟨by rw [Measure.restrict_apply_univ]; exact hχcs.measure_lt_top⟩
  have hsupp_eq : ∫ y, F y = ∫ y in tsupport χ, F y :=
    (setIntegral_eq_integral_of_forall_compl_eq_zero hFsupp).symm
  rw [hsupp_eq]
  have hbound := norm_integral_le_of_norm_le_const
    (μ := volume.restrict (tsupport χ)) (f := F) (C := M) ?_
  · have hnonneg : 0 ≤ ∫ y in tsupport χ, F y :=
      setIntegral_nonneg hK (fun y _ => hFnn y)
    have hEq : ‖∫ y in tsupport χ, F y‖ = ∫ y in tsupport χ, F y := by
      rw [Real.norm_eq_abs, abs_of_nonneg hnonneg]
    rw [← hEq]
    refine hbound.trans_eq ?_
    rw [measureReal_restrict_apply_univ, Measure.real]
  · filter_upwards [ae_restrict_mem hK] with y hy
    rw [Real.norm_eq_abs, abs_of_nonneg (hFnn y)]
    exact hpoint y hy

lemma integral_exp_weight_transverseCorrection_sq_le
    (χ : X → ℝ) (b : V) (c R : ℝ) (hc : 0 < c) (hR0 : 0 ≤ R)
    (hχcs : HasCompactSupport χ)
    (hχsupp : tsupport χ ⊆ {y : X | 0 ≤ y 0})
    (hχR : ∀ y ∈ tsupport χ, y 0 ≤ R)
    (hχbd : ∀ y, ‖χ y‖ ≤ 1) :
    ∫ y, Real.exp (-2 * c * y 0) * ‖transverseCorrection χ b c y‖ ^ 2
      ≤ (R ^ 2 * ‖b‖ ^ 2 * (volume (tsupport χ)).toReal) / c ^ 2 := by
  have hM : 0 ≤ R ^ 2 * ‖b‖ ^ 2 / c ^ 2 := by positivity
  have hmain := integral_le_measure_mul_of_support_bound χ hχcs
    (fun y => Real.exp (-2 * c * y 0) * ‖transverseCorrection χ b c y‖ ^ 2)
    (fun y => by positivity)
    (fun y hy => by
      rw [transverseCorrection_eq_zero_of_notMem_tsupport χ b c hy]
      simp)
    (R ^ 2 * ‖b‖ ^ 2 / c ^ 2) hM ?_
  · calc ∫ y, Real.exp (-2 * c * y 0) * ‖transverseCorrection χ b c y‖ ^ 2
        ≤ (R ^ 2 * ‖b‖ ^ 2 / c ^ 2) * (volume (tsupport χ)).toReal := hmain
      _ = (R ^ 2 * ‖b‖ ^ 2 * (volume (tsupport χ)).toReal) / c ^ 2 := by ring
  · intro y hy
    have hy0 : 0 ≤ y 0 := hχsupp hy
    have hyR : y 0 ≤ R := hχR y hy
    have hexp : Real.exp (-2 * c * y 0) ≤ 1 := by
      rw [Real.exp_le_one_iff]
      nlinarith
    have hnorm := norm_transverseCorrection_le χ b c R hc hR0 hy0 hyR (hχbd y)
    have hsq : ‖transverseCorrection χ b c y‖ ^ 2 ≤ (c⁻¹ * R * ‖b‖) ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) hnorm 2
    calc Real.exp (-2 * c * y 0) * ‖transverseCorrection χ b c y‖ ^ 2
        ≤ 1 * (c⁻¹ * R * ‖b‖) ^ 2 :=
          mul_le_mul hexp hsq (sq_nonneg _) zero_le_one
      _ = R ^ 2 * ‖b‖ ^ 2 / c ^ 2 := by
          field_simp

lemma coordDeriv_transverseCorrection (χ : X → ℝ) (hχ : ContDiff ℝ (⊤ : ℕ∞) χ)
    (b : V) (c : ℝ) (i : Fin 3) (y : X) :
    coordDeriv (transverseCorrection χ b c) i y =
      (c⁻¹ * (scalarCoordDeriv χ i y * y 0 + χ y * coordVector i 0)) • b := by
  have hχd : DifferentiableAt ℝ χ y := (hχ.differentiable (by simp)).differentiableAt
  have hy0 : DifferentiableAt ℝ (fun z : X => z 0) y := by fun_prop
  have hscalar : DifferentiableAt ℝ (fun z : X => c⁻¹ * (χ z * z 0)) y :=
    (hχd.mul hy0).const_mul (c⁻¹)
  unfold coordDeriv transverseCorrection
  rw [fderiv_smul_const hscalar b]
  simp only [ContinuousLinearMap.smulRight_apply]
  congr 1
  have hχ0 : HasFDerivAt (fun z : X => χ z * z 0)
      (χ y • fderiv ℝ (fun z : X => z 0) y + (y 0) • fderiv ℝ χ y) y :=
    hχd.hasFDerivAt.mul hy0.hasFDerivAt
  have hmain : fderiv ℝ (fun z : X => c⁻¹ * (χ z * z 0)) y
      = c⁻¹ • (χ y • fderiv ℝ (fun z : X => z 0) y + (y 0) • fderiv ℝ χ y) :=
    (hχ0.const_mul (c⁻¹)).fderiv
  rw [hmain]
  simp only [smul_apply, add_apply, smul_eq_mul,
    scalarCoordDeriv]
  have hproj : (fderiv ℝ (fun z : X => z 0) y) (coordVector i) = coordVector i 0 := by
    have h : HasFDerivAt (fun z : X => z 0)
        (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0) y :=
      (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0).hasFDerivAt
    rw [h.fderiv]
    simp [PiLp.proj_apply]
  rw [hproj]
  ring

lemma norm_coordDeriv_transverseCorrection_le
    (χ : X → ℝ) (hχ : ContDiff ℝ (⊤ : ℕ∞) χ) (b : V) (c R D : ℝ)
    (hc : 0 < c) (habs : |y 0| ≤ R)
    (hχbd : ∀ z, ‖χ z‖ ≤ 1) (hD : ∀ z, ‖fderiv ℝ χ z‖ ≤ D) (i : Fin 3) :
    ‖coordDeriv (transverseCorrection χ b c) i y‖ ≤ c⁻¹ * (D * R + 1) * ‖b‖ := by
  have hD0 : 0 ≤ D := le_trans (norm_nonneg _) (hD 0)
  have hχy : |χ y| ≤ 1 := by
    have := hχbd y
    rwa [Real.norm_eq_abs] at this
  have hcoord : ‖coordVector i‖ = 1 := by simp [coordVector]
  have hDcoord : ‖scalarCoordDeriv χ i y‖ ≤ D := by
    rw [scalarCoordDeriv]
    calc ‖fderiv ℝ χ y (coordVector i)‖
        ≤ ‖fderiv ℝ χ y‖ * ‖coordVector i‖ := ContinuousLinearMap.le_opNorm _ _
      _ ≤ D * 1 := mul_le_mul (hD y) (le_of_eq hcoord) (norm_nonneg _) hD0
      _ = D := by ring
  have hcv : |coordVector i 0| ≤ 1 := by
    rw [coordVector]
    fin_cases i <;> simp
  have hterm : |scalarCoordDeriv χ i y * y 0 + χ y * coordVector i 0| ≤ D * R + 1 := by
    calc |scalarCoordDeriv χ i y * y 0 + χ y * coordVector i 0|
        ≤ |scalarCoordDeriv χ i y * y 0| + |χ y * coordVector i 0| := abs_add_le _ _
      _ = |scalarCoordDeriv χ i y| * |y 0| + |χ y| * |coordVector i 0| := by rw [abs_mul, abs_mul]
      _ ≤ D * R + 1 * 1 := by
          apply add_le_add
          · rw [Real.norm_eq_abs] at hDcoord
            exact mul_le_mul hDcoord habs (abs_nonneg _) hD0
          · exact mul_le_mul hχy hcv (abs_nonneg _) zero_le_one
      _ = D * R + 1 := by ring
  rw [coordDeriv_transverseCorrection χ hχ b c i y, norm_smul, Real.norm_eq_abs,
    abs_mul, abs_of_pos (inv_pos.mpr hc)]
  calc c⁻¹ * |scalarCoordDeriv χ i y * y 0 + χ y * coordVector i 0| * ‖b‖
      ≤ c⁻¹ * (D * R + 1) * ‖b‖ := by gcongr

lemma integral_exp_weight_coordDeriv_transverseCorrection_sq_le
    (χ : X → ℝ) (hχ : ContDiff ℝ (⊤ : ℕ∞) χ) (hχcs : HasCompactSupport χ)
    (b : V) (c R D : ℝ) (hc : 0 < c) (hR0 : 0 ≤ R)
    (hχsupp : tsupport χ ⊆ {y : X | 0 ≤ y 0})
    (hχR : ∀ y ∈ tsupport χ, y 0 ≤ R)
    (hχbd : ∀ y, ‖χ y‖ ≤ 1) (hD : ∀ y, ‖fderiv ℝ χ y‖ ≤ D) :
    ∫ y, Real.exp (-2 * c * y 0) * ‖coordDeriv (transverseCorrection χ b c) 0 y‖ ^ 2
      ≤ (c⁻¹ * (D * R + 1) * ‖b‖) ^ 2 * (volume (tsupport χ)).toReal := by
  have hM : 0 ≤ (c⁻¹ * (D * R + 1) * ‖b‖) ^ 2 := sq_nonneg _
  refine integral_le_measure_mul_of_support_bound χ hχcs _ (fun y => by positivity) ?_ _ hM ?_
  · intro y hy
    have hnot : y ∉ tsupport (transverseCorrection χ b c) :=
      fun h => hy (tsupport_transverseCorrection_subset χ b c h)
    rw [coordDeriv_eq_zero_of_not_mem_tsupport hnot 0]
    simp
  · intro y hy
    have hy0 : 0 ≤ y 0 := hχsupp hy
    have hyR : y 0 ≤ R := hχR y hy
    have habs : |y 0| ≤ R := abs_le.mpr ⟨by linarith, hyR⟩
    have hexp : Real.exp (-2 * c * y 0) ≤ 1 := by
      rw [Real.exp_le_one_iff]
      nlinarith
    have hnorm := norm_coordDeriv_transverseCorrection_le χ hχ b c R D hc habs hχbd hD 0
    calc Real.exp (-2 * c * y 0) *
          ‖coordDeriv (transverseCorrection χ b c) 0 y‖ ^ 2
        ≤ 1 * (c⁻¹ * (D * R + 1) * ‖b‖) ^ 2 :=
          mul_le_mul hexp (pow_le_pow_left₀ (norm_nonneg _) hnorm 2) (sq_nonneg _) zero_le_one
      _ = (c⁻¹ * (D * R + 1) * ‖b‖) ^ 2 := one_mul _

/-- Суммарная `H¹`-оценка поправки: взвешенные `L²`-интегралы значения и
нормальной производной ограничены величинами порядка `c⁻²`. -/
theorem transverseCorrection_weighted_sq_le
    (χ : X → ℝ) (hχ : ContDiff ℝ (⊤ : ℕ∞) χ) (hχcs : HasCompactSupport χ)
    (b : V) (c R D : ℝ) (hc : 0 < c) (hR0 : 0 ≤ R)
    (hχsupp : tsupport χ ⊆ {y : X | 0 ≤ y 0})
    (hχR : ∀ y ∈ tsupport χ, y 0 ≤ R)
    (hχbd : ∀ y, ‖χ y‖ ≤ 1) (hD : ∀ y, ‖fderiv ℝ χ y‖ ≤ D) :
    (∫ y, Real.exp (-2 * c * y 0) * ‖transverseCorrection χ b c y‖ ^ 2)
      + (∫ y, Real.exp (-2 * c * y 0) *
          ‖coordDeriv (transverseCorrection χ b c) 0 y‖ ^ 2)
      ≤ (R ^ 2 * ‖b‖ ^ 2 * (volume (tsupport χ)).toReal) / c ^ 2
        + (c⁻¹ * (D * R + 1) * ‖b‖) ^ 2 * (volume (tsupport χ)).toReal :=
  add_le_add
    (integral_exp_weight_transverseCorrection_sq_le χ b c R hc hR0 hχcs hχsupp hχR hχbd)
    (integral_exp_weight_coordDeriv_transverseCorrection_sq_le
      χ hχ hχcs b c R D hc hR0 hχsupp hχR hχbd hD)

/-- Экспоненциальное неравенство Пуанкаре улучшает оценку значения поправки
до порядка `c⁻⁴` (квадрат `O(c⁻²)`). -/
theorem transverseCorrection_weighted_sq_poincare
    (χ : X → ℝ) (hχ : ContDiff ℝ (⊤ : ℕ∞) χ) (hχcs : HasCompactSupport χ)
    (b : V) (c R D : ℝ) (hc : 0 < c) (hR0 : 0 ≤ R)
    (hχsupp : tsupport χ ⊆ {y : X | 0 ≤ y 0})
    (hχR : ∀ y ∈ tsupport χ, y 0 ≤ R)
    (hχbd : ∀ y, ‖χ y‖ ≤ 1) (hD : ∀ y, ‖fderiv ℝ χ y‖ ≤ D) :
    ∫ y, Real.exp (-2 * c * y 0) * ‖transverseCorrection χ b c y‖ ^ 2
      ≤ c⁻¹ ^ 2 *
        ((c⁻¹ * (D * R + 1) * ‖b‖) ^ 2 * (volume (tsupport χ)).toReal) := by
  have hp := exponential_poincare_halfspace (transverseCorrection χ b c) c hc
    (contDiff_transverseCorrection χ hχ b c)
    (hasCompactSupport_transverseCorrection χ hχcs b c)
  refine hp.trans ?_
  have hder := integral_exp_weight_coordDeriv_transverseCorrection_sq_le
    χ hχ hχcs b c R D hc hR0 hχsupp hχR hχbd hD
  have h1 : (1 / c ^ 2) *
      ∫ y, Real.exp (-2 * c * y 0) *
        ‖coordDeriv (transverseCorrection χ b c) 0 y‖ ^ 2
      ≤ (1 / c ^ 2) *
        ((c⁻¹ * (D * R + 1) * ‖b‖) ^ 2 * (volume (tsupport χ)).toReal) := by
    gcongr
  calc (1 / c ^ 2) *
        ∫ y, Real.exp (-2 * c * y 0) *
          ‖coordDeriv (transverseCorrection χ b c) 0 y‖ ^ 2
      ≤ (1 / c ^ 2) *
        ((c⁻¹ * (D * R + 1) * ‖b‖) ^ 2 * (volume (tsupport χ)).toReal) := h1
    _ = c⁻¹ ^ 2 *
        ((c⁻¹ * (D * R + 1) * ‖b‖) ^ 2 * (volume (tsupport χ)).toReal) := by
        rw [one_div, inv_pow]

/-! ## 11. Условные оболочки для нормальных производных

Нормальная производная восстанавливается из линейной модельной энергии
(следствие тождества Алессандрини для скорректированного пакета). Гипотеза
`hE` ниже --- это в точности асимптотика `DN`, которую даёт скорректированный
пакет; её вывод из `DN` пока не формализован. -/

/-- Из линейной модельной энергии первая нормальная струя `G` определяется
однозначно. -/
theorem normal_jet_one_eq_of_linear_energy (A : X ≃L[ℝ] X) (G₁ G₂ : X → ℝ) (x₀ : X)
    (h : ∀ c > 0,
      G₁ x₀ * c / 2 + normalJet A G₁ x₀ 1 / 4
        = G₂ x₀ * c / 2 + normalJet A G₂ x₀ 1 / 4) :
    normalJet A G₁ x₀ 1 = normalJet A G₂ x₀ 1 :=
  (normal_deriv_eq_of_linear_energy (G₁ x₀) (normalJet A G₁ x₀ 1)
    (G₂ x₀) (normalJet A G₂ x₀ 1) h).2

/-- Условная форма (альтернативный маршрут без `MainClaim`): `DN₁ = DN₂`,
нулевое равенство `G₁(x₀) = G₂(x₀)` и совпадение линейных модельных энергий
дают совпадение `∂_ν G`. Прямое следствие `MainClaim` для струй:
`normalJet_sub_eq_zero_of_mainclaim`. -/
theorem boundary_normal_deriv_G_unique_of_corrected_dn
    (Ω : Set X) (hΩ : Domain Ω) (K₁ G₁ K₂ G₂ : X → ℝ)
    (ha₁ : Admissible Ω K₁ G₁) (ha₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂)
    (hG : ∀ x₀ ∈ frontier Ω, G₁ x₀ = G₂ x₀)
    (A : X ≃L[ℝ] X)
    (hE : ∀ x₀ ∈ frontier Ω, ∀ c > 0,
      G₁ x₀ * c / 2 + normalJet A G₁ x₀ 1 / 4
        = G₂ x₀ * c / 2 + normalJet A G₂ x₀ 1 / 4) :
    ∀ x₀ ∈ frontier Ω, normalJet A G₁ x₀ 1 = normalJet A G₂ x₀ 1 :=
  fun x₀ hx₀ => normal_jet_one_eq_of_linear_energy A G₁ G₂ x₀ (hE x₀ hx₀)

/-- Однозначность нормальной производной по инъективному модельному множителю:
если `F` инъективна и `F (K₀ + K₁ t) = F (K₀' + K₁' t)` при всех `t`, то
`K₀ = K₀'` и `K₁ = K₁'`. -/
theorem normal_deriv_eq_of_injective_factor
    (F : ℝ → ℝ) (hF : Function.Injective F) (K₀ K₁ K₀' K₁' : ℝ)
    (h₀ : F K₀ = F K₀') (h : ∀ t : ℝ, F (K₀ + K₁ * t) = F (K₀' + K₁' * t)) :
    K₀ = K₀' ∧ K₁ = K₁' := by
  have h00 : K₀ = K₀' := hF h₀
  refine ⟨h00, ?_⟩
  have h1 := hF (h 1)
  rw [h00] at h1
  linarith

/-- Условная форма для `K` (альтернативный маршрут без `MainClaim`):
инъективность `K ↦ bulkFactor K (G₁ x₀)` и совпадение модельных множителей
вдоль нормали дают совпадение `∂_ν K`. Прямое следствие `MainClaim` для
струй: `normalJet_sub_eq_zero_of_mainclaim`. -/
theorem boundary_normal_deriv_K_unique_of_corrected_dn
    (Ω : Set X) (hΩ : Domain Ω) (K₁ G₁ K₂ G₂ : X → ℝ)
    (ha₁ : Admissible Ω K₁ G₁) (ha₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂)
    (hG : ∀ x₀ ∈ frontier Ω, G₁ x₀ = G₂ x₀)
    (A : X ≃L[ℝ] X) (x₀ : X) (hx₀ : x₀ ∈ frontier Ω)
    (hF : Function.Injective (fun K => bulkFactor K (G₁ x₀)))
    (hE : ∀ t : ℝ,
      bulkFactor (K₁ x₀ + normalJet A K₁ x₀ 1 * t) (G₁ x₀)
        = bulkFactor (K₂ x₀ + normalJet A K₂ x₀ 1 * t) (G₂ x₀)) :
    normalJet A K₁ x₀ 1 = normalJet A K₂ x₀ 1 := by
  have hGx : G₂ x₀ = G₁ x₀ := (hG x₀ hx₀).symm
  have h₀ : bulkFactor (K₁ x₀) (G₁ x₀) = bulkFactor (K₂ x₀) (G₁ x₀) := by
    have := hE 0
    rwa [mul_zero, add_zero, mul_zero, add_zero, hGx] at this
  have h : ∀ t : ℝ,
      bulkFactor (K₁ x₀ + normalJet A K₁ x₀ 1 * t) (G₁ x₀)
        = bulkFactor (K₂ x₀ + normalJet A K₂ x₀ 1 * t) (G₁ x₀) := by
    intro t
    have := hE t
    rwa [hGx] at this
  exact (normal_deriv_eq_of_injective_factor
    (fun K => bulkFactor K (G₁ x₀)) hF (K₁ x₀) (normalJet A K₁ x₀ 1)
    (K₂ x₀) (normalJet A K₂ x₀ 1) h₀ h).2

/-! ## 12. Модельная `hE` при постоянных `K, G` и плоской метрике -/

/-- Геометрический множитель поперечной модельной энергии. -/
def transverseCgeom (a : V) : ℝ :=
  (1 / 2) * ‖a‖ ^ 2 * (∫ s : ℝ, (packetBump : ℝ → ℝ) s ^ 2) ^ 2

/-- Геометрический множитель положителен при `a ≠ 0`. -/
theorem transverseCgeom_pos (a : V) (ha : a ≠ 0) : 0 < transverseCgeom a := by
  have h := Cgeom_pos a ha
  simpa [transverseCgeom] using h

/-- Модельная `hE` при постоянных `K, G` и плоской метрике: поперечная
модельная энергия сходится к `transverseCgeom a * G`. -/
theorem transverseModelEnergy_tendsto_Cgeom (δ G : ℝ) (hδ : 0 < δ) (a : V) :
    Tendsto (fun c : ℝ =>
        ‖a‖ ^ 2 * G * (c ^ 2 * ∫ t in (0 : ℝ)..δ,
          (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t))
        * ((c ^ (-1/2 : ℝ)) ^ 2 * (∫ s : ℝ, (packetBump : ℝ → ℝ) s ^ 2) ^ 2))
      atTop (nhds (transverseCgeom a * G)) := by
  have h := transverseModelEnergy_tendsto δ G hδ a
  have hlim : ‖a‖ ^ 2 * G * (1 / 2) *
      (∫ s : ℝ, (packetBump : ℝ → ℝ) s ^ 2) ^ 2 = transverseCgeom a * G := by
    unfold transverseCgeom
    ring
  rwa [hlim] at h

set_option maxHeartbeats 1000000 in
-- Раскрытие нормы интеграла и squeeze требуют больше heartbeat.
/-- Вклад субглавной поправки `c⁻¹ y q` в модельную энергию исчезает:
`c ∫₀^∞ e^{-2cy} y q(y) dy → 0` при ограниченной непрерывной `q`. -/
theorem tendsto_c_mul_integral_exp_mul_id_mul (q : ℝ → ℝ) (N : ℝ)
    (hq : Continuous q) (hb : ∀ y ≥ 0, |q y| ≤ N) :
    Tendsto (fun c : ℝ => c * ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * q y))
      atTop (nhds 0) := by
  have hlim : Tendsto (fun c : ℝ => N / (4 * c)) atTop (nhds 0) := by
    have h4 : Tendsto (fun c : ℝ => 4 * c) atTop atTop :=
      tendsto_id.const_mul_atTop (by norm_num)
    simpa using tendsto_const_nhds.div_atTop h4
  refine tendsto_zero_iff_norm_tendsto_zero.mpr ?_
  refine squeeze_zero' (Eventually.of_forall fun c => norm_nonneg _) ?_ hlim
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with c hc
  rw [Real.norm_eq_abs, abs_mul, abs_of_pos hc]
  calc c * |∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * q y)|
      ≤ c * (N / (4 * c ^ 2)) := by
        gcongr
        exact abs_integral_exp_neg_two_mul_mul_le q N c hq hb hc
    _ = N / (4 * c) := by
        field_simp

set_option maxHeartbeats 1000000 in
-- Сборка двух пределов (ведущего и поправки) требует больше heartbeat.
/-- Модельная `hE` с субглавной поправкой: ведущая модельная энергия имеет
предел `transverseCgeom a * G`, а вклад поправки `c⁻¹ y q` исчезает. -/
theorem transverseModelEnergy_corrected_tendsto (δ G : ℝ) (hδ : 0 < δ) (a : V)
    (q : ℝ → ℝ) (N : ℝ) (hq : Continuous q) (hb : ∀ y ≥ 0, |q y| ≤ N) :
    Tendsto (fun c : ℝ =>
        ‖a‖ ^ 2 * G * (c ^ 2 * ∫ t in (0 : ℝ)..δ,
          (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t))
        * ((c ^ (-1/2 : ℝ)) ^ 2 * (∫ s : ℝ, (packetBump : ℝ → ℝ) s ^ 2) ^ 2)
        + G * (c * ∫ y in Ioi 0, Real.exp (-(2 * c * y)) * (y * q y)))
      atTop (nhds (transverseCgeom a * G)) := by
  have h1 := transverseModelEnergy_tendsto_Cgeom δ G hδ a
  have h2 := (tendsto_c_mul_integral_exp_mul_id_mul q N hq hb).const_mul G
  have := h1.add h2
  simpa [mul_comm, mul_left_comm, mul_assoc] using this

/-! ## 13. Второй порядок Тейлора вдоль нормальной прямой -/

/-- Композиция остаточной оценки Тейлора с гладкой кривой. -/
theorem second_order_taylor_bound_comp
    (f : X → ℝ) (γ : ℝ → X) (s : Set X) (δ C : ℝ)
    (hf : ContDiffOn ℝ 3 f s)
    (hγ : ContDiff ℝ 3 γ)
    (hmap : MapsTo γ (Icc 0 δ) s)
    (hC : ∀ y ∈ Icc 0 δ, ‖iteratedDerivWithin 3 (f ∘ γ) (Icc 0 δ) y‖ ≤ C)
    (t : ℝ) (ht : t ∈ Icc 0 δ) :
    ‖(f ∘ γ) t - ((f ∘ γ) 0 + t * iteratedDerivWithin 1 (f ∘ γ) (Icc 0 δ) 0
      + t ^ 2 / 2 * iteratedDerivWithin 2 (f ∘ γ) (Icc 0 δ) 0)‖ ≤ C * t ^ 3 / 2 := by
  have hg : ContDiffOn ℝ 3 (f ∘ γ) (Icc 0 δ) :=
    hf.comp hγ.contDiffOn hmap
  exact second_order_taylor_bound_on_interval hg hC ht

/-- Первый коэффициент Тейлора вдоль прямой `t ↦ x₀ + t • ν`. -/
theorem iteratedDeriv_one_comp_affine
    (f : X → ℝ) (hf : ContDiffAt ℝ 3 f x₀) (ν : X) :
    iteratedDeriv 1 (fun t : ℝ => f (x₀ + t • ν)) 0 = fderiv ℝ f x₀ ν := by
  have hγ : HasDerivAt (fun t : ℝ => x₀ + t • ν) ν 0 := by
    have h := (hasDerivAt_id (0 : ℝ)).smul_const ν
    have h2 := h.const_add x₀
    simpa using h2
  have hfd : HasFDerivAt f (fderiv ℝ f x₀) x₀ :=
    (hf.differentiableAt (by norm_num)).hasFDerivAt
  have hfd' : HasFDerivAt f (fderiv ℝ f x₀) ((fun t : ℝ => x₀ + t • ν) 0) := by
    simpa using hfd
  have h := hfd'.comp_hasDerivAt 0 hγ
  rw [iteratedDeriv_one]
  exact h.deriv

/-- Второй коэффициент Тейлора вдоль прямой `t ↦ x₀ + t • ν`:
`g''(0) = f''(x₀)(ν, ν)`. -/
theorem iteratedDeriv_two_comp_affine
    (f : X → ℝ) (hf : ContDiffAt ℝ 3 f x₀) (ν : X) :
    iteratedDeriv 2 (fun t : ℝ => f (x₀ + t • ν)) 0
      = iteratedFDeriv ℝ 2 f x₀ (fun _ : Fin 2 => ν) := by
  have h2 : ContDiffAt ℝ 2 (fderiv ℝ f) x₀ := hf.fderiv_right (by norm_num)
  have hγ : ∀ t : ℝ, HasDerivAt (fun s : ℝ => x₀ + s • ν) ν t := by
    intro t
    have h := (hasDerivAt_id t).smul_const ν
    have h2' := h.const_add x₀
    simpa using h2'
  have hev1 : ∀ᶠ t in 𝓝 (0 : ℝ), DifferentiableAt ℝ f (x₀ + t • ν) := by
    have hcont : Continuous (fun t : ℝ => x₀ + t • ν) := by fun_prop
    have hy : ∀ᶠ y in 𝓝 x₀, DifferentiableAt ℝ f y :=
      (hf.eventually (by norm_num)).mono fun y hy => hy.differentiableAt (by norm_num)
    exact (hcont.tendsto 0).eventually (by simpa using hy)
  have hev2 : ∀ᶠ t in 𝓝 (0 : ℝ), DifferentiableAt ℝ (fderiv ℝ f) (x₀ + t • ν) := by
    have hcont : Continuous (fun t : ℝ => x₀ + t • ν) := by fun_prop
    have hy : ∀ᶠ y in 𝓝 x₀, DifferentiableAt ℝ (fderiv ℝ f) y :=
      (h2.eventually (by norm_num)).mono fun y hy => hy.differentiableAt (by norm_num)
    exact (hcont.tendsto 0).eventually (by simpa using hy)
  have hderiv_eq : (fun t : ℝ => deriv (fun s : ℝ => f (x₀ + s • ν)) t)
      =ᶠ[𝓝 0] fun t : ℝ => fderiv ℝ f (x₀ + t • ν) ν := by
    filter_upwards [hev1, hev2] with t htd htd2
    have hfd : HasFDerivAt f (fderiv ℝ f (x₀ + t • ν)) (x₀ + t • ν) := htd.hasFDerivAt
    have hfd' : HasFDerivAt f (fderiv ℝ f (x₀ + t • ν))
        ((fun s : ℝ => x₀ + s • ν) t) := hfd
    have h := hfd'.comp_hasDerivAt t (hγ t)
    exact h.deriv
  have hcomp : HasDerivAt (fun t : ℝ => fderiv ℝ f (x₀ + t • ν))
      ((fderiv ℝ (fderiv ℝ f) x₀) ν) 0 := by
    have h2d : HasFDerivAt (fderiv ℝ f) (fderiv ℝ (fderiv ℝ f) x₀) x₀ :=
      (h2.differentiableAt (by norm_num)).hasFDerivAt
    have h2d' : HasFDerivAt (fderiv ℝ f) (fderiv ℝ (fderiv ℝ f) x₀)
        ((fun s : ℝ => x₀ + s • ν) 0) := by simpa using h2d
    exact h2d'.comp_hasDerivAt 0 (hγ 0)
  have hrhs : HasDerivAt (fun t : ℝ => fderiv ℝ f (x₀ + t • ν) ν)
      (((fderiv ℝ (fderiv ℝ f) x₀) ν) ν) 0 := by
    have h := hcomp.clm_apply (hasDerivAt_const (0 : ℝ) ν)
    simpa using h
  rw [iteratedDeriv_succ, iteratedDeriv_one]
  rw [hderiv_eq.deriv_eq, hrhs.deriv]
  rw [iteratedFDeriv_two_apply]

/-- Итоговая оценка: на отрезке `[0, δ]` остаток второго порядка вдоль нормальной
прямой оценивается через `C t³`, где `C` берётся из равномерной оценки третьей
производной на компактном отрезке. -/
theorem boundary_taylor2_coeff_bound
    (f : X → ℝ) (s : Set X) (hf : ContDiffOn ℝ 3 f s) (hs : IsOpen s)
    (x₀ : X) (hx₀ : x₀ ∈ s) (ν : X) (δ : ℝ) (hδ : 0 < δ)
    (hseg : ∀ t ∈ Icc 0 δ, x₀ + t • ν ∈ s) :
    ∃ C, 0 ≤ C ∧ ∀ t ∈ Icc 0 δ,
      ‖f (x₀ + t • ν) - (f x₀ + t * fderiv ℝ f x₀ ν
        + t ^ 2 / 2 * iteratedFDeriv ℝ 2 f x₀ (fun _ : Fin 2 => ν))‖ ≤ C * t ^ 3 := by
  set g : ℝ → ℝ := fun t => f (x₀ + t • ν) with hgdef
  have hγ : ContDiff ℝ 3 (fun t : ℝ => x₀ + t • ν) := by fun_prop
  have hg : ContDiffOn ℝ 3 g (Icc 0 δ) := hf.comp hγ.contDiffOn hseg
  have huniq : UniqueDiffOn ℝ (Icc 0 δ) := uniqueDiffOn_Icc hδ
  have hcont : ContinuousOn (iteratedDerivWithin 3 g (Icc 0 δ)) (Icc 0 δ) :=
    hg.continuousOn_iteratedDerivWithin le_rfl huniq
  obtain ⟨C0, hC0⟩ := isCompact_Icc.exists_bound_of_continuousOn hcont
  have hf_at : ContDiffAt ℝ 3 f x₀ := hf.contDiffAt (hs.mem_nhds hx₀)
  have hg_at : ContDiffAt ℝ 3 g 0 := by
    have hγ_at : ContDiffAt ℝ 3 (fun t : ℝ => x₀ + t • ν) 0 := hγ.contDiffAt
    exact ContDiffAt.comp 0 (by simpa using hf_at) hγ_at
  have h0mem : (0 : ℝ) ∈ Icc 0 δ := ⟨le_rfl, hδ.le⟩
  have hd1 : iteratedDerivWithin 1 g (Icc 0 δ) 0 = fderiv ℝ f x₀ ν := by
    rw [iteratedDerivWithin_eq_iteratedDeriv huniq (hg_at.of_le (by norm_num)) h0mem]
    exact iteratedDeriv_one_comp_affine f hf_at ν
  have hd2 : iteratedDerivWithin 2 g (Icc 0 δ) 0
      = iteratedFDeriv ℝ 2 f x₀ (fun _ : Fin 2 => ν) := by
    rw [iteratedDerivWithin_eq_iteratedDeriv huniq (hg_at.of_le (by norm_num)) h0mem]
    exact iteratedDeriv_two_comp_affine f hf_at ν
  refine ⟨max C0 0, le_max_right _ _, fun t ht => ?_⟩
  have hmain := second_order_taylor_bound_on_interval (C := max C0 0) hg
    (fun y hy => (hC0 y hy).trans (le_max_left _ _)) ht
  have hg0 : g 0 = f x₀ := by simp [hgdef]
  rw [← hg0, ← hd1, ← hd2]
  have ht3 : 0 ≤ t ^ 3 := by
    have ht0 : 0 ≤ t := ht.1
    positivity
  nlinarith [hmain, ht3, le_max_right C0 0]

/-! ## 14. Сведение `DN` к энергии и ошибка сравнимого пакета

Здесь собирается вариационная часть шага N1: `DN f f` есть энергия решения
Дирихле, решение минимизирует энергию, а если пакет `v` с тем же следом имеет
энергетическую невязку `η`, то `H¹`-расстояние от `v` до решения есть
`O(η²)` по энергии, то есть `O(η)` по норме градиента. -/

/-- След и слабая разрешимость решения Дирихле. -/
theorem dirichletSolution_trace_and_weakSolution (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (hKG : Admissible Ω K G) (f : BoundaryData Ω) :
    trace Ω (dirichletSolution Ω K G f) = f ∧
      WeakSolution Ω K G (dirichletSolution Ω K G f) := by
  have hex : ∃ u : H1 Ω, trace Ω u = f ∧ WeakSolution Ω K G u :=
    (dirichlet_existence_uniqueness Ω hΩ K G hKG f).exists
  have h : dirichletSolution Ω K G f = Classical.choose hex := by
    dsimp [dirichletSolution]
    exact dite_eq_left hex
  rw [h]
  exact Classical.choose_spec hex

/-- `DN f f` равно энергии решения Дирихле с данными `f`. -/
theorem dn_self_eq_energy_dirichletSolution (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (hKG : Admissible Ω K G) (f : BoundaryData Ω) :
    DN Ω K G f f =
      energy Ω K G (dirichletSolution Ω K G f) (dirichletSolution Ω K G f) := by
  have h := dn_eq_energy_of_weakSolution_ds Ω hΩ K G hKG (dirichletSolution Ω K G f)
    (dirichletSolution_trace_and_weakSolution Ω hΩ K G hKG f).2
  rwa [(dirichletSolution_trace_and_weakSolution Ω hΩ K G hKG f).1] at h

/-- Принцип Дирихле: решение не превосходит по энергии любое поле с тем же следом. -/
theorem energy_dirichletSolution_le (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (hKG : Admissible Ω K G) (f : BoundaryData Ω) (v : H1 Ω)
    (hv : trace Ω v = f) :
    energy Ω K G (dirichletSolution Ω K G f) (dirichletSolution Ω K G f)
      ≤ energy Ω K G v v :=
  dirichlet_minimization Ω hΩ K G hKG (dirichletSolution Ω K G f) v
    (dirichletSolution_trace_and_weakSolution Ω hΩ K G hKG f).2
    (by rw [(dirichletSolution_trace_and_weakSolution Ω hΩ K G hKG f).1, hv])

/-- Энергия разности пакета и решения Дирихле равна разности энергий (слабая
разрешимость убивает перекрёстный член). -/
theorem energy_h1Sub_dirichletSolution (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (hKG : Admissible Ω K G) (f : BoundaryData Ω) (v : H1 Ω)
    (hv : trace Ω v = f) :
    energy Ω K G (h1Sub v (dirichletSolution Ω K G f)) (h1Sub v (dirichletSolution Ω K G f))
      = energy Ω K G v v
        - energy Ω K G (dirichletSolution Ω K G f) (dirichletSolution Ω K G f) := by
  set u := dirichletSolution Ω K G f
  have hW : WeakSolution Ω K G u := (dirichletSolution_trace_and_weakSolution Ω hΩ K G hKG f).2
  have hwu : HasZeroTrace Ω (h1Sub v u) :=
    (trace_eq_iff_zero_trace v u).mp (by rw [hv, (dirichletSolution_trace_and_weakSolution Ω hΩ K G hKG f).1])
  have h0 : energy Ω K G u (h1Sub v u) = 0 := hW _ hwu
  rw [energy_sub_right_ds Ω hΩ K G hKG u v u] at h0
  rw [energy_sub_right_ds Ω hΩ K G hKG (h1Sub v u) v u,
    energy_symm_ds Ω K G (h1Sub v u) v,
    energy_sub_right_ds Ω hΩ K G hKG v v u,
    energy_symm_ds Ω K G (h1Sub v u) u,
    energy_sub_right_ds Ω hΩ K G hKG u v u, energy_symm_ds Ω K G v u]
  linarith

/-- **Ошибка пакета по градиенту.** Если пакет `v` (с тем же следом, что у
решения) имеет энергетическую невязку `η √(gradNormSq ·)`, а энергия
коэрцитивна с константой `α`, то `gradNormSq (v − u_sol) ≤ (η/α)²`. -/
theorem gradNormSq_h1Sub_le_of_residual (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (hKG : Admissible Ω K G) (f : BoundaryData Ω) (v : H1 Ω)
    (hv : trace Ω v = f) (η : ℝ) (hη : 0 ≤ η)
    (hres : ∀ φ : H1 Ω, HasZeroTrace Ω φ →
      |energy Ω K G v φ| ≤ η * Real.sqrt (gradNormSq Ω φ))
    (α : ℝ) (hα : 0 < α)
    (hcoer : ∀ φ : H1 Ω, HasZeroTrace Ω φ →
      α * gradNormSq Ω φ ≤ energy Ω K G φ φ) :
    gradNormSq Ω (h1Sub v (dirichletSolution Ω K G f)) ≤ (η / α) ^ 2 := by
  set u := dirichletSolution Ω K G f
  set w := h1Sub v u
  have hwu : HasZeroTrace Ω w :=
    (trace_eq_iff_zero_trace v u).mp (by rw [hv, (dirichletSolution_trace_and_weakSolution Ω hΩ K G hKG f).1])
  have hdiff : energy Ω K G w w = energy Ω K G v v - energy Ω K G u u :=
    energy_h1Sub_dirichletSolution Ω hΩ K G hKG f v hv
  have hmin : energy Ω K G u u ≤ energy Ω K G v v :=
    energy_dirichletSolution_le Ω hΩ K G hKG f v hv
  have hcross : energy Ω K G w w = energy Ω K G v w := by
    have h0 : energy Ω K G u w = 0 :=
      (dirichletSolution_trace_and_weakSolution Ω hΩ K G hKG f).2 w hwu
    have h1 : energy Ω K G u w = energy Ω K G u v - energy Ω K G u u := by
      rw [energy_sub_right_ds Ω hΩ K G hKG u v u]
    rw [h0] at h1
    have h2 : energy Ω K G v w = energy Ω K G v v - energy Ω K G v u := by
      rw [energy_sub_right_ds Ω hΩ K G hKG v v u]
    rw [h2, energy_symm_ds Ω K G v u, hdiff]
    linarith
  have hnn : 0 ≤ energy Ω K G w w := by
    rw [hdiff]
    linarith
  have hcoerw : α * gradNormSq Ω w ≤ energy Ω K G w w := hcoer w hwu
  have hresw : |energy Ω K G v w| ≤ η * Real.sqrt (gradNormSq Ω w) := hres w hwu
  have hgn0 : 0 ≤ gradNormSq Ω w := by
    rw [gradNormSq]
    exact integral_nonneg fun x =>
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => mul_self_nonneg _
  have hkey : energy Ω K G w w ≤ η * Real.sqrt (gradNormSq Ω w) := by
    rw [hcross]
    exact (le_abs_self _).trans hresw
  have hsq : Real.sqrt (gradNormSq Ω w) ^ 2 = gradNormSq Ω w := Real.sq_sqrt hgn0
  have hs : Real.sqrt (gradNormSq Ω w) ≤ η / α := by
    rcases eq_or_lt_of_le (Real.sqrt_nonneg (gradNormSq Ω w)) with h0 | h0
    · rw [← h0]
      exact div_nonneg hη hα.le
    · have h1 : α * Real.sqrt (gradNormSq Ω w) ^ 2
          ≤ η * Real.sqrt (gradNormSq Ω w) := by
        rw [hsq]
        exact hcoerw.trans hkey
      have h2 : 0 < Real.sqrt (gradNormSq Ω w) := h0
      have h3 : (α * Real.sqrt (gradNormSq Ω w)) * Real.sqrt (gradNormSq Ω w)
          ≤ η * Real.sqrt (gradNormSq Ω w) := by
        simpa only [pow_two, mul_assoc] using h1
      have h4 : α * Real.sqrt (gradNormSq Ω w) ≤ η := le_of_mul_le_mul_right h3 h2
      rw [le_div_iff₀ hα]
      linarith
  calc gradNormSq Ω w = Real.sqrt (gradNormSq Ω w) ^ 2 := hsq.symm
    _ ≤ (η / α) ^ 2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) hs 2

/-- **Разность `DN` и энергии пакета.** В условиях предыдущей теоремы
`|DN f f − energy v v| ≤ η²/α`. -/
theorem abs_dn_self_sub_energy_le (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (hKG : Admissible Ω K G) (f : BoundaryData Ω) (v : H1 Ω)
    (hv : trace Ω v = f) (η : ℝ) (hη : 0 ≤ η)
    (hres : ∀ φ : H1 Ω, HasZeroTrace Ω φ →
      |energy Ω K G v φ| ≤ η * Real.sqrt (gradNormSq Ω φ))
    (α : ℝ) (hα : 0 < α)
    (hcoer : ∀ φ : H1 Ω, HasZeroTrace Ω φ →
      α * gradNormSq Ω φ ≤ energy Ω K G φ φ) :
    |DN Ω K G f f - energy Ω K G v v| ≤ η ^ 2 / α := by
  set u := dirichletSolution Ω K G f
  set w := h1Sub v u
  have hwu : HasZeroTrace Ω w :=
    (trace_eq_iff_zero_trace v u).mp (by rw [hv, (dirichletSolution_trace_and_weakSolution Ω hΩ K G hKG f).1])
  have hdiff : energy Ω K G w w = energy Ω K G v v - energy Ω K G u u :=
    energy_h1Sub_dirichletSolution Ω hΩ K G hKG f v hv
  have hnn : 0 ≤ energy Ω K G w w := by
    have hmin : energy Ω K G u u ≤ energy Ω K G v v :=
      energy_dirichletSolution_le Ω hΩ K G hKG f v hv
    rw [hdiff]
    linarith
  have hdn : DN Ω K G f f = energy Ω K G u u :=
    dn_self_eq_energy_dirichletSolution Ω hΩ K G hKG f
  have hgn := gradNormSq_h1Sub_le_of_residual Ω hΩ K G hKG f v hv η hη hres α hα hcoer
  have hcoerw : α * gradNormSq Ω w ≤ energy Ω K G w w := hcoer w hwu
  have hresw : |energy Ω K G v w| ≤ η * Real.sqrt (gradNormSq Ω w) := hres w hwu
  have hcross : energy Ω K G w w = energy Ω K G v w := by
    have h0 : energy Ω K G u w = 0 :=
      (dirichletSolution_trace_and_weakSolution Ω hΩ K G hKG f).2 w hwu
    have h1 : energy Ω K G u w = energy Ω K G u v - energy Ω K G u u := by
      rw [energy_sub_right_ds Ω hΩ K G hKG u v u]
    rw [h0] at h1
    have h2 : energy Ω K G v w = energy Ω K G v v - energy Ω K G v u := by
      rw [energy_sub_right_ds Ω hΩ K G hKG v v u]
    rw [h2, energy_symm_ds Ω K G v u, hdiff]
    linarith
  have hgn0 : 0 ≤ gradNormSq Ω w := by
    rw [gradNormSq]
    exact integral_nonneg fun x =>
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => mul_self_nonneg _
  have henergy : energy Ω K G w w ≤ η ^ 2 / α := by
    have hkey : energy Ω K G w w ≤ η * Real.sqrt (gradNormSq Ω w) := by
      rw [hcross]
      exact (le_abs_self _).trans hresw
    have hs : Real.sqrt (gradNormSq Ω w) ≤ η / α := by
      have hsq : Real.sqrt (gradNormSq Ω w) ^ 2 = gradNormSq Ω w := Real.sq_sqrt hgn0
      rcases eq_or_lt_of_le (Real.sqrt_nonneg (gradNormSq Ω w)) with h0 | h0
      · rw [← h0]
        exact div_nonneg hη hα.le
      · have h1 : α * Real.sqrt (gradNormSq Ω w) ^ 2
            ≤ η * Real.sqrt (gradNormSq Ω w) := by
          rw [hsq]
          exact hcoerw.trans hkey
        have h2 : 0 < Real.sqrt (gradNormSq Ω w) := h0
        have h3 : (α * Real.sqrt (gradNormSq Ω w)) * Real.sqrt (gradNormSq Ω w)
            ≤ η * Real.sqrt (gradNormSq Ω w) := by
          simpa only [pow_two, mul_assoc] using h1
        have h4 : α * Real.sqrt (gradNormSq Ω w) ≤ η := le_of_mul_le_mul_right h3 h2
        rw [le_div_iff₀ hα]
        linarith
    calc energy Ω K G w w ≤ η * Real.sqrt (gradNormSq Ω w) := hkey
      _ ≤ η * (η / α) := mul_le_mul_of_nonneg_left hs hη
      _ = η ^ 2 / α := by ring
  calc |DN Ω K G f f - energy Ω K G v v|
      = |energy Ω K G u u - energy Ω K G v v| := by rw [hdn]
    _ = energy Ω K G w w := by
        rw [hdiff, abs_of_nonpos (by linarith : energy Ω K G u u - energy Ω K G v v ≤ 0)]
        ring
    _ ≤ η ^ 2 / α := henergy

/-- **`DN` по пределу энергии пакета.** Если энергия пакета `v c` (с тем же
следом, что у `f c`) стремится к `L`, а его энергетическая невязка `η c` ---
к нулю, то `DN f f → L`. Это точная сборка A6: остаётся доказать предел
энергии пакета и убывание невязки. -/
theorem dn_tendsto_of_packet (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (hKG : Admissible Ω K G) (f : ℝ → BoundaryData Ω)
    (v : ℝ → H1 Ω) (hv : ∀ c, trace Ω (v c) = f c) (L : ℝ)
    (hL : Tendsto (fun c => energy Ω K G (v c) (v c)) atTop (nhds L))
    (η : ℝ → ℝ) (hη : Tendsto η atTop (nhds 0)) (hη0 : ∀ c, 0 ≤ η c)
    (hres : ∀ c φ, HasZeroTrace Ω φ →
      |energy Ω K G (v c) φ| ≤ η c * Real.sqrt (gradNormSq Ω φ))
    (α : ℝ) (hα : 0 < α)
    (hcoer : ∀ φ, HasZeroTrace Ω φ → α * gradNormSq Ω φ ≤ energy Ω K G φ φ) :
    Tendsto (fun c => DN Ω K G (f c) (f c)) atTop (nhds L) := by
  have hbound : ∀ c, |DN Ω K G (f c) (f c) - energy Ω K G (v c) (v c)|
      ≤ η c ^ 2 / α := fun c =>
    abs_dn_self_sub_energy_le Ω hΩ K G hKG (f c) (v c) (hv c) (η c) (hη0 c)
      (hres c) α hα hcoer
  have hlim : Tendsto (fun c => η c ^ 2 / α) atTop (nhds 0) := by
    have h2 : Tendsto (fun c => η c ^ 2) atTop (nhds 0) := by
      simpa [pow_two] using hη.mul hη
    simpa using h2.div_const α
  have habs : Tendsto (fun c => |DN Ω K G (f c) (f c) - energy Ω K G (v c) (v c)|)
      atTop (nhds 0) :=
    squeeze_zero (fun c => abs_nonneg _) hbound hlim
  have hdiff : Tendsto (fun c => DN Ω K G (f c) (f c) - energy Ω K G (v c) (v c))
      atTop (nhds 0) :=
    tendsto_zero_iff_norm_tendsto_zero.mpr (by simpa [Real.norm_eq_abs] using habs)
  have hfinal := hdiff.add hL
  simpa using hfinal

/-- **A6 через энергию пакета (альтернативный маршрут без `MainClaim`).**
Если для каждого допустимого материала и каждой граничной точки существует
пакет с данным следом, энергия которого сходится к `Cgeom x₀ * G x₀`, а невязка
стремится к нулю (и энергия коэрцитивна), то `DN₁ = DN₂` влечёт
`G₁ = G₂` на границе. После доказательства `MainClaim` этот маршрут не нужен
для основного результата: см. `boundary_normal_deriv_G_unique_of_mainclaim`. -/
theorem boundary_shear_modulus_unique_of_packet_energy
    (Ω : Set X) (hΩ : Domain Ω) (K₁ G₁ K₂ G₂ : X → ℝ)
    (ha₁ : Admissible Ω K₁ G₁) (ha₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂)
    (Cgeom : X → ℝ) (hCgeom : ∀ x₀ ∈ frontier Ω, 0 < Cgeom x₀)
    (f : ℝ → BoundaryData Ω)
    (hpacket : ∀ (K G : X → ℝ), Admissible Ω K G → ∀ x₀ ∈ frontier Ω,
      ∃ (v : ℝ → H1 Ω) (η : ℝ → ℝ) (α : ℝ),
        (∀ c, trace Ω (v c) = f c) ∧
        Tendsto (fun c => energy Ω K G (v c) (v c)) atTop (nhds (Cgeom x₀ * G x₀)) ∧
        Tendsto η atTop (nhds 0) ∧ (∀ c, 0 ≤ η c) ∧
        (∀ c φ, HasZeroTrace Ω φ →
          |energy Ω K G (v c) φ| ≤ η c * Real.sqrt (gradNormSq Ω φ)) ∧
        0 < α ∧ (∀ φ, HasZeroTrace Ω φ → α * gradNormSq Ω φ ≤ energy Ω K G φ φ)) :
    ∀ x₀ ∈ frontier Ω, G₁ x₀ = G₂ x₀ := by
  refine boundary_shear_modulus_unique_of_asymptotic Ω hΩ K₁ G₁ K₂ G₂ ha₁ ha₂ hDN
    Cgeom hCgeom f ?_
  intro K G hKG x₀ hx₀
  obtain ⟨v, η, α, hv, hL, hη, hη0, hres, hα, hcoer⟩ := hpacket K G hKG x₀ hx₀
  exact dn_tendsto_of_packet Ω hΩ K G hKG f v hv _ hL η hη hη0 hres α hα hcoer

/-- Коэрцитивность энергии на `H₀¹(Ω)` из допустимости: положительные
непрерывные `K, G` на компакте `closure Ω` имеют положительные минимумы,
и `DivergenceKorn.energy_coercive_grad` даёт константу `α > 0`. -/
theorem exists_energy_coercive_grad (Ω : Set X) (hΩ : Domain Ω) (K G : X → ℝ)
    (hKG : Admissible Ω K G) {x₀ : X} (hx₀ : x₀ ∈ frontier Ω) :
    ∃ α > 0, ∀ φ : H1 Ω, HasZeroTrace Ω φ → α * gradNormSq Ω φ ≤ energy Ω K G φ φ := by
  have hne : (closure Ω).Nonempty := ⟨x₀, frontier_subset_closure hx₀⟩
  obtain ⟨hKc, hGc⟩ := continuousOn_of_admissible Ω hKG
  obtain ⟨xk, hxk, hminK⟩ := hΩ.2.2.1.isCompact_closure.exists_isMinOn hne hKc
  obtain ⟨xg, hxg, hminG⟩ := hΩ.2.2.1.isCompact_closure.exists_isMinOn hne hGc
  exact energy_coercive_grad Ω hΩ K G hKG (K xk) (G xg)
    (hKG.2.2 xk hxk).2 (hKG.2.2 xg hxg).1
    (fun x hx => hminK hx) (fun x hx => hminG hx)

/-- **`DN` по пределу энергии пакета без гипотез коэрцитивности**: константа
коэрцитивности извлекается из допустимости (`exists_energy_coercive_grad`). -/
theorem dn_tendsto_of_packet' (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (hKG : Admissible Ω K G) (f : ℝ → BoundaryData Ω)
    (v : ℝ → H1 Ω) (hv : ∀ c, trace Ω (v c) = f c) (L : ℝ)
    (hL : Tendsto (fun c => energy Ω K G (v c) (v c)) atTop (nhds L))
    (η : ℝ → ℝ) (hη : Tendsto η atTop (nhds 0)) (hη0 : ∀ c, 0 ≤ η c)
    (hres : ∀ c φ, HasZeroTrace Ω φ →
      |energy Ω K G (v c) φ| ≤ η c * Real.sqrt (gradNormSq Ω φ))
    {x₀ : X} (hx₀ : x₀ ∈ frontier Ω) :
    Tendsto (fun c => DN Ω K G (f c) (f c)) atTop (nhds L) := by
  obtain ⟨α, hα, hcoer⟩ := exists_energy_coercive_grad Ω hΩ K G hKG hx₀
  exact dn_tendsto_of_packet Ω hΩ K G hKG f v hv L hL η hη hη0 hres α hα hcoer

/-- **A6, финальная форма (альтернативный маршрут без `MainClaim`).**
Как `boundary_shear_modulus_unique_of_packet_energy`,
но без гипотез коэрцитивности (`α > 0` и неравенство коэрцитивности): они
извлекаются из допустимости. Остаётся содержательная гипотеза `hpacket`:
предел энергии пакета и убывание невязки. После доказательства `MainClaim`
этот маршрут не нужен: см. `boundary_normal_deriv_G_unique_of_mainclaim`. -/
theorem boundary_shear_modulus_unique
    (Ω : Set X) (hΩ : Domain Ω) (K₁ G₁ K₂ G₂ : X → ℝ)
    (ha₁ : Admissible Ω K₁ G₁) (ha₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂)
    (Cgeom : X → ℝ) (hCgeom : ∀ x₀ ∈ frontier Ω, 0 < Cgeom x₀)
    (f : ℝ → BoundaryData Ω)
    (hpacket : ∀ (K G : X → ℝ), Admissible Ω K G → ∀ x₀ ∈ frontier Ω,
      ∃ (v : ℝ → H1 Ω) (η : ℝ → ℝ),
        (∀ c, trace Ω (v c) = f c) ∧
        Tendsto (fun c => energy Ω K G (v c) (v c)) atTop (nhds (Cgeom x₀ * G x₀)) ∧
        Tendsto η atTop (nhds 0) ∧ (∀ c, 0 ≤ η c) ∧
        (∀ c φ, HasZeroTrace Ω φ →
          |energy Ω K G (v c) φ| ≤ η c * Real.sqrt (gradNormSq Ω φ))) :
    ∀ x₀ ∈ frontier Ω, G₁ x₀ = G₂ x₀ := by
  refine boundary_shear_modulus_unique_of_asymptotic Ω hΩ K₁ G₁ K₂ G₂ ha₁ ha₂ hDN
    Cgeom hCgeom f ?_
  intro K G hKG x₀ hx₀
  obtain ⟨v, η, hv, hL, hη, hη0, hres⟩ := hpacket K G hKG x₀ hx₀
  exact dn_tendsto_of_packet' Ω hΩ K G hKG f v hv _ hL η hη hη0 hres hx₀


/-! ## 13. Двухчленное разложение `DN` и нормальные производные -/

/-- Двухчленное разложение `DN` с одним геометрическим множителем `C`
однозначно определяет второй коэффициент: при `G₁ = G₂` из равенства `DN`
для двух материалов и пределов
`DNᵢ c - C (Gᵢ c / 2 + Jᵢ / 4) → 0` следует `J₁ = J₂`. -/
theorem normal_jet_eq_of_two_term_tendsto (C : ℝ) (hC : 0 < C)
    (D₁ D₂ : ℝ → ℝ) (G₁ G₂ J₁ J₂ : ℝ)
    (hD : ∀ c, D₁ c = D₂ c)
    (h₁ : Tendsto (fun c : ℝ => D₁ c - C * (G₁ * c / 2 + J₁ / 4)) atTop (nhds 0))
    (h₂ : Tendsto (fun c : ℝ => D₂ c - C * (G₂ * c / 2 + J₂ / 4)) atTop (nhds 0))
    (hG : G₁ = G₂) : J₁ = J₂ := by
  have hsub := h₁.sub h₂
  have heq : (fun c : ℝ => D₁ c - C * (G₁ * c / 2 + J₁ / 4)
        - (D₂ c - C * (G₂ * c / 2 + J₂ / 4)))
      = fun _ : ℝ => C * (J₂ - J₁) / 4 := by
    funext c
    rw [← hG, hD c]
    ring
  rw [heq] at hsub
  have hsub' : Tendsto (fun _ : ℝ => C * (J₂ - J₁) / 4) atTop (nhds 0) := by
    simpa using hsub
  have hzero : C * (J₂ - J₁) / 4 = 0 :=
    tendsto_nhds_unique (f := fun _ : ℝ => C * (J₂ - J₁) / 4)
      tendsto_const_nhds hsub'
  have hne : C / 4 ≠ 0 := by positivity
  have : C / 4 * (J₂ - J₁) = 0 := by
    rw [← hzero]
    ring
  have hJ : J₂ - J₁ = 0 := (mul_eq_zero.mp this).resolve_left hne
  linarith

/-! ## 14. Прямое следствие доказанного `MainClaim`

После порта `MainClaim` (`GlobalUniqueness.mainclaim`) равенство модулей на
`Ω` и равенство всех их струй на `closure Ω` получаются напрямую из
`mainclaim`, гладкости `SmoothUpTo` и открытости `Ω`, без пакетного маршрута
разделов 11--13. -/

/-- Вспомогательный факт: если `f` гладкая на открытой окрестности `U`
замыкания открытого `Ω` и равна нулю на `Ω`, то все её итерированные
производные обращаются в нуль на `closure Ω` (в частности, все нормальные
производные на `frontier Ω`). -/
theorem iteratedFDeriv_eq_zero_of_eqOn_open {F : Type*}
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    {Ω U : Set X} (hΩo : IsOpen Ω) (hΩU : closure Ω ⊆ U) (hUo : IsOpen U) (k : ℕ)
    (f : X → F) (hf : ContDiffOn ℝ (⊤ : ℕ∞) f U) (h0 : ∀ x ∈ Ω, f x = 0) :
    ∀ x ∈ closure Ω, iteratedFDeriv ℝ k f x = 0 := by
  intro x hx
  have hxU : x ∈ U := hΩU hx
  rw [← show iteratedFDerivWithin ℝ k f U x = iteratedFDeriv ℝ k f x
        from iteratedFDerivWithin_of_isOpen k hUo hxU]
  have hcont : ContinuousOn (iteratedFDerivWithin ℝ k f U) (closure Ω) :=
    (hf.continuousOn_iteratedFDerivWithin (m := k) (by simp) hUo.uniqueDiffOn).mono hΩU
  refine Set.EqOn.of_subset_closure ?_ hcont continuous_const.continuousOn
    subset_closure (fun y hy => hy) hx
  intro y hy
  have hyU : y ∈ U := hΩU (subset_closure hy)
  rw [show iteratedFDerivWithin ℝ k f U y = iteratedFDeriv ℝ k f y
        from iteratedFDerivWithin_of_isOpen k hUo hyU]
  have hfy : f =ᶠ[𝓝 y] (fun _ => 0) := by
    filter_upwards [hΩo.mem_nhds hy] with z hz using h0 z hz
  exact ((hfy.iteratedFDeriv ℝ k).eq_of_nhds).trans (by simp)

/-- Прямое следствие `MainClaim`: для допустимых материалов `DN₁ = DN₂`
влечёт совпадение обоих модулей на `Ω`. -/
theorem boundary_moduli_unique_of_mainclaim (Ω : Set X) (hΩ : Domain Ω)
    (K₁ G₁ K₂ G₂ : X → ℝ) (h₁ : Admissible Ω K₁ G₁) (h₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂) :
    (∀ x ∈ Ω, K₁ x = K₂ x) ∧ (∀ x ∈ Ω, G₁ x = G₂ x) :=
  mainclaim Ω hΩ K₁ G₁ K₂ G₂ h₁ h₂ hDN

/-- Прямое следствие `MainClaim`: совпадение сдвигового модуля `G` на `Ω`
(без пакетного маршрута и без гипотез асимптотики `DN`). -/
theorem boundary_normal_deriv_G_unique_of_mainclaim (Ω : Set X) (hΩ : Domain Ω)
    (K₁ G₁ K₂ G₂ : X → ℝ) (h₁ : Admissible Ω K₁ G₁) (h₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂) : ∀ x ∈ Ω, G₁ x = G₂ x :=
  (boundary_moduli_unique_of_mainclaim Ω hΩ K₁ G₁ K₂ G₂ h₁ h₂ hDN).2

/-- Прямое следствие `MainClaim`: совпадение объёмного модуля `K` на `Ω`. -/
theorem boundary_normal_deriv_K_unique_of_mainclaim (Ω : Set X) (hΩ : Domain Ω)
    (K₁ G₁ K₂ G₂ : X → ℝ) (h₁ : Admissible Ω K₁ G₁) (h₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂) : ∀ x ∈ Ω, K₁ x = K₂ x :=
  (boundary_moduli_unique_of_mainclaim Ω hΩ K₁ G₁ K₂ G₂ h₁ h₂ hDN).1

/-- Равенство всех итерированных производных разностей модулей на `closure Ω`
для любого порядка `k` (значения при `k = 0`, первые при `k = 1` и вторые при
`k = 2` производные, включая нормальные на `frontier Ω`). -/
theorem iteratedFDeriv_sub_eq_zero_of_mainclaim (Ω : Set X) (hΩ : Domain Ω)
    (K₁ G₁ K₂ G₂ : X → ℝ) (h₁ : Admissible Ω K₁ G₁) (h₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂) (k : ℕ) :
    (∀ x ∈ closure Ω, iteratedFDeriv ℝ k (fun y => K₁ y - K₂ y) x = 0) ∧
    (∀ x ∈ closure Ω, iteratedFDeriv ℝ k (fun y => G₁ y - G₂ y) x = 0) := by
  obtain ⟨hK, hG⟩ := boundary_moduli_unique_of_mainclaim Ω hΩ K₁ G₁ K₂ G₂ h₁ h₂ hDN
  obtain ⟨U₁, hU₁o, hU₁c, hKU₁⟩ := h₁.1
  obtain ⟨V₁, hV₁o, hV₁c, hGV₁⟩ := h₁.2.1
  obtain ⟨U₂, hU₂o, hU₂c, hKU₂⟩ := h₂.1
  obtain ⟨V₂, hV₂o, hV₂c, hGV₂⟩ := h₂.2.1
  constructor
  · exact iteratedFDeriv_eq_zero_of_eqOn_open (U := U₁ ∩ U₂) hΩ.1
      (fun x hx => ⟨hU₁c hx, hU₂c hx⟩) (hU₁o.inter hU₂o) k
      (fun y => K₁ y - K₂ y)
      ((hKU₁.mono inter_subset_left).sub (hKU₂.mono inter_subset_right))
      (fun x hx => by rw [hK x hx]; ring)
  · exact iteratedFDeriv_eq_zero_of_eqOn_open (U := V₁ ∩ V₂) hΩ.1
      (fun x hx => ⟨hV₁c hx, hV₂c hx⟩) (hV₁o.inter hV₂o) k
      (fun y => G₁ y - G₂ y)
      ((hGV₁.mono inter_subset_left).sub (hGV₂.mono inter_subset_right))
      (fun x hx => by rw [hG x hx]; ring)

/-- Форма `EqOn` для итерированных производных внутри `Ω`: на открытом `Ω`
внутренние производные разностей модулей равны нулю для любого порядка `k`. -/
theorem iteratedFDerivWithin_sub_eq_zero_of_mainclaim (Ω : Set X) (hΩ : Domain Ω)
    (K₁ G₁ K₂ G₂ : X → ℝ) (h₁ : Admissible Ω K₁ G₁) (h₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂) (k : ℕ) :
    EqOn (iteratedFDerivWithin ℝ k (fun y => K₁ y - K₂ y) Ω) 0 Ω ∧
    EqOn (iteratedFDerivWithin ℝ k (fun y => G₁ y - G₂ y) Ω) 0 Ω := by
  obtain ⟨hK, hG⟩ := iteratedFDeriv_sub_eq_zero_of_mainclaim Ω hΩ K₁ G₁ K₂ G₂ h₁ h₂ hDN k
  constructor
  · intro x hx
    rw [show iteratedFDerivWithin ℝ k (fun y => K₁ y - K₂ y) Ω x
          = iteratedFDeriv ℝ k (fun y => K₁ y - K₂ y) x
        from iteratedFDerivWithin_of_isOpen k hΩ.1 hx]
    exact hK x (subset_closure hx)
  · intro x hx
    rw [show iteratedFDerivWithin ℝ k (fun y => G₁ y - G₂ y) Ω x
          = iteratedFDeriv ℝ k (fun y => G₁ y - G₂ y) x
        from iteratedFDerivWithin_of_isOpen k hΩ.1 hx]
    exact hG x (subset_closure hx)

/-- Нормальные струи разности модулей на `frontier Ω` равны нулю для любого
порядка `k` и любого направления `A`. -/
theorem normalJet_sub_eq_zero_of_mainclaim (Ω : Set X) (hΩ : Domain Ω)
    (K₁ G₁ K₂ G₂ : X → ℝ) (h₁ : Admissible Ω K₁ G₁) (h₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂) (A : X ≃L[ℝ] X) (k : ℕ) {x₀ : X}
    (hx₀ : x₀ ∈ frontier Ω) :
    normalJet A (fun y => K₁ y - K₂ y) x₀ k = 0 ∧
    normalJet A (fun y => G₁ y - G₂ y) x₀ k = 0 := by
  obtain ⟨hK, hG⟩ := iteratedFDeriv_sub_eq_zero_of_mainclaim Ω hΩ K₁ G₁ K₂ G₂ h₁ h₂ hDN k
  have hx₀' : x₀ ∈ closure Ω := frontier_subset_closure hx₀
  constructor
  · simp [normalJet, hK x₀ hx₀']
  · simp [normalJet, hG x₀ hx₀']

end

end Tev.L01.Continuum.Calderon
