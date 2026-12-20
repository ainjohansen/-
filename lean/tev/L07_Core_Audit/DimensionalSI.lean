import Mathlib
import tev.L06_Gravity_Cosmology.GravityCascade

/-!
# СЛОЙ L07: ТИПИЗИРОВАННАЯ СИСТЕМА РАЗМЕРНОСТЕЙ СИ (ЗАЩИТА ОТ ОШИБОК РАЗМЕРНОСТИ)
Вводит вектор степеней размерности СИ `DimVec = (M, L, T, I)` и фантомный тип `Qty (d : DimVec)`.
1. Любое сложение/вычитание разноразмерных величин, либо передача размерной величины
   в `cos`, `sin`, `exp`, `α^n` физически не компилируется в Lean 4.
2. Замыкает каскад СИ от материальных входов `(α, M_p, c, ħ, e, H₀)` через `α_G` и `G_N`:
   - импедансы `R_K`, `Z₀`, `μ₀`, `ε₀` и тождество `α = Z₀ / (2 R_K) = e² / (4πε₀ħc)`;
   - разведение `μ_str` `[M L⁻¹]` и `ρ₀` `[M L⁻³]` (исключение D1-ошибки на уровне типов);
   - восстановление скорости света `√(G₀ / ρ₀) = c` в типе `Qty dimSpeed`;
   - изоморфизм плотностей энергии МакКуллага — Уиттекера в типе `Qty dimPressure`;
   - электрослабый масштаб `E_EW`, классический радиус электрона и вириал Кулона `1/2 m_e c²`;
   - космологический радиус Хаббла `R_H`, ускорение MOND `a₀` и ИК-массу фотона `m_γ`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L07.DimensionalSI

noncomputable section

open Tev.L06.GravityCascade

-- ============================================================================
-- 1. Базис векторов размерности СИ [M, L, T, I] и алгебра Qty d
-- ============================================================================

/-- Показатели степеней основных единиц СИ: масса (M), длина (L), время (T), сила тока (I) -/
structure DimVec where
  m : ℤ
  l : ℤ
  t : ℤ
  i : ℤ
  deriving DecidableEq, Repr

instance : Zero DimVec := ⟨⟨0, 0, 0, 0⟩⟩
instance : Add DimVec := ⟨fun a b => ⟨a.m + b.m, a.l + b.l, a.t + b.t, a.i + b.i⟩⟩
instance : Sub DimVec := ⟨fun a b => ⟨a.m - b.m, a.l - b.l, a.t - b.t, a.i - b.i⟩⟩
instance : Neg DimVec := ⟨fun a => ⟨-a.m, -a.l, -a.t, -a.i⟩⟩

def dimless : DimVec := ⟨0, 0, 0, 0⟩
def dimMass : DimVec := ⟨1, 0, 0, 0⟩
def dimLength : DimVec := ⟨0, 1, 0, 0⟩
def dimTime : DimVec := ⟨0, 0, 1, 0⟩
def dimCurrent : DimVec := ⟨0, 0, 0, 1⟩
def dimSpeed : DimVec := ⟨0, 1, -1, 0⟩
def dimAccel : DimVec := ⟨0, 1, -2, 0⟩
def dimFreq : DimVec := ⟨0, 0, -1, 0⟩
def dimForce : DimVec := ⟨1, 1, -2, 0⟩
def dimEnergy : DimVec := ⟨1, 2, -2, 0⟩
def dimAction : DimVec := ⟨1, 2, -1, 0⟩
def dimPressure : DimVec := ⟨1, -1, -2, 0⟩
def dimDensity : DimVec := ⟨1, -3, 0, 0⟩
def dimLinearDensity : DimVec := ⟨1, -1, 0, 0⟩
def dimCharge : DimVec := ⟨0, 0, 1, 1⟩
def dimGNewton : DimVec := ⟨-1, 3, -2, 0⟩
def dimOhms : DimVec := ⟨1, 2, -3, -2⟩
def dimMu0 : DimVec := ⟨1, 1, -2, -2⟩
def dimEps0 : DimVec := ⟨-1, -3, 4, 2⟩
def dimEField : DimVec := ⟨1, 1, -3, -1⟩
def dimBField : DimVec := ⟨1, 0, -2, -1⟩

/-- Линейная плотность натяжения струны [M L⁻¹] и объёмная плотность [M L⁻³] различны как типы -/
theorem D1_linear_vs_volume_density_distinct : dimLinearDensity ≠ dimDensity := by
  decide

/-- Вещественная физическая величина с фантомной размерностью СИ `d` -/
@[ext]
structure Qty (d : DimVec) where
  val : ℝ

namespace Qty

def ofReal (x : ℝ) : Qty dimless := ⟨x⟩
def add {d : DimVec} (x y : Qty d) : Qty d := ⟨x.val + y.val⟩
def sub {d : DimVec} (x y : Qty d) : Qty d := ⟨x.val - y.val⟩
def neg {d : DimVec} (x : Qty d) : Qty d := ⟨-x.val⟩
def scale {d : DimVec} (c : ℝ) (x : Qty d) : Qty d := ⟨c * x.val⟩
def mul {d₁ d₂ : DimVec} (x : Qty d₁) (y : Qty d₂) : Qty (d₁ + d₂) := ⟨x.val * y.val⟩
def div {d₁ d₂ : DimVec} (x : Qty d₁) (y : Qty d₂) : Qty (d₁ - d₂) := ⟨x.val / y.val⟩
def inv {d : DimVec} (x : Qty d) : Qty (-d) := ⟨x.val⁻¹⟩
def sq {d : DimVec} (x : Qty d) : Qty (d + d) := ⟨x.val ^ 2⟩
def sqrt {d : DimVec} (x : Qty (d + d)) : Qty d := ⟨Real.sqrt x.val⟩

def cast {d₁ d₂ : DimVec} (x : Qty d₁) (h : d₁ = d₂ := by decide) : Qty d₂ := h ▸ x

instance (d : DimVec) : Add (Qty d) := ⟨Qty.add⟩
instance (d : DimVec) : Sub (Qty d) := ⟨Qty.sub⟩
instance (d : DimVec) : Neg (Qty d) := ⟨Qty.neg⟩
instance (d : DimVec) : SMul ℝ (Qty d) := ⟨Qty.scale⟩
instance (d₁ d₂ : DimVec) : HMul (Qty d₁) (Qty d₂) (Qty (d₁ + d₂)) := ⟨Qty.mul⟩
instance (d₁ d₂ : DimVec) : HDiv (Qty d₁) (Qty d₂) (Qty (d₁ - d₂)) := ⟨Qty.div⟩

@[simp] theorem ofReal_val (x : ℝ) : (ofReal x).val = x := rfl
@[simp] theorem add_val {d : DimVec} (x y : Qty d) : (x + y).val = x.val + y.val := rfl
@[simp] theorem sub_val {d : DimVec} (x y : Qty d) : (x - y).val = x.val - y.val := rfl
@[simp] theorem neg_val {d : DimVec} (x : Qty d) : (-x).val = -x.val := rfl
@[simp] theorem scale_val {d : DimVec} (c : ℝ) (x : Qty d) : (c • x).val = c * x.val := rfl
@[simp] theorem mul_val {d₁ d₂ : DimVec} (x : Qty d₁) (y : Qty d₂) :
    (x * y).val = x.val * y.val := rfl
@[simp] theorem div_val {d₁ d₂ : DimVec} (x : Qty d₁) (y : Qty d₂) :
    (x / y).val = x.val / y.val := rfl
@[simp] theorem inv_val {d : DimVec} (x : Qty d) : x.inv.val = x.val⁻¹ := rfl
@[simp] theorem sq_val {d : DimVec} (x : Qty d) : x.sq.val = x.val ^ 2 := rfl
@[simp] theorem sqrt_val {d : DimVec} (x : Qty (d + d)) : x.sqrt.val = Real.sqrt x.val := rfl
@[simp] theorem cast_val {d₁ d₂ : DimVec} (x : Qty d₁) (h : d₁ = d₂) :
    (x.cast h).val = x.val := by
  subst h; rfl

/-- Трансцендентные функции и произвольные степени разрешены ТОЛЬКО для безразмерных величин -/
def cosDimless (θ : Qty dimless) : Qty dimless := ⟨Real.cos θ.val⟩
def sinDimless (θ : Qty dimless) : Qty dimless := ⟨Real.sin θ.val⟩
def expDimless (x : Qty dimless) : Qty dimless := ⟨Real.exp x.val⟩
def powDimless (x : Qty dimless) (n : ℕ) : Qty dimless := ⟨x.val ^ n⟩

end Qty

-- ============================================================================
-- 2. Метрологическая структура входов СИ и вывод макропараметров матрицы
-- ============================================================================

structure SIAnchors where
  α : Qty dimless
  M_p : Qty dimMass
  c : Qty dimSpeed
  hbar : Qty dimAction
  e_ch : Qty dimCharge
  H₀ : Qty dimFreq
  hα_pos : 0 < α.val
  hα_small : α.val < 1 / 100
  hMp : 0 < M_p.val
  hc : 0 < c.val
  hhbar : 0 < hbar.val
  he : 0 < e_ch.val
  hH0 : 0 < H₀.val

section DerivedSI

variable (anc : SIAnchors)

/-- Комптоновская длина волны протона λ_p = ħ / (M_p c) : [L] -/
def lambda_p : Qty dimLength := (anc.hbar / (anc.M_p * anc.c)).cast

/-- Постоянная фон Клитцинга R_K = 2π ħ / e² : [Ω] -/
def R_K : Qty dimOhms := (((2 * Real.pi) • anc.hbar) / (anc.e_ch * anc.e_ch)).cast

/-- Волновой импеданс вакуума Z₀ = 2 α R_K : [Ω] -/
def Z_0 : Qty dimOhms := ((2 : ℝ) • (anc.α * R_K anc)).cast

/-- Магнитная постоянная μ₀ = Z₀ / c : [N/A²] -/
def mu_0 : Qty dimMu0 := (Z_0 anc / anc.c).cast

/-- Электрическая постоянная ε₀ = (μ₀ c²)⁻¹ : [F/m] -/
def eps_0 : Qty dimEps0 := (mu_0 anc * anc.c * anc.c).inv.cast

/-- Безразмерная гравитационная связь α_G из 18-ступенчатого каскада -/
def alpha_G : Qty dimless := ⟨alphaG_refined anc.α.val⟩

/-- Предсказанная константа тяготения Ньютона G_N = α_G ħ c / M_p² : [L³ M⁻¹ T⁻²] -/
def G_N : Qty dimGNewton := (alpha_G anc * (anc.hbar * anc.c / (anc.M_p * anc.M_p))).cast

/-- Линейная плотность натяжения вихревой нити вакуума μ_str = c² / (π G_N) : [M L⁻¹] -/
def mu_str : Qty dimLinearDensity := (anc.c * anc.c / (Real.pi • G_N anc)).cast

/-- Фундаментальное натяжение вихревой нити T₀ = μ_str c² : [M L T⁻²] = [Н] -/
def T_0 : Qty dimForce := (mu_str anc * (anc.c * anc.c)).cast

/-- Объёмная плотность упругой матрицы ρ₀ = μ_str / λ_p² : [M L⁻³] -/
def rho_0 : Qty dimDensity := (mu_str anc / (lambda_p anc * lambda_p anc)).cast

/-- Модуль упругого сдвига матрицы G₀ = ρ₀ c² : [M L⁻¹ T⁻²] = [Па] -/
def G_0 : Qty dimPressure := (rho_0 anc * (anc.c * anc.c)).cast

/-- Предел пластической текучести Мизеса σ_yield = α G₀ : [Па] -/
def sigma_yield : Qty dimPressure := (anc.α * G_0 anc).cast

/-- Предельная плотность упругой энергии E_max = (1/2) α² G₀ : [Дж/м³ = Па] -/
def E_max_density : Qty dimPressure := ((1 / 2 : ℝ) • (anc.α * anc.α * G_0 anc)).cast

/-- Электрослабый масштаб пластического срыва E_EW = M_p c² / α : [Дж] -/
def E_EW : Qty dimEnergy := ((anc.M_p * (anc.c * anc.c)) / anc.α).cast

/-- Реляционная частота эталонного резонатора протона ω_p = M_p c² / ħ : [T⁻¹] -/
def omega_p : Qty dimFreq := ((anc.M_p * (anc.c * anc.c)) / anc.hbar).cast

/-- Радиус Хаббла R_H = c / H₀ : [L] -/
def R_H : Qty dimLength := (anc.c / anc.H₀).cast

/-- Ускорение Милгрома MOND a₀ = c H₀ / (2π) : [L T⁻²] -/
def a_0 : Qty dimAccel := ((1 / (2 * Real.pi)) • (anc.c * anc.H₀)).cast

/-- Инфракрасная масса покоя фотона m_γ = ħ H₀ / c² : [M] -/
def m_gamma_IR : Qty dimMass := ((anc.hbar * anc.H₀) / (anc.c * anc.c)).cast

-- ============================================================================
-- 3. Размерно-типизированные теоремы самосогласованности в СИ
-- ============================================================================

theorem alpha_G_pos_si : 0 < (alpha_G anc).val := by
  dsimp [alpha_G]
  have hpi : (3 : ℝ) < Real.pi := Real.pi_gt_three
  have hx : anc.α.val / Real.pi < 1 / 300 := by
    have h1 : anc.α.val / Real.pi < anc.α.val / 3 :=
      div_lt_div_of_pos_left anc.hα_pos (by norm_num) hpi
    linarith [anc.hα_small]
  exact alphaG_refined_positive anc.α.val anc.hα_pos (by linarith)

theorem G_N_pos_si : 0 < (G_N anc).val := by
  dsimp [G_N]; simp only [Qty.cast_val, Qty.mul_val, Qty.div_val]
  have haG := alpha_G_pos_si anc
  have hMp := anc.hMp; have hhb := anc.hhbar; have hc := anc.hc
  positivity

theorem rho_0_pos_si : 0 < (rho_0 anc).val := by
  dsimp [rho_0, mu_str, lambda_p]
  simp only [Qty.cast_val, Qty.div_val, Qty.mul_val, Qty.scale_val]
  have hG := G_N_pos_si anc
  have hpi := Real.pi_pos
  have hMp := anc.hMp; have hhb := anc.hhbar; have hc := anc.hc
  positivity

theorem G_0_pos_si : 0 < (G_0 anc).val := by
  dsimp [G_0]; simp only [Qty.cast_val, Qty.mul_val]
  exact mul_pos (rho_0_pos_si anc) (mul_pos anc.hc anc.hc)

/-- ТЕОРЕМА 1: Тождество волновых импедансов в СИ:
    ε₀ μ₀ c² = 1 и α = Z₀ / (2 R_K) = e² / (4πε₀ ħ c) -/
theorem alpha_impedance_si_identity :
    ((eps_0 anc * mu_0 anc * (anc.c * anc.c)).cast (d₂ := dimless)).val = 1 ∧
    ((Z_0 anc / ((2 : ℝ) • R_K anc)).cast (d₂ := dimless)).val = anc.α.val ∧
    (((anc.e_ch * anc.e_ch) /
      ((4 * Real.pi) • (eps_0 anc * anc.hbar * anc.c))).cast (d₂ := dimless)).val = anc.α.val := by
  have hc : anc.c.val ≠ 0 := ne_of_gt anc.hc
  have he : anc.e_ch.val ≠ 0 := ne_of_gt anc.he
  have hhb : anc.hbar.val ≠ 0 := ne_of_gt anc.hhbar
  have hα : anc.α.val ≠ 0 := ne_of_gt anc.hα_pos
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  have hRK_ne : (R_K anc).val ≠ 0 := by
    dsimp [R_K]; simp only [Qty.cast_val, Qty.div_val, Qty.scale_val, Qty.mul_val]
    exact div_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num) hpi) hhb) (mul_ne_zero he he)
  have hZ0_ne : (Z_0 anc).val ≠ 0 := by
    dsimp [Z_0]; simp only [Qty.cast_val, Qty.scale_val, Qty.mul_val]
    exact mul_ne_zero (by norm_num) (mul_ne_zero hα hRK_ne)
  have hmu_ne : (mu_0 anc).val ≠ 0 := by
    dsimp [mu_0]; simp only [Qty.cast_val, Qty.div_val]
    exact div_ne_zero hZ0_ne hc
  refine ⟨?_, ?_, ?_⟩
  · dsimp [eps_0]; simp only [Qty.cast_val, Qty.mul_val, Qty.inv_val]
    have h_ne : (mu_0 anc).val * anc.c.val * anc.c.val ≠ 0 :=
      mul_ne_zero (mul_ne_zero hmu_ne hc) hc
    field_simp [h_ne]
  · dsimp [Z_0]; simp only [Qty.cast_val, Qty.div_val, Qty.scale_val, Qty.mul_val]
    field_simp [hRK_ne]
  · dsimp [eps_0, mu_0, Z_0, R_K]
    simp only [Qty.cast_val, Qty.div_val, Qty.scale_val, Qty.mul_val, Qty.inv_val]
    field_simp [hc, he, hhb, hα, hpi]; norm_num

/-- ТЕОРЕМА 2: Восстановление скорости сдвиговых волн √(G₀ / ρ₀) = c в типе `Qty dimSpeed` -/
theorem shear_wave_speed_recovers_c_si :
    ((G_0 anc / rho_0 anc).cast (d₂ := dimSpeed + dimSpeed)).sqrt = anc.c := by
  ext
  dsimp [G_0]
  simp only [Qty.cast_val, Qty.div_val, Qty.mul_val]
  have hρ_ne : (rho_0 anc).val ≠ 0 := ne_of_gt (rho_0_pos_si anc)
  have h_eq : (rho_0 anc).val * (anc.c.val * anc.c.val) / (rho_0 anc).val = anc.c.val ^ 2 := by
    field_simp [hρ_ne]
  rw [h_eq, Real.sqrt_sq (le_of_lt anc.hc)]

/-- ТЕОРЕМА 3: Согласованность G_N = c² / (π ρ₀ λ_p²) в СИ -/
theorem newton_G_from_rho0_lambdap_si :
    (((anc.c * anc.c) / (Real.pi • (rho_0 anc * (lambda_p anc * lambda_p anc)))).cast
      (d₂ := dimGNewton)) = G_N anc := by
  ext
  dsimp [rho_0, mu_str]
  simp only [Qty.cast_val, Qty.div_val, Qty.mul_val, Qty.scale_val]
  have hlam_ne : (lambda_p anc).val ≠ 0 := by
    dsimp [lambda_p]; simp only [Qty.cast_val, Qty.div_val, Qty.mul_val]
    exact div_ne_zero (ne_of_gt anc.hhbar) (mul_ne_zero (ne_of_gt anc.hMp) (ne_of_gt anc.hc))
  have hc_ne : anc.c.val ≠ 0 := ne_of_gt anc.hc
  have hG_ne : (G_N anc).val ≠ 0 := ne_of_gt (G_N_pos_si anc)
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp [hlam_ne, hc_ne, hG_ne, hpi]

/-- ТЕОРЕМА 4: Идентичность реляционной частоты ω_p = c / λ_p в типе `Qty dimFreq` -/
theorem compton_frequency_si_identity :
    ((anc.c / lambda_p anc).cast (d₂ := dimFreq)) = omega_p anc := by
  ext
  dsimp [lambda_p, omega_p]
  simp only [Qty.cast_val, Qty.div_val, Qty.mul_val]
  have hc : anc.c.val ≠ 0 := ne_of_gt anc.hc
  have hMp : anc.M_p.val ≠ 0 := ne_of_gt anc.hMp
  have hhb : anc.hbar.val ≠ 0 := ne_of_gt anc.hhbar
  field_simp [hc, hMp, hhb]

/-- ТЕОРЕМА 5: Классический радиус электрона и вириал Лауэ 50/50 для кулоновского хвоста в СИ:
    при r_e = α · ħ/(m_e c) энергия электростатического поля (e² / (8πε₀ r_e)) равна (1/2) m_e c² -/
theorem coulomb_tail_half_rest_energy_si (m_e : Qty dimMass) (hme : 0 < m_e.val) :
    let R_e : Qty dimLength := (anc.hbar / (m_e * anc.c)).cast
    let r_e : Qty dimLength := (anc.α * R_e).cast
    let U_coul : Qty dimEnergy :=
      ((anc.e_ch * anc.e_ch) / ((8 * Real.pi) • (eps_0 anc * r_e))).cast
    U_coul = ((1 / 2 : ℝ) • (m_e * (anc.c * anc.c))).cast := by
  intro R_e r_e U_coul
  ext
  dsimp [U_coul, r_e, R_e, eps_0, mu_0, Z_0, R_K]
  simp only [Qty.cast_val, Qty.div_val, Qty.mul_val, Qty.scale_val, Qty.inv_val]
  have hc : anc.c.val ≠ 0 := ne_of_gt anc.hc
  have he : anc.e_ch.val ≠ 0 := ne_of_gt anc.he
  have hhb : anc.hbar.val ≠ 0 := ne_of_gt anc.hhbar
  have hα : anc.α.val ≠ 0 := ne_of_gt anc.hα_pos
  have hm : m_e.val ≠ 0 := ne_of_gt hme
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp [hc, he, hhb, hα, hm, hpi]
  ring

/-- ТЕОРЕМА 6: Изоморфизм плотностей энергии МакКуллага — Уиттекера в СИ (в типе `Qty dimPressure`):
    (1/2) ρ₀ u_dot² + (1/2) G₀ (curl u)² = (1/2) ε₀ E² + (1/2) (B² / μ₀) -/
theorem maccullagh_whittaker_si_identity
    (u_dot : Qty dimSpeed) (curl_u : Qty dimless) :
    let k_em : Qty dimBField := ((mu_0 anc * G_0 anc).cast (d₂ := dimBField + dimBField)).sqrt
    let E_em : Qty dimEField := (-(k_em * u_dot)).cast
    let B_em : Qty dimBField := (k_em * curl_u).cast
    let E_elast : Qty dimPressure :=
      ((1 / 2 : ℝ) • (rho_0 anc * u_dot.sq)).cast +
      ((1 / 2 : ℝ) • (G_0 anc * curl_u.sq)).cast
    let E_maxwell : Qty dimPressure :=
      ((1 / 2 : ℝ) • (eps_0 anc * E_em.sq)).cast +
      ((1 / 2 : ℝ) • (B_em.sq / mu_0 anc)).cast
    E_elast = E_maxwell := by
  intro k_em E_em B_em E_elast E_maxwell
  ext
  dsimp [E_elast, E_maxwell, E_em, B_em, k_em]
  simp only [Qty.scale_val, Qty.cast_val, Qty.mul_val, Qty.div_val,
    Qty.sq_val, Qty.neg_val, Qty.sqrt_val]
  have h_mu_pos : 0 < (mu_0 anc).val := by
    dsimp [mu_0, Z_0, R_K]
    simp only [Qty.cast_val, Qty.div_val, Qty.scale_val, Qty.mul_val]
    have hpi := Real.pi_pos
    have hα := anc.hα_pos; have hhb := anc.hhbar; have he := anc.he; have hc := anc.hc
    positivity
  have h_muG : (Real.sqrt ((mu_0 anc).val * (G_0 anc).val)) ^ 2 =
      (mu_0 anc).val * (G_0 anc).val :=
    Real.sq_sqrt (le_of_lt (mul_pos h_mu_pos (G_0_pos_si anc)))
  have h_eps_mu_c : (eps_0 anc).val * (mu_0 anc).val * anc.c.val ^ 2 = 1 := by
    have h1 := (alpha_impedance_si_identity anc).1
    simp only [Qty.cast_val, Qty.mul_val] at h1
    linarith
  have h_G0 : (G_0 anc).val = (rho_0 anc).val * anc.c.val ^ 2 := by
    dsimp [G_0]; simp only [Qty.cast_val, Qty.mul_val]; ring
  have h_mu_ne : (mu_0 anc).val ≠ 0 := ne_of_gt h_mu_pos
  have hc_ne : anc.c.val ≠ 0 := ne_of_gt anc.hc
  have h_eps_G : (eps_0 anc).val * (mu_0 anc).val * (G_0 anc).val = (rho_0 anc).val := by
    calc (eps_0 anc).val * (mu_0 anc).val * (G_0 anc).val
        = (eps_0 anc).val * (mu_0 anc).val * ((rho_0 anc).val * anc.c.val ^ 2) := by rw [h_G0]
      _ = ((eps_0 anc).val * (mu_0 anc).val * anc.c.val ^ 2) * (rho_0 anc).val := by ring
      _ = 1 * (rho_0 anc).val := by rw [h_eps_mu_c]
      _ = (rho_0 anc).val := one_mul _
  calc (1 / 2 : ℝ) * ((rho_0 anc).val * u_dot.val ^ 2) +
       (1 / 2 : ℝ) * ((G_0 anc).val * curl_u.val ^ 2)
      = (1 / 2 : ℝ) * ((eps_0 anc).val * (mu_0 anc).val * (G_0 anc).val) * u_dot.val ^ 2 +
        (1 / 2 : ℝ) * ((mu_0 anc).val * (G_0 anc).val * curl_u.val ^ 2 / (mu_0 anc).val) := by
          rw [h_eps_G]; field_simp [h_mu_ne]
    _ = (1 / 2 : ℝ) * ((eps_0 anc).val * (-(Real.sqrt ((mu_0 anc).val * (G_0 anc).val) * u_dot.val)) ^ 2) +
        (1 / 2 : ℝ) * ((Real.sqrt ((mu_0 anc).val * (G_0 anc).val) * curl_u.val) ^ 2 / (mu_0 anc).val) := by
          rw [neg_sq, mul_pow, mul_pow, h_muG]; ring

/-- ТЕОРЕМА 7: Комптоновская длина ИК-массы фотона равна радиусу Хаббла R_H в типе `Qty dimLength` -/
theorem photon_ir_compton_equals_hubble_si :
    ((anc.hbar / (m_gamma_IR anc * anc.c)).cast (d₂ := dimLength)) = R_H anc := by
  ext
  dsimp [m_gamma_IR, R_H]
  simp only [Qty.cast_val, Qty.div_val, Qty.mul_val]
  have hhb : anc.hbar.val ≠ 0 := ne_of_gt anc.hhbar
  have hH : anc.H₀.val ≠ 0 := ne_of_gt anc.hH0
  have hc : anc.c.val ≠ 0 := ne_of_gt anc.hc
  field_simp [hhb, hH, hc]

/-- ТЕОРЕМА 8: Эквивалентная длина вакуумной струны и радиус Шварцшильда в типе `Qty dimLength`:
    L_str(M) = M / μ_str = (π / 2) · r_s(M) -/
theorem string_length_is_pi_half_schwarzschild_si (M : Qty dimMass) :
    let r_s : Qty dimLength := ((2 : ℝ) • ((G_N anc * M) / (anc.c * anc.c))).cast
    let L_str : Qty dimLength := (M / mu_str anc).cast
    L_str = (Real.pi / 2) • r_s := by
  intro r_s L_str
  ext
  dsimp [L_str, r_s, mu_str]
  simp only [Qty.cast_val, Qty.scale_val, Qty.div_val, Qty.mul_val]
  have hc_ne : anc.c.val ≠ 0 := ne_of_gt anc.hc
  have hG_ne : (G_N anc).val ≠ 0 := ne_of_gt (G_N_pos_si anc)
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp [hc_ne, hG_ne, hpi]

end DerivedSI

end

end Tev.L07.DimensionalSI
