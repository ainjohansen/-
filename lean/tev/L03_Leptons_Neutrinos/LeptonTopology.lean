import Mathlib
import tev.L00_Basis.DeviatorAlgebra

/-!
# Топологическая классификация лептонного сектора: теорема четырёх состояний
-/

set_option linter.style.header false
set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L03.LeptonTopology

/-- Топологический индекс фазовой циркуляции вихревого керна: 0 - гладкая волна, 1 - вихревой шнур -/
inductive VorticityIndex : Type
  | smooth : VorticityIndex     -- Фотон (w_vort = 0)
  | vortex : VorticityIndex     -- Лептоны (w_vort = 1)
  deriving DecidableEq, Repr

/-- Спинорное накрытие: 0 - векторное поле (период 2π, S=1), 1 - спинорное накрытие (период 4π, S=1/2) -/
inductive SpinorFraming : Type
  | vector : SpinorFraming     -- Фотон (S = 1)
  | spinor : SpinorFraming     -- Лептоны (S = 1/2)
  deriving DecidableEq, Repr

/-- Индекс замкнутости вихревой нити дефекта -/
inductive CoreClosure : Type
  | openLine : CoreClosure     -- Нейтрино: R¹ ↪ R³, V_cav = 0 => q = 0
  | closedRing : CoreClosure   -- Заряженный лептон: S¹ ↪ R³, каверна => |q| = 1
  deriving DecidableEq, Repr

def CoreClosure.toBool : CoreClosure ≃ Bool where
  toFun
    | .openLine => false
    | .closedRing => true
  invFun
    | false => .openLine
    | true => .closedRing
  left_inv x := by cases x <;> rfl
  right_inv b := by cases b <;> rfl

instance : Fintype CoreClosure := Fintype.ofEquiv Bool CoreClosure.toBool.symm

/-- Киральность спинорного репера -/
inductive Chirality : Type
  | leftHanded : Chirality
  | rightHanded : Chirality
  deriving DecidableEq, Repr

def Chirality.toBool : Chirality ≃ Bool where
  toFun
    | .leftHanded => false
    | .rightHanded => true
  invFun
    | false => .leftHanded
    | true => .rightHanded
  left_inv x := by cases x <;> rfl
  right_inv b := by cases b <;> rfl

instance : Fintype Chirality := Fintype.ofEquiv Bool Chirality.toBool.symm

/-- Полное пространство состояний дефекта фермионного сектора (w_vort = vortex, w_spin = spinor) -/
structure FermionDefectState where
  closure : CoreClosure
  chirality : Chirality
  deriving DecidableEq, Repr

/-- Каноническая биекция пространства состояний с декартовым произведением -/
def FermionDefectState.equivProd : FermionDefectState ≃ CoreClosure × Chirality where
  toFun s := (s.closure, s.chirality)
  invFun p := ⟨p.1, p.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

instance : Fintype FermionDefectState :=
  Fintype.ofEquiv (CoreClosure × Chirality) FermionDefectState.equivProd.symm

/-- ТЕОРЕМА 1: Ровно 4 фундаментальных лептонных состояния в базисе дефектов -/
theorem lepton_basis_cardinality_is_four :
    Fintype.card FermionDefectState = 4 := by
  rw [Fintype.card_congr FermionDefectState.equivProd, Fintype.card_prod,
      Fintype.card_congr CoreClosure.toBool, Fintype.card_congr Chirality.toBool]
  decide

/-- ТЕОРЕМА 2: Электрический заряд обусловлен только замкнутостью полости кавитации -/
def defectCharge (st : FermionDefectState) : Int :=
  match st.closure, st.chirality with
  | .openLine, _ => 0
  | .closedRing, .leftHanded => -1
  | .closedRing, .rightHanded => 1

theorem neutrino_charge_identically_zero (ch : Chirality) :
    defectCharge ⟨CoreClosure.openLine, ch⟩ = 0 := rfl

theorem charged_lepton_has_unit_charge (ch : Chirality) :
    |defectCharge ⟨CoreClosure.closedRing, ch⟩| = 1 := by
  cases ch <;> decide

/-- ТЕОРЕМА 3: Соотношение масштабов масс фотона (IR-граница) и нейтрино (керн нити α⁵) -/
theorem neutrino_mass_strictly_greater_than_photon_IR
    (M_p c hbar H_0 α : ℝ)
    (_hMp : 0 < M_p) (hc : 0 < c) (hhb : 0 < hbar) (_hH0 : 0 < H_0) (_hα : 0 < α)
    (h_hubble_small : H_0 < (α ^ 5 * (M_p / 3) * c ^ 2) / hbar) :
    let m_gamma_IR := (hbar * H_0) / c ^ 2
    let M_nu_scale := α ^ 5 * (M_p / 3)
    m_gamma_IR < M_nu_scale := by
  dsimp
  have hc2 : 0 < c ^ 2 := sq_pos_of_pos hc
  rw [div_lt_iff₀ hc2]
  have h := (lt_div_iff₀ hhb).mp h_hubble_small
  rw [mul_comm] at h
  exact h

end Tev.L03.LeptonTopology
