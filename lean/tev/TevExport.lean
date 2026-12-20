import Lean

open Lean

namespace TevExport

-- ============================================================================
-- 1. Фильтры имён и однопроходный мемоизированный DFS по аксиомам
-- ============================================================================

def isTevModule (m : Name) : Bool :=
  m == `tev || m.getRoot == `tev

def getModuleName (env : Environment) (n : Name) : Name :=
  match env.getModuleIdxFor? n with
  | some idx => env.header.moduleNames[idx.toNat]?.getD .anonymous
  | none => .anonymous

def isHelperOrCompilerName (n : Name) : Bool :=
  let s := n.toString
  isPrivateName n ||
  (s.splitOn "._").length > 1 ||
  (s.splitOn ".match_").length > 1 ||
  (s.splitOn ".eq_").length > 1 ||
  (s.splitOn ".proof_").length > 1 ||
  s.endsWith ".rec" ||
  s.endsWith ".recOn" ||
  s.endsWith ".casesOn" ||
  s.endsWith ".noConfusion" ||
  s.endsWith ".noConfusionType" ||
  s.endsWith ".below" ||
  s.endsWith ".sizeOf_spec"

/-- Битовая маска аксиом:
    1 = propext, 2 = Classical.choice, 4 = Quot.sound, 8 = sorryAx, 16 = прочие/пользовательские -/
def axiomBit (n : Name) : UInt8 :=
  if n == `propext then 1
  else if n == `Classical.choice then 2
  else if n == `Quot.sound then 4
  else if n == `sorryAx then 8
  else 16

def maskToAxiomNames (mask : UInt8) : Array String := Id.run do
  let mut res : Array String := #[]
  if (mask &&& 1) != 0 then res := res.push "propext"
  if (mask &&& 2) != 0 then res := res.push "Classical.choice"
  if (mask &&& 4) != 0 then res := res.push "Quot.sound"
  if (mask &&& 8) != 0 then res := res.push "sorryAx"
  if (mask &&& 16) != 0 then res := res.push "<nonstandard>"
  return res

structure AxState where
  cache : Std.HashMap Name UInt8 := {}
  visiting : NameSet := {}
  extras : NameSet := {}

/-- Однопроходный мемоизированный DFS с защитой от циклов (`visiting`) и ромбов (`cache`) -/
partial def dfsAxiom (env : Environment) (n : Name) : StateM AxState UInt8 := do
  let st ← get
  if let some m := st.cache.get? n then
    return m
  if st.visiting.contains n then
    return 0
  match env.find? n with
  | none =>
      modify fun s => { s with cache := s.cache.insert n 0 }
      return 0
  | some (.axiomInfo _) =>
      let bit := axiomBit n
      modify fun s => {
        s with
        cache := s.cache.insert n bit
        extras := if bit == 16 then s.extras.insert n else s.extras
      }
      return bit
  | some ci =>
      modify fun s => { s with visiting := s.visiting.insert n }
      let mut mask : UInt8 := 0
      for dep in ci.type.getUsedConstants do
        mask := mask ||| (← dfsAxiom env dep)
      if let some v := ci.value? then
        for dep in v.getUsedConstants do
          mask := mask ||| (← dfsAxiom env dep)
      modify fun s => {
        s with
        visiting := s.visiting.erase n
        cache := s.cache.insert n mask
      }
      return mask

-- ============================================================================
-- 2. Быстрое извлечение рациональных дробей p/q без обхода тайпклассов
-- ============================================================================

def normRat (p : Int) (q : Nat) : Option (Int × Nat) :=
  if q == 0 then none
  else
    let g := Nat.gcd p.natAbs q
    some (p / Int.ofNat g, q / g)

def addRat (a b : Int × Nat) : Option (Int × Nat) :=
  normRat (a.1 * Int.ofNat b.2 + b.1 * Int.ofNat a.2) (a.2 * b.2)

def subRat (a b : Int × Nat) : Option (Int × Nat) :=
  normRat (a.1 * Int.ofNat b.2 - b.1 * Int.ofNat a.2) (a.2 * b.2)

def mulRat (a b : Int × Nat) : Option (Int × Nat) :=
  normRat (a.1 * b.1) (a.2 * b.2)

def divRat (a b : Int × Nat) : Option (Int × Nat) :=
  if b.1 == 0 then none
  else if b.1 < 0 then normRat (-a.1 * Int.ofNat b.2) (a.2 * b.1.natAbs)
  else normRat (a.1 * Int.ofNat b.2) (a.2 * b.1.natAbs)

def powRat (a : Int × Nat) (k : Nat) : Option (Int × Nat) :=
  if k > 18 then none
  else normRat (a.1 ^ k) (a.2 ^ k)

def evalConstRat? (fuel : Nat) (e : Expr) : Option (Int × Nat) :=
  match fuel with
  | 0 => none
  | fuel + 1 =>
      match e with
      | .lit (.natVal n) => some (Int.ofNat n, 1)
      | .mdata _ inner => evalConstRat? fuel inner
      | _ =>
          let fn := e.getAppFn
          let args := e.getAppArgs
          match fn with
          | .const fnName _ =>
              if fnName == ``OfNat.ofNat && args.size >= 2 then
                evalConstRat? fuel args[1]!
              else if fnName == `Int.ofNat && args.size >= 1 then
                evalConstRat? fuel args.back!
              else if fnName == `Int.negSucc && args.size >= 1 then
                match evalConstRat? fuel args.back! with
                | some (p, 1) => some (-(p + 1), 1)
                | _ => none
              else if (fnName == `Nat.cast || fnName == `Int.cast ||
                       fnName == `Rat.cast || fnName == `RatCast.ratCast) && args.size >= 1 then
                evalConstRat? fuel args.back!
              else if (fnName == `Rat.divInt || fnName == `mkRat) && args.size >= 2 then
                match evalConstRat? fuel args[args.size - 2]!, evalConstRat? fuel args[args.size - 1]! with
                | some (p, 1), some (q, 1) =>
                    if q > 0 then normRat p q.toNat else none
                | _, _ => none
              else if fnName == ``Neg.neg && args.size >= 1 then
                (evalConstRat? fuel args.back!).map (fun (p, q) => (-p, q))
              else if fnName == ``Inv.inv && args.size >= 1 then
                match evalConstRat? fuel args.back! with
                | some r => divRat (1, 1) r
                | none => none
              else if fnName == ``HAdd.hAdd && args.size >= 2 then
                match evalConstRat? fuel args[args.size - 2]!, evalConstRat? fuel args[args.size - 1]! with
                | some a, some b => addRat a b
                | _, _ => none
              else if fnName == ``HSub.hSub && args.size >= 2 then
                match evalConstRat? fuel args[args.size - 2]!, evalConstRat? fuel args[args.size - 1]! with
                | some a, some b => subRat a b
                | _, _ => none
              else if fnName == ``HMul.hMul && args.size >= 2 then
                match evalConstRat? fuel args[args.size - 2]!, evalConstRat? fuel args[args.size - 1]! with
                | some a, some b => mulRat a b
                | _, _ => none
              else if fnName == ``HDiv.hDiv && args.size >= 2 then
                match evalConstRat? fuel args[args.size - 2]!, evalConstRat? fuel args[args.size - 1]! with
                | some a, some b => divRat a b
                | _, _ => none
              else if fnName == ``HPow.hPow && args.size >= 2 then
                match evalConstRat? fuel args[args.size - 2]!, evalConstRat? fuel args[args.size - 1]! with
                | some a, some (k, 1) =>
                    if k >= 0 then powRat a k.toNat else none
                | _, _ => none
              else
                none
          | _ => none

structure RatWalkState where
  seen : Std.HashMap Expr Unit := {}
  found : Array (Int × Nat) := #[]

def isInstanceConst (n : Name) : Bool :=
  let s := n.toString
  (s.splitOn ".inst").length > 1 || s.startsWith "inst"

def isUnaryCastOrNeg (n : Name) : Bool :=
  n == ``OfNat.ofNat || n == `Nat.cast || n == `Int.cast ||
  n == `Rat.cast || n == `RatCast.ratCast || n == ``Neg.neg || n == ``Inv.inv

def isBinaryValueOp (n : Name) : Bool :=
  n == ``HAdd.hAdd || n == ``HSub.hSub || n == ``HMul.hMul ||
  n == ``HDiv.hDiv || n == ``HPow.hPow || n == ``Eq ||
  n == ``LT.lt || n == ``LE.le || n == ``Ne

/-- Мемоизированный сбор дробей: пропускает инстансы тайпклассов и неявные типы -/
def collectRatsM (depth : Nat) (e : Expr) : StateM RatWalkState Unit := do
  match depth with
  | 0 => return ()
  | depth + 1 =>
      if (← get).seen.contains e then
        return ()
      modify fun s => { s with seen := s.seen.insert e () }
      match evalConstRat? 32 e with
      | some (p, q) =>
          if q > 1 && p.natAbs <= 100000 && q <= 100000 then
            modify fun s => { s with found := s.found.push (p, q) }
          return ()
      | none =>
          let fn := e.getAppFn
          let args := e.getAppArgs
          if let .const fnName _ := fn then
            if isInstanceConst fnName then
              return ()
            if isUnaryCastOrNeg fnName && args.size >= 1 then
              collectRatsM depth args.back!
              return ()
            if isBinaryValueOp fnName && args.size >= 2 then
              collectRatsM depth args[args.size - 2]!
              collectRatsM depth args[args.size - 1]!
              return ()
          match e with
          | .app f a =>
              collectRatsM depth f
              collectRatsM depth a
          | .lam _ t b _ =>
              collectRatsM depth t
              collectRatsM depth b
          | .forallE _ t b _ =>
              collectRatsM depth t
              collectRatsM depth b
          | .letE _ t v b _ =>
              collectRatsM depth t
              collectRatsM depth v
              collectRatsM depth b
          | .mdata _ inner => collectRatsM depth inner
          | .proj _ _ inner => collectRatsM depth inner
          | _ => return ()

def collectRats (e : Expr) : Array (Int × Nat) :=
  (collectRatsM 64 e |>.run {}).2.found

def ratKey (r : Int × Nat) : String :=
  s!"{r.1}/{r.2}"

def logFlush (msg : String) : IO Unit := do
  IO.println msg
  (← IO.getStdout).flush

-- ============================================================================
-- 3. Генерация build/lean_manifest.json и build/canonical_rationals.json
-- ============================================================================

def runExport (modules : Array Name) : IO UInt32 := do
  logFlush s!"[tev_export] Importing modules: {modules.map (·.toString)} ..."
  initSearchPath (← findSysroot)
  let imports := modules.map (fun m => ({ module := m } : Import))
  let env ← importModules imports {}
  logFlush "[tev_export] Modules loaded. Filtering tev.* constants..."

  let tevConsts := env.constants.fold (init := #[]) fun acc name cinfo =>
    let modName := getModuleName env name
    if isTevModule modName then acc.push (name, modName, cinfo) else acc

  let sortedConsts := tevConsts.qsort (fun a b => a.1.toString < b.1.toString)
  logFlush s!"[tev_export] Found {sortedConsts.size} declarations in tev.*. Computing axioms & rationals..."

  let mut declJsons : Array Json := #[]
  let mut ratMap : Std.HashMap String (Int × Nat × Array String) := {}
  let mut axState : AxState := {}
  let mut customAxioms : Array String := #[]
  let mut sorryCount : Nat := 0
  let mut publicThmCount : Nat := 0
  let mut idx : Nat := 0

  for (name, modName, cinfo) in sortedConsts do
    idx := idx + 1
    if idx % 250 == 0 then
      logFlush s!"[tev_export]   processed {idx}/{sortedConsts.size}..."
    let kindOpt : Option String :=
      match cinfo with
      | .thmInfo _ => some "theorem"
      | .defnInfo _ => some "def"
      | .axiomInfo _ => some "axiom"
      | _ => none
    if let some kind := kindOpt then
      let helper := isHelperOrCompilerName name
      if kind == "axiom" then
        customAxioms := customAxioms.push name.toString

      let (mask, nextSt) := (dfsAxiom env name).run axState
      axState := nextSt

      let hasSorry := (mask &&& 8) != 0
      let hasNonStd := (mask &&& (8 ||| 16)) != 0
      let axList := maskToAxiomNames mask
      if hasSorry && kind == "theorem" then
        sorryCount := sorryCount + 1
      let visibility := if helper then "internal" else "public"
      if kind == "theorem" && !helper then
        publicThmCount := publicThmCount + 1

      -- Прямые зависимости внутри `tev.*`
      let mut depSet : NameSet := {}
      for c in cinfo.type.getUsedConstants do
        if isTevModule (getModuleName env c) && c != name then
          depSet := depSet.insert c
      if kind == "def" then
        if let some v := cinfo.value? then
          for c in v.getUsedConstants do
            if isTevModule (getModuleName env c) && c != name then
              depSet := depSet.insert c
      let deps := depSet.toList.map (·.toString) |>.mergeSort (· < ·)

      -- Дроби извлекаем из утверждения теоремы (type), а из value — ТОЛЬКО для `def`!
      let mut rats := collectRats cinfo.type
      if kind == "def" then
        if let some v := cinfo.value? then
          rats := rats ++ collectRats v
      for r in rats do
        let k := ratKey r
        let prev := ratMap.getD k (r.1, r.2, #[])
        if !prev.2.2.contains name.toString then
          ratMap := ratMap.insert k (r.1, r.2, prev.2.2.push name.toString)

      let obj := Json.mkObj [
        ("name", Json.str name.toString),
        ("short_name", Json.str (name.updatePrefix .anonymous).toString),
        ("module", Json.str modName.toString),
        ("kind", Json.str kind),
        ("visibility", Json.str visibility),
        ("has_sorry", Json.bool hasSorry),
        ("has_nonstandard_axiom", Json.bool hasNonStd),
        ("axioms", Json.arr (axList.map Json.str)),
        ("tev_deps", Json.arr (deps.map Json.str).toArray)
      ]
      declJsons := declJsons.push obj

  IO.FS.createDirAll "build"

  let manifestJson := Json.mkObj [
    ("schema_version", Json.str "1.0"),
    ("modules_loaded", Json.arr (modules.map (fun m => Json.str m.toString))),
    ("public_theorems_count", Json.num publicThmCount),
    ("sorry_theorems_count", Json.num sorryCount),
    ("custom_axioms", Json.arr (customAxioms.map Json.str)),
    ("extra_nonstandard_axioms", Json.arr (axState.extras.toList.map (fun n => Json.str n.toString)).toArray),
    ("declarations", Json.arr declJsons)
  ]
  IO.FS.writeFile "build/lean_manifest.json" (manifestJson.pretty 2)

  let sortedRats := ratMap.toList.mergeSort (fun a b => a.1 < b.1)
  let ratJsons := sortedRats.map fun (k, (p, q, srcs)) =>
    Json.mkObj [
      ("frac", Json.str k),
      ("num", Json.num p),
      ("den", Json.num q),
      ("abs_frac", Json.str s!"{p.natAbs}/{q}"),
      ("sources", Json.arr (srcs.map Json.str))
    ]
  let ratsJson := Json.mkObj [
    ("schema_version", Json.str "1.0"),
    ("count", Json.num ratJsons.length),
    ("rationals", Json.arr ratJsons.toArray)
  ]
  IO.FS.writeFile "build/canonical_rationals.json" (ratsJson.pretty 2)

  logFlush s!"[tev_export] Done! {declJsons.size} declarations ({publicThmCount} public theorems, {sorryCount} sorry, {customAxioms.size} custom axioms)."
  logFlush s!"[tev_export] Wrote build/lean_manifest.json and build/canonical_rationals.json ({ratJsons.length} rationals)."
  if sorryCount > 0 || customAxioms.size > 0 then
    IO.eprintln "[tev_export] ERROR: non-ZFC axioms or sorry detected!"
    return 1
  return 0

end TevExport

def main (args : List String) : IO UInt32 := do
  let mods : Array Name :=
    if args.isEmpty then #[`tev.TevMaster, `tev.TevManifestGraph]
    else args.toArray.map (fun s => s.toName)
  TevExport.runExport mods
