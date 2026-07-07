"""物理化学的性質（PhysChem）の計算。

RDKit の記述子を、UI で表として扱いやすい形（名前・値・単位・説明）に
整形して返す。新しい物性を足す場合は `_DESCRIPTORS` に 1 行追加するだけでよい。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

from .pka import predict_pka


def esol_log_s(mol: Chem.Mol) -> float:
    """ESOL (Delaney 2004) による水溶解度 LogS [log(mol/L)] の推算。

    LogS = 0.16 − 0.63·cLogP − 0.0062·MW + 0.066·RB − 0.74·AP
    (AP = 芳香族重原子の割合)
    """
    logp = Crippen.MolLogP(mol)
    mw = Descriptors.MolWt(mol)
    rb = Descriptors.NumRotatableBonds(mol)
    heavy = mol.GetNumHeavyAtoms()
    aromatic = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    ap = aromatic / heavy if heavy else 0.0
    return 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rb - 0.74 * ap


def estimate_intrinsic_solubility_mg_ml(mol: Chem.Mol) -> float:
    """ESOL から中性種の固有溶解度 S0 [mg/mL] を推算する。

    mol/L × 分子量[g/mol] = g/L = mg/mL。
    pKa 機能の S0 既定値として使う（実測値があればそちらを優先）。
    """
    s_mol_l = 10.0 ** esol_log_s(mol)
    return s_mol_l * Descriptors.MolWt(mol)


def log_d(mol: Chem.Mol, ph: float = 7.4) -> float:
    """LogD(pH) の推算: LogP から Henderson-Hasselbalch でイオン化補正。

    LogD = LogP − Σ_酸 log10(1 + 10^(pH−pKa)) − Σ_塩基 log10(1 + 10^(pKa−pH))
    （全解離基を独立とみなす近似。LogD = LogP + log10 f_中性 に等しい）
    """
    logp = Crippen.MolLogP(mol)
    pka = predict_pka(mol)
    d = logp
    for s in pka.acids:
        d -= math.log10(1.0 + 10.0 ** min(ph - s.pka, 30.0))
    for s in pka.bases:
        d -= math.log10(1.0 + 10.0 ** min(s.pka - ph, 30.0))
    return d


@dataclass
class PropertyValue:
    key: str
    name: str
    value: float
    unit: str
    description: str

    @property
    def display(self) -> str:
        """表示用に丸めた文字列。整数は小数なし、微小値は有効数字表記。"""
        v = float(self.value)
        if v.is_integer():
            return f"{int(v)}"
        if 0 < abs(v) < 0.01:
            return f"{v:.2e}"
        return f"{v:.2f}"


# (key, 表示名, 計算関数, 単位, 説明)。ここに追記すれば物性が 1 つ増える。
_DESCRIPTORS: List = [
    ("mw", "分子量 (MW)", lambda m: Descriptors.MolWt(m), "g/mol", "平均分子量"),
    ("exact_mw", "精密質量", lambda m: Descriptors.ExactMolWt(m), "g/mol", "モノアイソトピック質量"),
    ("logp", "LogP (Crippen)", lambda m: Crippen.MolLogP(m), "-", "オクタノール/水 分配係数の計算値"),
    ("logd74", "LogD (pH 7.4)", lambda m: log_d(m, 7.4), "-", "pKa によるイオン化を補正した分配係数"),
    ("logs", "LogS (ESOL)", lambda m: esol_log_s(m), "log(mol/L)", "Delaney ESOL 法による水溶解度"),
    ("s0", "推算水溶解度 S₀", lambda m: estimate_intrinsic_solubility_mg_ml(m), "mg/mL", "ESOL から換算した固有溶解度"),
    ("tpsa", "TPSA", lambda m: rdMolDescriptors.CalcTPSA(m), "Å²", "トポロジカル極性表面積"),
    ("hbd", "水素結合ドナー (HBD)", lambda m: Lipinski.NumHDonors(m), "個", "H 供与部位の数"),
    ("hba", "水素結合アクセプター (HBA)", lambda m: Lipinski.NumHAcceptors(m), "個", "H 受容部位の数"),
    ("rotb", "回転可能結合", lambda m: Descriptors.NumRotatableBonds(m), "個", "分子の柔軟性の指標"),
    ("rings", "環の数", lambda m: rdMolDescriptors.CalcNumRings(m), "個", "SSSR 環数"),
    ("aromatic_rings", "芳香環の数", lambda m: rdMolDescriptors.CalcNumAromaticRings(m), "個", "芳香族環の数"),
    ("heavy", "重原子数", lambda m: m.GetNumHeavyAtoms(), "個", "水素を除いた原子数"),
    ("fsp3", "Fraction Csp3", lambda m: rdMolDescriptors.CalcFractionCSP3(m), "-", "sp3 炭素の割合"),
    ("mr", "モル屈折率 (MR)", lambda m: Crippen.MolMR(m), "-", "Crippen モル屈折率"),
]


def calculate_properties(mol: Chem.Mol) -> List[PropertyValue]:
    """分子の物性一覧を計算して返す。"""
    results: List[PropertyValue] = []
    for key, name, func, unit, desc in _DESCRIPTORS:
        results.append(
            PropertyValue(key=key, name=name, value=float(func(mol)), unit=unit, description=desc)
        )
    return results
