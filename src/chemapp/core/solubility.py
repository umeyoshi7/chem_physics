"""pH-溶解度プロファイルと化学種（イオン化）分布の計算。

晶析プロセス設計では「どの pH で目的物の溶解度が最小になるか（析出しやすいか）」
「収率を上げるにはどの pH まで振ればよいか」が重要になる。
本モジュールは Henderson-Hasselbalch 則に基づき、真の溶解度 S0（中性種の溶解度）と
pKa から pH 依存の総溶解度 S(pH) を与える。

理論（pH-solubility, Henderson-Hasselbalch）:
    一塩基酸 HA : S(pH) = S0 · (1 + 10^(pH − pKa))
    一酸塩基 B  : S(pH) = S0 · (1 + 10^(pKa − pH))     ※ pKa は共役酸 BH⁺ のもの
    両性(ampholyte, 代表酸 pKa_a・代表塩基 pKa_b):
                 S(pH) = S0 · (1 + 10^(pH − pKa_a) + 10^(pKa_b − pH))

    ここで S0 は中性種の溶解度（intrinsic solubility）。イオン種は十分溶けると仮定した
    近似で、実測の共通イオン効果や塩析出（salt limited）領域は含まない点に注意。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .pka import ACID, IonizableSite, PKaResult


def make_ph_axis(ph_min: float = 0.0, ph_max: float = 14.0, n_points: int = 141) -> List[float]:
    """pH の等間隔グリッドを返す。"""
    return [ph_min + (ph_max - ph_min) * i / (n_points - 1) for i in range(n_points)]


def ionized_fraction(site: IonizableSite, ph: float) -> float:
    """その部位がイオン化している割合（0..1）。

    酸: 解離して A⁻ になっている割合 = 1 / (1 + 10^(pKa − pH))
    塩基: プロトン化して BH⁺ になっている割合 = 1 / (1 + 10^(pH − pKa))
    """
    if site.kind == ACID:
        return 1.0 / (1.0 + 10.0 ** (site.pka - ph))
    return 1.0 / (1.0 + 10.0 ** (ph - site.pka))


def net_charge_at(pka_result: PKaResult, ph: float) -> float:
    """その pH での平均正味電荷（+: 陽イオン性 / −: 陰イオン性）。"""
    charge = 0.0
    for s in pka_result.sites:
        f = ionized_fraction(s, ph)
        charge += f if s.kind != ACID else -f
    return charge


@dataclass
class SiteIonizationCurve:
    """1 解離部位のイオン化率 vs pH 曲線。"""

    site: IonizableSite
    label: str
    fraction: List[float]  # 0..1


def site_ionization_curves(
    pka_result: PKaResult,
    ph_min: float = 0.0,
    ph_max: float = 14.0,
    n_points: int = 141,
) -> tuple[List[float], List[SiteIonizationCurve]]:
    """全解離部位について「イオン化率 vs pH」曲線を返す。

    どの官能基が・どの pH 域で・どのイオン形（A⁻ / BH⁺）になるかを
    部位ごとに示すためのデータ。
    """
    ph_axis = make_ph_axis(ph_min, ph_max, n_points)
    curves: List[SiteIonizationCurve] = []
    for s in pka_result.sites:
        form = "A⁻(解離)" if s.kind == ACID else "BH⁺(プロトン化)"
        label = f"{s.group} pKa {s.pka:.1f} → {form}"
        curves.append(
            SiteIonizationCurve(
                site=s,
                label=label,
                fraction=[ionized_fraction(s, p) for p in ph_axis],
            )
        )
    return ph_axis, curves


@dataclass
class SolubilityProfile:
    """pH 格子上の溶解度と、代表 pH での要約値。"""

    ph: List[float]
    solubility: List[float]          # 総溶解度 S(pH)（S0 と同じ単位）
    ratio: List[float]               # S(pH) / S0（無次元の可溶化倍率）
    s0: float
    unit: str
    acid_pkas: List[float]
    base_pkas: List[float]

    def solubility_at(self, ph_value: float) -> float:
        """任意 pH での総溶解度（線形補間）。"""
        return self.s0 * _solubilization_ratio(ph_value, self.acid_pkas, self.base_pkas)

    def min_point(self) -> tuple[float, float]:
        """溶解度が最小となる (pH, S) を返す。晶析に最適な pH の目安。"""
        i = min(range(len(self.solubility)), key=lambda k: self.solubility[k])
        return self.ph[i], self.solubility[i]


def _solubilization_ratio(
    ph: float, acid_pkas: Sequence[float], base_pkas: Sequence[float]
) -> float:
    """S(pH)/S0 を返す。各解離基の寄与を加算する一般化 Henderson-Hasselbalch。"""
    ratio = 1.0
    for pka in acid_pkas:
        ratio += 10.0 ** (ph - pka)
    for pka in base_pkas:
        ratio += 10.0 ** (pka - ph)
    return ratio


def compute_profile(
    s0: float,
    pka_result: PKaResult,
    unit: str = "mg/mL",
    ph_min: float = 0.0,
    ph_max: float = 14.0,
    n_points: int = 141,
    use_strongest_only: bool = True,
) -> SolubilityProfile:
    """pKa 予測結果から pH-溶解度プロファイルを計算する。

    use_strongest_only=True のとき、代表酸（最小 pKa）と代表塩基（最大 pKa）のみを使う
    （晶析設計での近似として一般的）。False なら検出された全解離基を加算する。
    """
    if s0 <= 0:
        raise ValueError("真の溶解度 S0 は正の値である必要があります。")

    if use_strongest_only:
        sa = pka_result.strongest_acid()
        sb = pka_result.strongest_base()
        acid_pkas = [sa.pka] if sa else []
        base_pkas = [sb.pka] if sb else []
    else:
        acid_pkas = [s.pka for s in pka_result.acids]
        base_pkas = [s.pka for s in pka_result.bases]

    ph_axis = [ph_min + (ph_max - ph_min) * i / (n_points - 1) for i in range(n_points)]
    ratio = [_solubilization_ratio(p, acid_pkas, base_pkas) for p in ph_axis]
    solubility = [s0 * r for r in ratio]

    return SolubilityProfile(
        ph=ph_axis,
        solubility=solubility,
        ratio=ratio,
        s0=s0,
        unit=unit,
        acid_pkas=acid_pkas,
        base_pkas=base_pkas,
    )


@dataclass
class SpeciesCurve:
    label: str
    fraction: List[float]  # 0..1


def species_distribution(
    pka_result: PKaResult,
    ph_min: float = 0.0,
    ph_max: float = 14.0,
    n_points: int = 141,
    use_strongest_only: bool = True,
) -> tuple[List[float], List[SpeciesCurve]]:
    """pH に対する主要化学種の存在割合を返す（参照ページの化学種分布曲線に相当）。

    代表酸・代表塩基のみを用い、中性 / 陰イオン(酸解離後) / 陽イオン(塩基プロトン化) の
    3 種のモル分率を近似的に与える。両性の場合はこの 3 種で表現する。
    """
    # 代表部位（最も強い酸 / 塩基）。ラベルに官能基名を出すため site を保持する。
    sa = pka_result.strongest_acid()
    sb = pka_result.strongest_base()
    acid_pka = sa.pka if sa else None
    base_pka = sb.pka if sb else None

    ph_axis = make_ph_axis(ph_min, ph_max, n_points)

    curves: List[SpeciesCurve] = []
    frac_anion: List[float] = []
    frac_cation: List[float] = []
    frac_neutral: List[float] = []

    for p in ph_axis:
        # 非正規化の相対量: 中性=1、陰イオン=10^(pH-pKa_acid)、陽イオン=10^(pKa_base-pH)
        w_neutral = 1.0
        w_anion = 10.0 ** (p - acid_pka) if acid_pka is not None else 0.0
        w_cation = 10.0 ** (base_pka - p) if base_pka is not None else 0.0
        total = w_neutral + w_anion + w_cation
        frac_neutral.append(w_neutral / total)
        frac_anion.append(w_anion / total)
        frac_cation.append(w_cation / total)

    # どの官能基のイオン化かをラベルに明示する（「どこがイオン化しているか」を分かりやすく）。
    if sb is not None:
        curves.append(
            SpeciesCurve(f"陽イオン BH⁺（{sb.group} がプロトン化）", frac_cation)
        )
    curves.append(SpeciesCurve("中性種（イオン化なし）", frac_neutral))
    if sa is not None:
        curves.append(
            SpeciesCurve(f"陰イオン A⁻（{sa.group} が解離）", frac_anion)
        )

    return ph_axis, curves
