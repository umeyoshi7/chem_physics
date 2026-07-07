"""pKa 予測エンジン。

方針（重要 / 免責）:
    無償かつオフラインで動く現実解として、官能基を SMARTS で検出し、
    その官能基の代表的な pKa（文献の典型値）を割り当てたうえで、
    近傍の置換基効果（α-ハロゲン、環上の NO2 / ハロゲン、β-カルボニルなど）
    による経験的補正を加える「経験則ベースの推算」を行う。
    これは概算であり、立体効果や複雑な分子内相互作用は考慮しない。
    厳密値が必要な場合は高精度モデル（ML / 商用 API）に差し替える前提で、
    `PKaPredictor` インターフェースを介して実装を交換できる設計にしている。

差し替え方:
    別エンジンを `PKaPredictor` を継承して実装し、`get_default_predictor()`
    が返すインスタンスを差し替える（または features 層で選択させる）だけでよい。
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from rdkit import Chem


# 官能基の種別。酸: HA ⇌ A⁻ + H⁺ / 塩基: BH⁺ ⇌ B + H⁺（pKa は共役酸のもの）。
ACID = "acid"
BASE = "base"

_HALOGENS = {"F", "Cl", "Br", "I"}


@dataclass
class IonizableSite:
    """検出された 1 つの解離部位。"""

    group: str            # 官能基名（例: カルボン酸）
    kind: str             # ACID / BASE
    pka: float            # 補正後の推算 pKa
    atom_indices: Tuple[int, ...]  # 該当原子（構造ハイライト用）
    note: str = ""        # 適用した補正の説明（表の備考欄用）

    @property
    def kind_ja(self) -> str:
        return "酸性" if self.kind == ACID else "塩基性"


@dataclass
class PKaResult:
    sites: List[IonizableSite] = field(default_factory=list)

    @property
    def is_ionizable(self) -> bool:
        return len(self.sites) > 0

    @property
    def acids(self) -> List[IonizableSite]:
        return [s for s in self.sites if s.kind == ACID]

    @property
    def bases(self) -> List[IonizableSite]:
        return [s for s in self.sites if s.kind == BASE]

    def strongest_acid(self) -> IonizableSite | None:
        """溶解度計算で使う代表酸: 最も低い pKa（最も酸性が強い）。"""
        return min(self.acids, key=lambda s: s.pka, default=None)

    def strongest_base(self) -> IonizableSite | None:
        """代表塩基: 最も高い pKa（最も塩基性が強い共役酸）。"""
        return max(self.bases, key=lambda s: s.pka, default=None)

    def classify(self) -> str:
        """酸/塩基/両性/中性 のいずれかを日本語で返す。"""
        a, b = bool(self.acids), bool(self.bases)
        if a and b:
            return "両性 (ampholyte)"
        if a:
            return "酸性"
        if b:
            return "塩基性"
        return "中性 (解離基なし)"


class PKaPredictor(abc.ABC):
    """pKa 予測器のインターフェース。実装を差し替えて精度を上げられる。"""

    name: str = "base"

    @abc.abstractmethod
    def predict(self, mol: Chem.Mol) -> PKaResult:
        ...


# ---------------------------------------------------------------------------
# 置換基効果の補正ヘルパー
# ---------------------------------------------------------------------------
def _has_carbonyl(atom: Chem.Atom) -> bool:
    """炭素原子が C=O を持つか（カルボニル炭素か）。"""
    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom)
        if other.GetAtomicNum() == 8 and bond.GetBondType() == Chem.BondType.DOUBLE:
            return True
    return False


def _is_carboxyl_carbon(atom: Chem.Atom) -> bool:
    """C(=O)OH のカルボキシル炭素か。"""
    if not _has_carbonyl(atom):
        return False
    for n in atom.GetNeighbors():
        if n.GetAtomicNum() == 8 and n.GetTotalNumHs() >= 1:
            return True
    return False


def _is_amide_n(atom: Chem.Atom) -> bool:
    """窒素がアミド N か（隣接炭素がカルボニルを持つ）。"""
    return any(
        n.GetAtomicNum() == 6 and _has_carbonyl(n) for n in atom.GetNeighbors()
    )


def _ring_positions(
    mol: Chem.Mol, ipso: int
) -> Optional[Tuple[Tuple[int, ...], List[int], List[int], List[int]]]:
    """ipso を含む 6 員芳香環の (環, ortho, meta, para) 原子インデックスを返す。"""
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if ipso not in ring or len(ring) != 6:
            continue
        if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        dm = Chem.GetDistanceMatrix(mol)
        ortho = [i for i in ring if dm[ipso][i] == 1]
        meta = [i for i in ring if dm[ipso][i] == 2]
        para = [i for i in ring if dm[ipso][i] == 3]
        return ring, ortho, meta, para
    return None


def _ring_substituents(mol: Chem.Mol, ring: Tuple[int, ...], r_idx: int) -> List[str]:
    """環上原子 r_idx に付いた置換基を種別文字列で列挙する。"""
    kinds: List[str] = []
    r = mol.GetAtomWithIdx(r_idx)
    for s in r.GetNeighbors():
        if s.GetIdx() in ring:
            continue
        sym = s.GetSymbol()
        if sym in _HALOGENS:
            kinds.append("halogen")
        elif sym == "N":
            o_neigh = [x for x in s.GetNeighbors() if x.GetAtomicNum() == 8]
            if len(o_neigh) >= 2:
                kinds.append("nitro")
        elif sym == "C":
            triple_n = any(
                b.GetBondType() == Chem.BondType.TRIPLE
                and b.GetOtherAtom(s).GetAtomicNum() == 7
                for b in s.GetBonds()
            )
            if triple_n:
                kinds.append("cyano")
            elif _is_carboxyl_carbon(s):
                kinds.append("carboxyl")
            elif _has_carbonyl(s):
                kinds.append("carbonyl")
    return kinds


_SUB_LABEL = {
    "nitro": "NO₂",
    "halogen": "ハロゲン",
    "cyano": "CN",
    "carbonyl": "C=O",
    "carboxyl": "COOH",
}


def _aromatic_correction(
    mol: Chem.Mol,
    ipso: int,
    deltas: Dict[str, Tuple[float, float, float]],
) -> Tuple[float, str]:
    """環上置換基による ΔpKa の合計と説明文を返す。

    deltas は {置換基種別: (ortho, meta, para の ΔpKa)}。
    """
    pos = _ring_positions(mol, ipso)
    if pos is None:
        return 0.0, ""
    ring, ortho, meta, para = pos
    total = 0.0
    parts: List[str] = []
    for pos_name, idx_list, col in (("o", ortho, 0), ("m", meta, 1), ("p", para, 2)):
        for r_idx in idx_list:
            for kind in _ring_substituents(mol, ring, r_idx):
                if kind not in deltas:
                    continue
                d = deltas[kind][col]
                if d == 0.0:
                    continue
                total += d
                parts.append(f"{pos_name}-{_SUB_LABEL[kind]}")
    note = f"環置換基補正 {total:+.1f}（{'、'.join(parts)}）" if parts else ""
    return total, note


# --- 官能基別の補正関数（base pKa → 補正後 pKa と備考を返す） ---------------
def _adjust_carboxylic(mol: Chem.Mol, match: Tuple[int, ...], base: float) -> Tuple[float, str]:
    """カルボン酸: 芳香族/α-置換基（ハロゲン・アミノ・OH・カルボニル）補正。"""
    c = mol.GetAtomWithIdx(match[0])
    oxy = set(match[1:])
    alphas = [
        a for a in c.GetNeighbors()
        if a.GetIdx() not in oxy and a.GetAtomicNum() == 6
    ]
    if not alphas:
        return 3.8, "ギ酸型"
    a = alphas[0]
    if a.GetIsAromatic():
        return 4.2, "芳香族カルボン酸"

    pka = base  # 脂肪族の基準 4.8（酢酸 4.76）
    notes: List[str] = []
    hal = oh = carbonyl = 0
    amino = False
    for s in a.GetNeighbors():
        if s.GetIdx() == c.GetIdx():
            continue
        sym = s.GetSymbol()
        if sym in _HALOGENS:
            hal += 1
        elif sym == "N" and not _is_amide_n(s):
            amino = True
        elif sym == "O" and s.GetTotalNumHs() >= 1:
            oh += 1
        elif sym == "C" and _has_carbonyl(s):
            carbonyl += 1
    if amino:
        # プロトン化アミノ基の強い電子求引（グリシン 2.34 など）
        return 2.3, "α-アミノ酸型"
    for i, d in zip(range(min(hal, 3)), (-1.9, -1.6, -0.6)):
        pka += d
    if hal:
        notes.append(f"α-ハロゲン×{hal}")
    if oh:
        pka -= 1.0 * min(oh, 2)
        notes.append("α-OH")
    if carbonyl:
        pka -= 1.7
        notes.append("α-カルボニル")
    return max(pka, 0.3), "、".join(notes)


_PHENOL_DELTAS: Dict[str, Tuple[float, float, float]] = {
    #            (ortho, meta, para)
    "nitro":    (-2.9, -1.4, -2.9),   # p-ニトロフェノール 7.15
    "cyano":    (-1.7, -1.0, -1.7),
    "carbonyl": (-1.5, -0.7, -1.5),
    "halogen":  (-1.3, -0.5, -0.5),
    "carboxyl": (+2.5, -0.5, -0.5),   # o-COOH は分子内水素結合で上昇（サリチル酸 13.4）
}

_ANILINE_DELTAS: Dict[str, Tuple[float, float, float]] = {
    "nitro":    (-4.0, -2.1, -3.6),   # p-ニトロアニリン 1.0
    "cyano":    (-3.0, -1.8, -2.9),
    "carbonyl": (-1.5, -1.0, -1.5),
    "halogen":  (-1.9, -1.1, -0.6),
}


def _adjust_phenol(mol: Chem.Mol, match: Tuple[int, ...], base: float) -> Tuple[float, str]:
    """フェノール: 環上置換基（NO2 / ハロゲン / CN / C=O）補正。"""
    delta, note = _aromatic_correction(mol, match[1], _PHENOL_DELTAS)
    return max(base + delta, 0.3), note


def _adjust_aniline(mol: Chem.Mol, match: Tuple[int, ...], base: float) -> Tuple[float, str]:
    """芳香族アミン: 環上置換基補正。"""
    delta, note = _aromatic_correction(mol, match[1], _ANILINE_DELTAS)
    return max(base + delta, -5.0), note


def _adjust_amine(mol: Chem.Mol, match: Tuple[int, ...], base: float) -> Tuple[float, str]:
    """脂肪族アミン: 環内 O（モルホリン型）/ β-カルボニル / β-OH / ベンジル位補正。"""
    n = mol.GetAtomWithIdx(match[0])
    pka = base
    notes: List[str] = []

    # モルホリンのように環内に O があると約 2.4 低下（モルホリン 8.36）
    for ring in mol.GetRingInfo().AtomRings():
        if n.GetIdx() in ring and any(
            mol.GetAtomWithIdx(i).GetAtomicNum() == 8 for i in ring
        ):
            pka -= 2.4
            notes.append("環内O(モルホリン型)")
            break

    beta_amide = beta_cooh = beta_oh = benzylic = 0
    for a in n.GetNeighbors():           # α炭素
        if a.GetAtomicNum() != 6 or a.GetIsAromatic():
            continue
        for b in a.GetNeighbors():       # β位の原子
            if b.GetIdx() == n.GetIdx():
                continue
            if b.GetIsAromatic() and b.GetAtomicNum() == 6:
                benzylic += 1
            elif b.GetAtomicNum() == 6 and _is_carboxyl_carbon(b):
                beta_cooh += 1
            elif b.GetAtomicNum() == 6 and _has_carbonyl(b):
                beta_amide += 1
            elif b.GetAtomicNum() == 8 and b.GetTotalNumHs() >= 1:
                beta_oh += 1             # α炭素に直結した OH（まれ）
            elif b.GetAtomicNum() == 6 and any(
                x.GetAtomicNum() == 8 and x.GetTotalNumHs() >= 1
                and not x.GetIsAromatic()
                for x in b.GetNeighbors()
            ):
                beta_oh += 1             # β炭素上の OH（エタノールアミン 9.5）

    if beta_amide:
        pka -= 2.7 * min(beta_amide, 2)   # リドカイン 7.9
        notes.append(f"β-カルボニル×{min(beta_amide, 2)}")
    if beta_cooh:
        pka -= 1.0 * min(beta_cooh, 2)    # グリシンのアミノ基 9.6
        notes.append(f"β-COOH×{min(beta_cooh, 2)}")
    if beta_oh:
        pka -= 1.1 * min(beta_oh, 2)      # エタノールアミン 9.5
        notes.append(f"β-OH×{min(beta_oh, 2)}")
    if benzylic:
        pka -= 1.2 * min(benzylic, 2)     # ベンジルアミン 9.33
        notes.append(f"ベンジル位×{min(benzylic, 2)}")
    return max(pka, 1.0), "、".join(notes)


# --- 複素芳香環塩基（ピリジン / チアゾール / イミダゾールなど）の環置換基補正 ---
# ΔpKa テーブル: {置換基種別: (環N の隣接位, それ以外の環位置)}。
# 代表的な文献値からの逆算:
#   2-メチルチアゾール 3.40 (母核 2.53) → 隣接アルキル +0.8
#   2-アミノチアゾール 5.39            → 隣接アミノ +2.9
#   2-メチルピリジン 5.97 (母核 5.23) / 4-メチルピリジン 6.02
#   3-クロロピリジン 2.84 / 2-クロロピリジン 0.72
#   2-メトキシピリジン 3.28 / 4-メトキシピリジン 6.62（隣接と遠隔で符号が逆転）
_RING_N_DELTAS: Dict[str, Tuple[float, float]] = {
    #               (隣接,  遠隔)
    "amino":       (+2.9, +2.3),
    "ureido":      (+1.7, +1.1),   # ウレア/カルバメートは第2の N/O が C=O へ供与し、
                                   # 単純アミドより電子供与が強い（σp: NHCONH₂ −0.24 vs NHCOCH₃ 0.00）
    "acylamino":   (+1.3, +0.8),   # 単純アミドはアミノより電子供与が弱い
    "alkyl":       (+0.8, +0.5),
    "aryl":        (-0.3, -0.3),   # 共役による弱い電子求引
    "n_heteroaryl": (-0.8, -0.8),  # ピリジン型 N を含む電子不足ヘテロアリール
    "alkoxy":      (-1.9, +1.0),
    "halogen":     (-3.0, -1.5),
    "nitro":       (-4.0, -2.5),
    "cyano":       (-3.0, -2.0),
    "carbonyl":    (-1.5, -1.0),
}

_RING_SUB_LABEL = {
    "amino": "NH₂/NHR",
    "ureido": "NHC(=O)N(ウレア)",
    "acylamino": "NHC(=O)",
    "alkyl": "アルキル",
    "aryl": "アリール",
    "n_heteroaryl": "N-ヘテロアリール",
    "alkoxy": "OR",
    "halogen": "ハロゲン",
    "nitro": "NO₂",
    "cyano": "CN",
    "carbonyl": "C=O",
}


def _classify_ring_substituent(atom: Chem.Atom) -> Optional[str]:
    """環炭素に付いた exo 置換基原子を _RING_N_DELTAS の種別に分類する。"""
    sym = atom.GetSymbol()
    if sym in _HALOGENS:
        return "halogen"
    if atom.GetIsAromatic():
        # ピリジン型 N（H なしの芳香族 N）を含む環は電子不足で、
        # フェニルより強い電子求引として扱う（ビチアゾールなど）。
        mol = atom.GetOwningMol()
        for ring in mol.GetRingInfo().AtomRings():
            if atom.GetIdx() not in ring:
                continue
            if any(
                mol.GetAtomWithIdx(i).GetAtomicNum() == 7
                and mol.GetAtomWithIdx(i).GetIsAromatic()
                and mol.GetAtomWithIdx(i).GetTotalNumHs() == 0
                and mol.GetAtomWithIdx(i).GetFormalCharge() == 0
                for i in ring
            ):
                return "n_heteroaryl"
        return "aryl"
    if sym == "N":
        if sum(1 for x in atom.GetNeighbors() if x.GetAtomicNum() == 8) >= 2:
            return "nitro"
        if _is_amide_n(atom):
            # カルボニル炭素がさらに N（ウレア）/ 単結合 O（カルバメート）を持てば、
            # その供与で C=O の求引が弱まる → 単純アミドと区別する。
            for c in atom.GetNeighbors():
                if c.GetAtomicNum() != 6 or not _has_carbonyl(c):
                    continue
                for x in c.GetNeighbors():
                    if x.GetIdx() == atom.GetIdx():
                        continue
                    if x.GetAtomicNum() == 7:
                        return "ureido"
                    if x.GetAtomicNum() == 8 and all(
                        b.GetBondType() == Chem.BondType.SINGLE
                        for b in x.GetBonds()
                        if b.GetOtherAtom(x).GetIdx() == c.GetIdx()
                    ):
                        return "ureido"  # カルバメートも同等に扱う
            return "acylamino"
        return "amino"
    if sym == "O":
        return "alkoxy"
    if sym == "C":
        if any(
            b.GetBondType() == Chem.BondType.TRIPLE
            and b.GetOtherAtom(atom).GetAtomicNum() == 7
            for b in atom.GetBonds()
        ):
            return "cyano"
        if _has_carbonyl(atom):
            return "carbonyl"
        return "alkyl"
    return None


def _adjust_ring_base(mol: Chem.Mol, match: Tuple[int, ...], base: float) -> Tuple[float, str]:
    """複素芳香環の環内 N 塩基: 環置換基と縮環による補正。

    同じ「チアゾール」でも 2-アミノ体・2-アルキル体・縮環体（ベンゾチアゾール）で
    pKa は大きく異なるため、環上の置換環境から ΔpKa を積算する。
    match[0] は SMARTS 上の塩基性 [nX2]。
    """
    n_idx = match[0]
    # match の環原子（SMARTS は環全体にマッチする）。
    ring = set(match)
    n_atom = mol.GetAtomWithIdx(n_idx)
    adjacent = {a.GetIdx() for a in n_atom.GetNeighbors() if a.GetIdx() in ring}

    total = 0.0
    parts: List[str] = []
    fused = False
    ri = mol.GetRingInfo()
    for r_idx in ring:
        if r_idx == n_idx:
            continue
        r_atom = mol.GetAtomWithIdx(r_idx)
        # 縮環（ベンゾチアゾール / キノリン等）: 環原子が別の芳香環にも属する。
        if not fused and ri.NumAtomRings(r_idx) >= 2:
            fused = True
        for s in r_atom.GetNeighbors():
            if s.GetIdx() in ring:
                continue
            # 縮環相手の環原子は「置換基」ではないので数えない（縮環補正で扱う）。
            if ri.AreAtomsInSameRing(r_idx, s.GetIdx()):
                continue
            kind = _classify_ring_substituent(s)
            if kind is None or kind not in _RING_N_DELTAS:
                continue
            col = 0 if r_idx in adjacent else 1
            d = _RING_N_DELTAS[kind][col]
            if d == 0.0:
                continue
            total += d
            pos = "隣接" if col == 0 else "遠隔"
            parts.append(f"{pos}-{_RING_SUB_LABEL[kind]}")
    if fused:
        total -= 1.0
        parts.append("縮環")
    note = f"環置換基補正 {total:+.1f}（{'、'.join(parts)}）" if parts else ""
    return max(base + total, -5.0), note


# ---------------------------------------------------------------------------
# 既定実装: SMARTS × 代表 pKa テーブル + 置換基補正
# ---------------------------------------------------------------------------
# (官能基名, 種別, 基準pKa, SMARTS, 補正関数)
# pKa は水中 25℃ 付近の代表的な文献値。「より特異的なパターンを先に」置き、
# 重複原子は後段で除外する。
_AdjustFn = Callable[[Chem.Mol, Tuple[int, ...], float], Tuple[float, str]]
_RULES: List[Tuple[str, str, float, str, Optional[_AdjustFn]]] = [
    # --- 酸性官能基 ---
    ("スルホン酸",       ACID, -1.5, "[SX4](=O)(=O)[OX2H1]", None),
    ("硫酸モノエステル", ACID, -3.0, "[OX2][SX4](=O)(=O)[OX2H1]", None),
    ("ホスホン酸(第1)",  ACID,  2.0, "[PX4](=O)([OX2H1])[OX2H1]", None),
    ("カルボン酸",       ACID,  4.8, "[CX3](=O)[OX2H1]", _adjust_carboxylic),
    ("テトラゾール",     ACID,  4.9, "c1n[nH]nn1", None),
    ("ヒドロキサム酸",   ACID,  9.0, "[CX3](=O)[NX3][OX2H1]", None),
    ("イミド",           ACID,  9.5, "[NX3H1]([CX3]=O)[CX3]=O", None),
    ("スルホンアミド",   ACID, 10.0, "[SX4](=O)(=O)[NX3H1,NX3H2]", None),
    ("チオフェノール",   ACID,  6.6, "[SX2H1][c]", None),
    ("チオール",         ACID, 10.5, "[SX2H1]", None),
    ("フェノール",       ACID, 10.0, "[OX2H1][c]", _adjust_phenol),
    # --- 塩基性官能基（pKa は共役酸 BH⁺）---
    ("グアニジン",       BASE, 13.6, "[NX3][CX3](=[NX2,NX3+])[NX3]", None),
    ("アミジン",         BASE, 12.4, "[NX3][CX3]=[NX2,NX3+]", None),
    ("脂肪族第三級アミン", BASE, 10.7,
     "[NX3;H0;!$(NC=O);!$(N=*);!$([N]a)]([CX4])([CX4])[CX4]", _adjust_amine),
    ("脂肪族第二級アミン", BASE, 10.8,
     "[NX3;H1;!$(NC=O);!$(N=*)]([CX4])[CX4]", _adjust_amine),
    ("脂肪族第一級アミン", BASE, 10.6,
     "[NX3;H2;!$(NC=O);!$(N=*)][CX4]", _adjust_amine),
    ("イミダゾール",     BASE,  6.9, "[nX2]1c[nH]cc1", _adjust_ring_base),
    ("ピラゾール",       BASE,  2.5, "[nX2]1[nH]ccc1", _adjust_ring_base),
    ("チアゾール",       BASE,  2.5, "[nX2]1cscc1", _adjust_ring_base),
    ("オキサゾール",     BASE,  0.8, "[nX2]1cocc1", _adjust_ring_base),
    ("ピリミジン",       BASE,  1.3, "[nX2]1ccncc1", _adjust_ring_base),
    ("ピリジン",         BASE,  5.2, "[nX2]1ccccc1", _adjust_ring_base),
    ("芳香族アミン(アニリン)", BASE, 4.6,
     "[NX3;H2,H1;!$(NC=O)][c]", _adjust_aniline),
]


class SmartsPKaPredictor(PKaPredictor):
    """SMARTS + 置換基補正による経験則 pKa 推算器（既定）。"""

    name = "smarts-empirical"

    def __init__(self) -> None:
        # SMARTS を事前コンパイル。不正パターンがあれば起動時に気付ける。
        self._compiled: List[Tuple[str, str, float, Chem.Mol, Optional[_AdjustFn]]] = []
        for group, kind, pka, smarts, adjust in _RULES:
            patt = Chem.MolFromSmarts(smarts)
            if patt is None:
                raise ValueError(f"SMARTS のコンパイルに失敗: {group} -> {smarts}")
            self._compiled.append((group, kind, pka, patt, adjust))

    def predict(self, mol: Chem.Mol) -> PKaResult:
        result = PKaResult()
        claimed: set[int] = set()  # 既に解離基として使われた原子（重複計上を防ぐ）

        for group, kind, base_pka, patt, adjust in self._compiled:
            for match in mol.GetSubstructMatches(patt):
                # 解離の中心原子（酸=OH/SH の H を持つヘテロ原子、塩基=N）を代表として重複判定。
                center = self._center_atom(mol, match, kind)
                if center in claimed:
                    continue
                claimed.add(center)
                if adjust is not None:
                    pka, note = adjust(mol, match, base_pka)
                else:
                    pka, note = base_pka, ""
                result.sites.append(
                    IonizableSite(
                        group=group, kind=kind, pka=round(pka, 1),
                        atom_indices=tuple(match), note=note,
                    )
                )
        return result

    @staticmethod
    def _center_atom(mol: Chem.Mol, match: Tuple[int, ...], kind: str) -> int:
        """マッチ中の代表原子インデックスを選ぶ。

        酸なら OH/SH の O/S、塩基なら N を優先。見つからなければ先頭原子。
        """
        target = {"O", "S"} if kind == ACID else {"N"}
        for idx in match:
            atom = mol.GetAtomWithIdx(idx)
            if atom.GetSymbol() in target:
                # 酸は H を持つ（あるいは持ちうる）ヘテロ原子を優先
                if kind == ACID and atom.GetTotalNumHs() == 0 and atom.GetSymbol() == "O":
                    continue
                return idx
        return match[0]


# 既定エンジンのシングルトン。features 層はこれを使う。
_DEFAULT_PREDICTOR: PKaPredictor = SmartsPKaPredictor()


def get_default_predictor() -> PKaPredictor:
    """既定の pKa 予測器を返す。将来ここで実装を選択・差し替えできる。"""
    return _DEFAULT_PREDICTOR


def predict_pka(mol: Chem.Mol) -> PKaResult:
    """簡便関数: 既定エンジンで pKa を推算する。"""
    return get_default_predictor().predict(mol)
