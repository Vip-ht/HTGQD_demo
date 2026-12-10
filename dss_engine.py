"""Core decision support engine for football transfer player selection.

Implements:
- Dataset loading & merging (`player_features.csv` + `player_extracted.csv`).
- Step 1: Conjunctive screening (Phương pháp hội).
- Step 2: Domain normalization (Chuẩn hóa miền trị).
- Step 3: Two-level AHP pairwise weighting with Saaty CR consistency check,
  plus tactical preset weights & custom weight normalization.
- Step 4: SAW (linear weighted aggregation) and TOPSIS (Euclid vector or domain
  normalized) ranking, Spearman rank correlation, and sensitivity analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

COMPETITION_NAMES: dict[str, str] = {
    "GB1": "Premier League (Anh)",
    "ES1": "La Liga (Tây Ban Nha)",
    "IT1": "Serie A (Ý)",
    "L1": "Bundesliga (Đức)",
    "FR1": "Ligue 1 (Pháp)",
    "BE1": "Pro League (Bỉ)",
    "NL1": "Eredivisie (Hà Lan)",
    "PO1": "Liga Portugal (Bồ Đào Nha)",
    "TR1": "Süper Lig (Thổ Nhĩ Kỳ)",
    "MEX1": "Liga MX (Mexico)",
    "C1": "Super League (Thụy Sĩ)",
    "ARG1": "Primera División (Argentina)",
    "GR1": "Super League (Hy Lạp)",
    "SA1": "Saudi Pro League (Ả Rập Xê Út)",
    "DK1": "Superliga (Đan Mạch)",
    "MLS1": "MLS (Mỹ)",
    "SC1": "Premiership (Scotland)",
    "PL1": "Ekstraklasa (Ba Lan)",
    "TS1": "Chance Liga (Séc)",
    "UKR1": "Premier League (Ukraine)",
    "KR1": "K League 1 (Hàn Quốc)",
    "BRA1": "Série A (Brazil)",
    "SE1": "Allsvenskan (Thụy Điển)",
    "A1": "Bundesliga (Áo)",
}

TOP5_COMPETITIONS: list[str] = ["GB1", "ES1", "IT1", "L1", "FR1"]

POSITION_LABELS: dict[str, str] = {
    "Attack": "Tiền đạo (Attack)",
    "Midfield": "Tiền vệ (Midfield)",
    "Defender": "Hậu vệ (Defender)",
    "Goalkeeper": "Thủ môn (Goalkeeper)",
}

GROUP_LABELS: dict[str, str] = {
    "KQ1": "KQ₁ · Điểm chuyên môn",
    "KQ2": "KQ₂ · Thể lực & Ổn định",
    "KQ3": "KQ₃ · Tiềm năng (Tuổi)",
    "KQ4": "KQ₄ · Tài chính & Hợp đồng",
    "KQ5": "KQ₅ · Trinh sát nội bộ (Mô phỏng)",
}

GROUP_SHORT_LABELS: dict[str, str] = {
    "KQ1": "KQ₁ Chuyên môn",
    "KQ2": "KQ₂ Thể lực",
    "KQ3": "KQ₃ Tiềm năng",
    "KQ4": "KQ₄ Tài chính",
    "KQ5": "KQ₅ Mô phỏng",
}

SIMULATED_CRITERIA: dict[str, dict[str, Any]] = {
    "speed": {
        "code": "S₁",
        "label": "Tốc độ (Speed)",
        "short_label": "Tốc độ",
        "unit": "điểm (1–100)",
        "group": "KQ5",
        "is_cost": False,
    },
    "stamina": {
        "code": "S₂",
        "label": "Thể lực (Stamina)",
        "short_label": "Thể lực",
        "unit": "điểm (1–100)",
        "group": "KQ5",
        "is_cost": False,
    },
    "heading": {
        "code": "S₃",
        "label": "Đánh đầu (Heading)",
        "short_label": "Đánh đầu",
        "unit": "điểm (1–100)",
        "group": "KQ5",
        "is_cost": False,
    },
    "injury_days": {
        "code": "S₄",
        "label": "Ngày chấn thương mùa trước",
        "short_label": "Chấn thương",
        "unit": "ngày",
        "group": "KQ5",
        "is_cost": True,
    },
}

STRATEGIES: dict[str, dict[str, str]] = {
    "S4": {
        "name": "S4 · Cân bằng các yếu tố",
        "desc": "Trọng số phân bổ hài hòa giữa chuyên môn, thể lực, tuổi tác và tài chính.",
        "preset_key": "Cân bằng",
    },
    "S1": {
        "name": "S1 · Ưu tiên cầu thủ trẻ, giá trị bán lại",
        "desc": "Tăng trọng số tuổi (C₆), xem hợp đồng dài (C₈) là lợi ích, ưu tiên độ tuổi 18–24.",
        "preset_key": "Trẻ, tiết kiệm",
    },
    "S2": {
        "name": "S2 · Cần cầu thủ sẵn sàng đá chính ngay",
        "desc": "Tăng trọng số chuyên môn và thời lượng thi đấu (C₁–C₄), nới rộng khoảng tuổi.",
        "preset_key": "Sẵn sàng đá ngay",
    },
    "S3": {
        "name": "S3 · Tiết kiệm chi phí, săn hợp đồng ngắn",
        "desc": "Tăng trọng số lương (C₇) và coi hợp đồng ngắn (C₈) là chi phí để dễ ép giá đàm phán.",
        "preset_key": "Trẻ, tiết kiệm",
    },
}

FORMATIONS: dict[str, dict[str, str]] = {
    "L1": {
        "name": "L1 · 4-3-3 · Pressing cao, tấn công tổng lực",
        "guidance": "Ưu tiên cầu thủ di chuyển rộng, thể lực bền bỉ, tham gia phối hợp tốt (C₂ cao, C₃/C₄ ổn định).",
    },
    "L2": {
        "name": "L2 · 4-4-2 · Phòng ngự phản công",
        "guidance": "Ưu tiên tốc độ chuyển trạng thái (có thể bật chỉ số Speed mô phỏng) và hiệu suất dứt điểm nhanh.",
    },
    "L3": {
        "name": "L3 · 4-2-3-1 · Kiểm soát bóng",
        "guidance": "Ưu tiên cầu thủ làm tường/trung phong (có thể lọc chiều cao, Heading mô phỏng) hoặc tiền vệ giữ nhịp.",
    },
    "L4": {
        "name": "L4 · Tùy biến theo ý HLV",
        "guidance": "HLV tự đối chiếu danh sách xếp hạng theo ý đồ chiến thuật riêng của CLB.",
    },
}

BUDGET_PRESETS: dict[str, tuple[float, float]] = {
    "B1 · Dưới 20 triệu € (CLB nhỏ / tiết kiệm)": (0.0, 20.0),
    "B2 · 20 – 40 triệu € (CLB tầm trung)": (20.0, 40.0),
    "B3 · 40 – 80 triệu € (CLB mạnh)": (40.0, 80.0),
    "B4 · Toàn bộ / Tự nhập": (0.0, 200.0),
}

AGE_PRESETS: dict[str, tuple[int, int]] = {
    "18 – 24 tuổi (Trẻ tiềm năng)": (18, 24),
    "22 – 30 tuổi (Độ tuổi chín)": (22, 30),
    "26 – 33 tuổi (Kinh nghiệm)": (26, 33),
    "Tùy chỉnh": (16, 42),
}

PRESET_WEIGHTS: dict[str, dict[str, float]] = {
    "Cân bằng": {
        "c1": 0.18, "c2": 0.12, "c3": 0.12, "c4": 0.09,
        "c5": 0.06, "c6": 0.12, "c7": 0.20, "c8": 0.11,
    },
    "Tấn công": {
        "c1": 0.30, "c2": 0.18, "c3": 0.09, "c4": 0.08,
        "c5": 0.04, "c6": 0.06, "c7": 0.15, "c8": 0.10,
    },
    "Trẻ, tiết kiệm": {
        "c1": 0.13, "c2": 0.09, "c3": 0.07, "c4": 0.05,
        "c5": 0.03, "c6": 0.24, "c7": 0.28, "c8": 0.11,
    },
    "Sẵn sàng đá ngay": {
        "c1": 0.24, "c2": 0.14, "c3": 0.18, "c4": 0.14,
        "c5": 0.08, "c6": 0.06, "c7": 0.12, "c8": 0.04,
    },
    "Mẫu AHP Báo cáo (Bảng B.5)": {
        "c1": 0.234, "c2": 0.117, "c3": 0.102, "c4": 0.056,
        "c5": 0.031, "c6": 0.109, "c7": 0.234, "c8": 0.117,
    },
}

SAATY_RI: dict[int, float] = {
    1: 0.0,
    2: 0.0,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
}


@dataclass(frozen=True)
class CriterionMeta:
    """Metadata describing a decision criterion column."""

    col: str
    code: str
    label: str
    short_label: str
    unit: str
    group: str
    is_cost: bool
    is_simulated: bool = False


def get_criteria_meta(
    position: str,
    c8_is_benefit: bool = True,
    enabled_sim_cols: list[str] | None = None,
) -> list[CriterionMeta]:
    """Return active criteria metadata in order based on position and toggles."""
    if position == "Attack":
        c1_label, c1_short, c1_unit, c1_cost = (
            "Bàn thắng / 90'", "Bàn/90'", "bàn/90'", False
        )
        c2_label, c2_short, c2_unit = "Kiến tạo / 90'", "Kiến tạo/90'", "kiến tạo/90'"
    elif position == "Midfield":
        c1_label, c1_short, c1_unit, c1_cost = (
            "Kiến tạo / 90'", "Kiến tạo/90'", "kiến tạo/90'", False
        )
        c2_label, c2_short, c2_unit = "Bàn thắng / 90'", "Bàn/90'", "bàn/90'"
    else:  # Defender or Goalkeeper
        c1_label, c1_short, c1_unit, c1_cost = (
            "Bàn thua đội / 90'", "Bàn thua/90'", "bàn/90'", True
        )
        c2_label, c2_short, c2_unit = "Tỷ lệ sạch lưới", "Sạch lưới", "tỷ lệ trận"

    criteria = [
        CriterionMeta("c1", "C₁", c1_label, c1_short, c1_unit, "KQ1", c1_cost),
        CriterionMeta("c2", "C₂", c2_label, c2_short, c2_unit, "KQ1", False),
        CriterionMeta("c3", "C₃", "Tổng số phút thi đấu", "Tổng phút", "phút", "KQ2", False),
        CriterionMeta("c4", "C₄", "Số phút TB / trận", "Phút/trận", "phút/trận", "KQ2", False),
        CriterionMeta("c5", "C₅", "Thẻ phạt / 90'", "Thẻ/90'", "thẻ/90'", "KQ2", True),
        CriterionMeta("c6", "C₆", "Tuổi tại ngày tham chiếu", "Tuổi", "tuổi", "KQ3", True),
        CriterionMeta("c7", "C₇", "Lương năm (mô phỏng)", "Lương", "tr€/năm", "KQ4", True),
        CriterionMeta(
            "c8",
            "C₈",
            "Hợp đồng còn lại",
            "HĐ còn lại",
            "tháng",
            "KQ4",
            not c8_is_benefit,
        ),
    ]

    if enabled_sim_cols:
        for sim_col in enabled_sim_cols:
            if sim_col in SIMULATED_CRITERIA:
                info = SIMULATED_CRITERIA[sim_col]
                criteria.append(
                    CriterionMeta(
                        col=sim_col,
                        code=info["code"],
                        label=info["label"],
                        short_label=info["short_label"],
                        unit=info["unit"],
                        group=info["group"],
                        is_cost=info["is_cost"],
                        is_simulated=True,
                    )
                )

    return criteria


def _parse_bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().eq("true")


def load_dataset(base_dir: Path | None = None) -> pd.DataFrame:
    """Load and merge player_features.csv and player_extracted.csv."""
    root = base_dir or BASE_DIR
    feat_path = root / "player_features.csv"
    ext_path = root / "player_extracted.csv"

    df_feat = pd.read_csv(feat_path, encoding="utf-8-sig")
    df_ext = pd.read_csv(ext_path, encoding="utf-8-sig")

    ext_extra_cols = [
        "player_id",
        "season",
        "dob",
        "contract_end",
        "total_minutes",
        "matches_played",
        "goals",
        "assists",
        "yellow_cards",
        "red_cards",
        "conceded_x_minutes",
        "clean_sheets_played",
    ]
    available_extra = [c for c in ext_extra_cols if c in df_ext.columns]
    df = df_feat.merge(
        df_ext[available_extra],
        on=["player_id", "season"],
        how="left",
        validate="one_to_one",
    )

    df["c1_is_cost"] = _parse_bool_series(df["c1_is_cost"])
    df["contract_missing"] = _parse_bool_series(df["contract_missing"])

    numeric_cols = [
        "height_in_cm",
        "market_value_in_eur",
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
        "c6",
        "c7",
        "c8",
        "wage_k_eur_week",
        "annual_salary_eur",
        "speed",
        "stamina",
        "heading",
        "injury_days",
        "total_minutes",
        "matches_played",
        "goals",
        "assists",
        "yellow_cards",
        "red_cards",
        "clean_sheets_played",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["market_value_m_eur"] = df["market_value_in_eur"] / 1e6
    df["foot_clean"] = df["foot"].fillna("").astype(str).str.strip().str.lower()
    df["competition_name"] = (
        df["current_club_domestic_competition_id"]
        .map(COMPETITION_NAMES)
        .fillna(df["current_club_domestic_competition_id"])
    )
    return df


def filter_candidates(
    df: pd.DataFrame,
    position: str,
    sub_positions: list[str] | None = None,
    competitions: list[str] | None = None,
    budget_range_m: tuple[float, float] = (0.0, 250.0),
    salary_range_m: tuple[float, float] = (0.0, 20.0),
    age_range: tuple[int, int] = (16, 45),
    min_minutes: int = 0,
    min_height_cm: int = 0,
    required_foot: str = "Tất cả",
    contract_missing_policy: str = "drop",
) -> pd.DataFrame:
    """Step 1: Conjunctive screening (Phương pháp hội) using coach constraints."""
    mask = df["position"] == position

    if sub_positions:
        mask &= df["sub_position"].isin(sub_positions)

    if competitions:
        mask &= df["current_club_domestic_competition_id"].isin(competitions)

    b_min, b_max = budget_range_m
    mask &= df["market_value_m_eur"].between(b_min, b_max, inclusive="both")

    l_min, l_max = salary_range_m
    mask &= df["c7"].between(l_min, l_max, inclusive="both")

    t_min, t_max = age_range
    mask &= df["c6"].between(t_min, t_max, inclusive="both")

    mask &= df["c3"] >= min_minutes

    if min_height_cm > 0:
        mask &= df["height_in_cm"].fillna(0) >= min_height_cm

    if required_foot and required_foot != "Tất cả":
        foot_val = required_foot.lower()
        if foot_val in ("left", "right"):
            mask &= df["foot_clean"].isin([foot_val, "both"])
        else:
            mask &= df["foot_clean"] == foot_val

    filtered = df.loc[mask].copy()

    if contract_missing_policy == "drop":
        filtered = filtered.loc[~filtered["contract_missing"]].copy()
    elif contract_missing_policy == "zero":
        filtered["c8"] = filtered["c8"].fillna(0.0)
    elif contract_missing_policy == "median":
        med = filtered["c8"].median()
        fill_val = 0.0 if pd.isna(med) else float(med)
        filtered["c8"] = filtered["c8"].fillna(fill_val)

    return filtered.reset_index(drop=True)


def normalize_domain(X: np.ndarray, is_cost_flags: list[bool]) -> np.ndarray:
    """Step 2: Domain normalization (Table B.2 of the midterm report).

    Benefit: r_ij = x_ij / max_i(x_ij)
    Cost:    x'_ij = max_i(x_ij) - x_ij; r_ij = x'_ij / max_i(x'_ij)
    """
    n_rows, n_cols = X.shape
    if n_rows == 0:
        return np.zeros_like(X, dtype=float)

    R = np.zeros((n_rows, n_cols), dtype=float)
    for j in range(n_cols):
        col = X[:, j].astype(float)
        x_max = float(np.max(col))
        if not is_cost_flags[j]:
            R[:, j] = col / x_max if x_max > 0 else np.ones(n_rows, dtype=float)
        else:
            x_prime = x_max - col
            xp_max = float(np.max(x_prime))
            R[:, j] = x_prime / xp_max if xp_max > 0 else np.ones(n_rows, dtype=float)
    return R


def ahp_weights_from_matrix(Q: np.ndarray) -> dict[str, Any]:
    """Compute AHP weights via geometric mean and Saaty consistency ratio (CR)."""
    Q = np.asarray(Q, dtype=float)
    n = Q.shape[0]
    if n == 0:
        return {"g": np.array([]), "w": np.array([]), "lambda_max": 0.0, "ci": 0.0, "cr": 0.0}
    if n == 1:
        return {
            "g": np.array([1.0]),
            "w": np.array([1.0]),
            "lambda_max": 1.0,
            "ci": 0.0,
            "cr": 0.0,
        }

    g = np.prod(Q, axis=1) ** (1.0 / n)
    w = g / np.sum(g)
    Qw = Q @ w
    lambda_max = float(np.mean(Qw / w))
    ci = max(0.0, (lambda_max - n) / (n - 1))
    ri = SAATY_RI.get(n, 1.45)
    cr = (ci / ri) if ri > 0 else 0.0
    return {
        "g": g,
        "w": w,
        "lambda_max": lambda_max,
        "ci": ci,
        "cr": cr,
    }


def build_saaty_matrix(names: list[str], upper_pairs: dict[tuple[str, str], float]) -> np.ndarray:
    """Build reciprocal n x n pairwise comparison matrix from upper-triangle dict."""
    n = len(names)
    Q = np.ones((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            key = (names[i], names[j])
            rev_key = (names[j], names[i])
            if key in upper_pairs:
                val = float(upper_pairs[key])
            elif rev_key in upper_pairs:
                val = 1.0 / float(upper_pairs[rev_key])
            else:
                val = 1.0
            Q[i, j] = val
            Q[j, i] = 1.0 / val
    return Q


def compute_two_level_ahp(
    criteria_meta: list[CriterionMeta],
    group_matrix: np.ndarray,
    group_names: list[str],
    local_matrices: dict[str, np.ndarray],
    local_names: dict[str, list[str]],
) -> dict[str, Any]:
    """Compute Level-1 group weights W_k, Level-2 local weights v_j, and global w_j."""
    lvl1 = ahp_weights_from_matrix(group_matrix)
    W_map = {name: float(lvl1["w"][idx]) for idx, name in enumerate(group_names)}

    local_results: dict[str, dict[str, Any]] = {}
    v_map: dict[str, float] = {}
    for gname in group_names:
        cols = local_names[gname]
        mat = local_matrices[gname]
        res = ahp_weights_from_matrix(mat)
        local_results[gname] = res
        for idx, col in enumerate(cols):
            v_map[col] = float(res["w"][idx])

    w_global = np.array([W_map[c.group] * v_map[c.col] for c in criteria_meta], dtype=float)
    w_sum = float(np.sum(w_global))
    if w_sum > 0:
        w_global = w_global / w_sum

    return {
        "group_ahp": lvl1,
        "W_map": W_map,
        "local_ahp": local_results,
        "v_map": v_map,
        "weights": w_global,
    }


def derive_hierarchy_from_flat_weights(
    criteria_meta: list[CriterionMeta],
    flat_weights: dict[str, float],
) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    """Derive normalized w_j, group weights W_k, and local weights v_j from flat weights."""
    raw = np.array([max(0.0, float(flat_weights.get(c.col, 0.0))) for c in criteria_meta], dtype=float)
    total = float(np.sum(raw))
    if total <= 0:
        raw = np.ones(len(criteria_meta), dtype=float) / len(criteria_meta)
    else:
        raw = raw / total

    W_map: dict[str, float] = {}
    v_map: dict[str, float] = {}
    groups = []
    for c in criteria_meta:
        if c.group not in groups:
            groups.append(c.group)

    for g in groups:
        idxs = [i for i, c in enumerate(criteria_meta) if c.group == g]
        g_sum = float(np.sum(raw[idxs]))
        W_map[g] = g_sum
        if g_sum > 0:
            for i in idxs:
                v_map[criteria_meta[i].col] = float(raw[i] / g_sum)
        else:
            uniform_v = 1.0 / len(idxs)
            for i in idxs:
                v_map[criteria_meta[i].col] = uniform_v

    return raw, W_map, v_map


def get_preset_weights_for_criteria(
    preset_name: str,
    criteria_meta: list[CriterionMeta],
    sim_total_share: float = 0.15,
) -> dict[str, float]:
    """Return a normalized weight dict matching active criteria (with optional KQ5 share)."""
    base = PRESET_WEIGHTS.get(preset_name, PRESET_WEIGHTS["Cân bằng"]).copy()
    sim_cols = [c.col for c in criteria_meta if c.is_simulated]

    if not sim_cols:
        total_base = sum(base.values())
        return {k: v / total_base for k, v in base.items()}

    base_scale = 1.0 - sim_total_share
    weights = {k: v * base_scale for k, v in base.items()}
    each_sim = sim_total_share / len(sim_cols)
    for col in sim_cols:
        weights[col] = each_sim
    return weights


def compute_saw(
    R: np.ndarray,
    criteria_meta: list[CriterionMeta],
    weights: np.ndarray,
    v_map: dict[str, float],
) -> dict[str, Any]:
    """Compute SAW overall score S(i), component group scores KQ_k, and criterion contributions."""
    S = R @ weights
    contributions = R * weights[np.newaxis, :]

    group_scores: dict[str, np.ndarray] = {}
    groups_order: list[str] = []
    for c in criteria_meta:
        if c.group not in groups_order:
            groups_order.append(c.group)

    for g in groups_order:
        idxs = [i for i, c in enumerate(criteria_meta) if c.group == g]
        v_vec = np.array([v_map[criteria_meta[i].col] for i in idxs], dtype=float)
        group_scores[g] = R[:, idxs] @ v_vec

    return {
        "S": S,
        "contributions": contributions,
        "group_scores": group_scores,
        "groups_order": groups_order,
    }


def compute_topsis(
    X: np.ndarray,
    R: np.ndarray,
    weights: np.ndarray,
    is_cost_flags: list[bool],
    norm_mode: str = "vector",
) -> dict[str, Any]:
    """Compute TOPSIS scores using either Euclid vector normalization or domain R."""
    n_rows, n_cols = X.shape
    if n_rows == 0:
        return {
            "Z": np.zeros_like(X, dtype=float),
            "U": np.zeros_like(X, dtype=float),
            "ideal_best": np.zeros(n_cols, dtype=float),
            "ideal_worst": np.zeros(n_cols, dtype=float),
            "D_plus": np.array([]),
            "D_minus": np.array([]),
            "C_star": np.array([]),
        }

    if norm_mode == "domain":
        Z = R.copy()
        U = Z * weights[np.newaxis, :]
        ideal_best = np.max(U, axis=0)
        ideal_worst = np.min(U, axis=0)
    else:
        Z = np.zeros((n_rows, n_cols), dtype=float)
        for j in range(n_cols):
            col = X[:, j].astype(float)
            denom = float(np.sqrt(np.sum(col ** 2)))
            Z[:, j] = col / denom if denom > 0 else np.zeros(n_rows, dtype=float)
        U = Z * weights[np.newaxis, :]
        ideal_best = np.zeros(n_cols, dtype=float)
        ideal_worst = np.zeros(n_cols, dtype=float)
        for j in range(n_cols):
            if is_cost_flags[j]:
                ideal_best[j] = float(np.min(U[:, j]))
                ideal_worst[j] = float(np.max(U[:, j]))
            else:
                ideal_best[j] = float(np.max(U[:, j]))
                ideal_worst[j] = float(np.min(U[:, j]))

    D_plus = np.sqrt(np.sum((U - ideal_best[np.newaxis, :]) ** 2, axis=1))
    D_minus = np.sqrt(np.sum((U - ideal_worst[np.newaxis, :]) ** 2, axis=1))
    denom = D_plus + D_minus
    C_star = np.divide(
        D_minus,
        denom,
        out=np.ones_like(D_minus, dtype=float),
        where=denom > 0,
    )

    return {
        "Z": Z,
        "U": U,
        "ideal_best": ideal_best,
        "ideal_worst": ideal_worst,
        "D_plus": D_plus,
        "D_minus": D_minus,
        "C_star": C_star,
    }


def _spearman_corr(ranks_a: np.ndarray, ranks_b: np.ndarray) -> float:
    if len(ranks_a) < 2:
        return 1.0
    r_a = pd.Series(ranks_a, dtype=float).rank(method="average")
    r_b = pd.Series(ranks_b, dtype=float).rank(method="average")
    if r_a.std(ddof=0) == 0 or r_b.std(ddof=0) == 0:
        return 1.0
    corr = r_a.corr(r_b, method="pearson")
    return 1.0 if pd.isna(corr) else float(corr)


def evaluate_candidates(
    filtered_df: pd.DataFrame,
    criteria_meta: list[CriterionMeta],
    weights: np.ndarray,
    W_map: dict[str, float],
    v_map: dict[str, float],
    topsis_norm_mode: str = "vector",
    primary_method: str = "SAW",
) -> dict[str, Any]:
    """Run Steps 2–4 on filtered candidates and package full transparent outputs."""
    cols = [c.col for c in criteria_meta]
    is_cost_flags = [c.is_cost for c in criteria_meta]

    if filtered_df.empty:
        return {
            "results_df": filtered_df.copy(),
            "X": np.empty((0, len(cols))),
            "R": np.empty((0, len(cols))),
            "topsis": compute_topsis(
                np.empty((0, len(cols))),
                np.empty((0, len(cols))),
                weights,
                is_cost_flags,
                topsis_norm_mode,
            ),
            "spearman": 1.0,
            "weights": weights,
            "W_map": W_map,
            "v_map": v_map,
        }

    X = filtered_df[cols].astype(float).to_numpy()
    R = normalize_domain(X, is_cost_flags)
    saw_res = compute_saw(R, criteria_meta, weights, v_map)
    topsis_res = compute_topsis(X, R, weights, is_cost_flags, norm_mode=topsis_norm_mode)

    res_df = filtered_df.copy()
    res_df["S_SAW"] = saw_res["S"]
    res_df["C_TOPSIS"] = topsis_res["C_star"]
    res_df["D_plus"] = topsis_res["D_plus"]
    res_df["D_minus"] = topsis_res["D_minus"]

    for g, arr in saw_res["group_scores"].items():
        res_df[g] = arr

    for idx, c in enumerate(criteria_meta):
        res_df[f"r_{c.col}"] = R[:, idx]
        res_df[f"contrib_{c.col}"] = saw_res["contributions"][:, idx]

    res_df["Rank_SAW"] = (
        res_df["S_SAW"].rank(ascending=False, method="min").astype(int)
    )
    res_df["Rank_TOPSIS"] = (
        res_df["C_TOPSIS"].rank(ascending=False, method="min").astype(int)
    )
    res_df["Delta_Rank"] = res_df["Rank_SAW"] - res_df["Rank_TOPSIS"]

    sort_col = "C_TOPSIS" if primary_method == "TOPSIS" else "S_SAW"
    res_df = res_df.sort_values(
        by=[sort_col, "S_SAW", "C_TOPSIS"], ascending=[False, False, False]
    )
    order = res_df.index.to_numpy()
    res_df = res_df.reset_index(drop=True)

    X_sorted = X[order]
    R_sorted = R[order]
    saw_sorted = {
        "S": saw_res["S"][order],
        "contributions": saw_res["contributions"][order],
        "group_scores": {g: arr[order] for g, arr in saw_res["group_scores"].items()},
        "groups_order": saw_res["groups_order"],
    }
    topsis_sorted = {
        "Z": topsis_res["Z"][order],
        "U": topsis_res["U"][order],
        "ideal_best": topsis_res["ideal_best"],
        "ideal_worst": topsis_res["ideal_worst"],
        "D_plus": topsis_res["D_plus"][order],
        "D_minus": topsis_res["D_minus"][order],
        "C_star": topsis_res["C_star"][order],
    }

    spearman = _spearman_corr(
        res_df["Rank_SAW"].to_numpy(), res_df["Rank_TOPSIS"].to_numpy()
    )

    return {
        "results_df": res_df,
        "X": X_sorted,
        "R": R_sorted,
        "saw": saw_sorted,
        "topsis": topsis_sorted,
        "spearman": spearman,
        "weights": weights,
        "W_map": W_map,
        "v_map": v_map,
    }


def sensitivity_analysis_group(
    X: np.ndarray,
    R: np.ndarray,
    candidate_names: list[str],
    criteria_meta: list[CriterionMeta],
    W_map: dict[str, float],
    v_map: dict[str, float],
    target_group: str,
    topsis_norm_mode: str = "vector",
    n_steps: int = 19,
) -> pd.DataFrame:
    """Sweep target group weight W_k from 0.05 to 0.95 while rescaling other groups."""
    groups_order: list[str] = []
    for c in criteria_meta:
        if c.group not in groups_order:
            groups_order.append(c.group)

    if target_group not in groups_order or X.shape[0] == 0:
        return pd.DataFrame()

    is_cost_flags = [c.is_cost for c in criteria_meta]
    other_groups = [g for g in groups_order if g != target_group]
    other_sum = sum(W_map[g] for g in other_groups)
    grid = np.linspace(0.05, 0.95, n_steps)

    rows: list[dict[str, Any]] = []
    for w_target in grid:
        new_W = {target_group: float(w_target)}
        rem = 1.0 - float(w_target)
        for g in other_groups:
            if other_sum > 0:
                new_W[g] = W_map[g] * (rem / other_sum)
            else:
                new_W[g] = rem / len(other_groups)

        w_vec = np.array([new_W[c.group] * v_map[c.col] for c in criteria_meta], dtype=float)
        saw_scores = R @ w_vec
        topsis_res = compute_topsis(X, R, w_vec, is_cost_flags, norm_mode=topsis_norm_mode)
        c_scores = topsis_res["C_star"]

        for i, name in enumerate(candidate_names):
            rows.append(
                {
                    "w_target": float(w_target),
                    "candidate": name,
                    "S_SAW": float(saw_scores[i]),
                    "C_TOPSIS": float(c_scores[i]),
                }
            )
    return pd.DataFrame(rows)


def get_midterm_example_data() -> dict[str, Any]:
    """Return exact hypothetical 5-candidate dataset and AHP matrices (Tables B.3–B.5)."""
    df = pd.DataFrame(
        [
            {"name": "A₁", "c1": 0.62, "c2": 0.15, "c3": 2650.0, "c4": 82.0, "c5": 0.10, "c6": 27.0, "c7": 6.0, "c8": 24.0},
            {"name": "A₂", "c1": 0.48, "c2": 0.22, "c3": 2300.0, "c4": 76.0, "c5": 0.18, "c6": 23.0, "c7": 3.5, "c8": 36.0},
            {"name": "A₃", "c1": 0.70, "c2": 0.08, "c3": 1650.0, "c4": 61.0, "c5": 0.05, "c6": 30.0, "c7": 7.5, "c8": 12.0},
            {"name": "A₄", "c1": 0.41, "c2": 0.25, "c3": 2900.0, "c4": 85.0, "c5": 0.22, "c6": 25.0, "c7": 2.8, "c8": 48.0},
            {"name": "A₅", "c1": 0.55, "c2": 0.12, "c3": 1900.0, "c4": 70.0, "c5": 0.30, "c6": 21.0, "c7": 1.5, "c8": 30.0},
        ]
    )
    group_names = ["KQ1", "KQ2", "KQ3", "KQ4"]
    group_pairs = {
        ("KQ1", "KQ2"): 2.0,
        ("KQ1", "KQ3"): 3.0,
        ("KQ1", "KQ4"): 1.0,
        ("KQ2", "KQ3"): 2.0,
        ("KQ2", "KQ4"): 0.5,
        ("KQ3", "KQ4"): 1.0 / 3.0,
    }
    local_pairs = {
        "KQ1": {("c1", "c2"): 2.0},
        "KQ2": {("c3", "c4"): 2.0, ("c3", "c5"): 3.0, ("c4", "c5"): 2.0},
        "KQ3": {},
        "KQ4": {("c7", "c8"): 2.0},
    }
    expected_table_b6 = pd.DataFrame(
        [
            {"name": "A₁", "KQ1_bc": 0.791, "KQ2_bc": 0.910, "KQ3_bc": 0.333, "KQ4_bc": 0.333, "S_bc": 0.603, "Rank_bc": 4},
            {"name": "A₂", "KQ1_bc": 0.750, "KQ2_bc": 0.772, "KQ3_bc": 0.778, "KQ4_bc": 0.694, "S_bc": 0.738, "Rank_bc": 3},
            {"name": "A₃", "KQ1_bc": 0.774, "KQ2_bc": 0.683, "KQ3_bc": 0.000, "KQ4_bc": 0.083, "S_bc": 0.430, "Rank_bc": 5},
            {"name": "A₄", "KQ1_bc": 0.724, "KQ2_bc": 0.889, "KQ3_bc": 0.556, "KQ4_bc": 0.855, "S_bc": 0.783, "Rank_bc": 1},
            {"name": "A₅", "KQ1_bc": 0.684, "KQ2_bc": 0.598, "KQ3_bc": 1.000, "KQ4_bc": 0.875, "S_bc": 0.769, "Rank_bc": 2},
        ]
    )
    return {
        "df": df,
        "group_names": group_names,
        "group_pairs": group_pairs,
        "local_pairs": local_pairs,
        "expected_b6": expected_table_b6,
    }
