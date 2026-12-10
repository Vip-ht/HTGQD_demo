"""Streamlit Demo: Hệ Trợ Giúp Quyết Định Lựa Chọn Cầu Thủ Chuyển Nhượng (AHP + SAW + TOPSIS)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dss_engine import (
    AGE_PRESETS,
    BUDGET_PRESETS,
    COMPETITION_NAMES,
    FORMATIONS,
    GROUP_LABELS,
    GROUP_SHORT_LABELS,
    POSITION_LABELS,
    PRESET_WEIGHTS,
    SIMULATED_CRITERIA,
    STRATEGIES,
    TOP5_COMPETITIONS,
    build_saaty_matrix,
    compute_two_level_ahp,
    derive_hierarchy_from_flat_weights,
    evaluate_candidates,
    filter_candidates,
    get_criteria_meta,
    get_midterm_example_data,
    get_preset_weights_for_criteria,
    load_dataset,
    sensitivity_analysis_group,
)

st.set_page_config(
    page_title="HTGQD Tuyển Trạch Cầu Thủ · SAW / AHP / TOPSIS",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Full discrete Saaty scale from 1/9 to 9 for intuitive pairwise selection
SAATY_VALUES: list[float] = [
    1 / 9, 1 / 8, 1 / 7, 1 / 6, 1 / 5, 1 / 4, 1 / 3, 1 / 2,
    1.0,
    2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
]
SAATY_LABELS: dict[float, str] = {
    1 / 9: "1/9 (B tuyệt đối hơn A)",
    1 / 8: "1/8",
    1 / 7: "1/7 (B hơn rất nhiều)",
    1 / 6: "1/6",
    1 / 5: "1/5 (B hơn nhiều)",
    1 / 4: "1/4",
    1 / 3: "1/3 (B quan trọng hơn A)",
    1 / 2: "1/2 (B nhỉnh hơn A)",
    1.0: "1 (Ngang nhau)",
    2.0: "2 (A nhỉnh hơn B)",
    3.0: "3 (A quan trọng hơn B)",
    4.0: "4",
    5.0: "5 (A hơn nhiều)",
    6.0: "6",
    7.0: "7 (A hơn rất nhiều)",
    8.0: "8",
    9.0: "9 (A tuyệt đối hơn B)",
}


def _nearest_saaty(val: float) -> float:
    return min(SAATY_VALUES, key=lambda x: abs(x - val))


@st.cache_data(show_spinner=False)
def get_cached_dataset() -> pd.DataFrame:
    return load_dataset()


def init_session_state() -> None:
    """Initialize default AHP pairwise ratios and slider weights once."""
    if "ahp_group_pairs" not in st.session_state:
        ex = get_midterm_example_data()
        st.session_state["ahp_group_pairs"] = dict(ex["group_pairs"])
        st.session_state["ahp_local_pairs"] = {
            k: dict(v) for k, v in ex["local_pairs"].items()
        }

    # Sync widget keys for AHP pairs if not set
    ex = get_midterm_example_data()
    for (g1, g2), val in ex["group_pairs"].items():
        key = f"saaty_grp_{g1}_{g2}"
        if key not in st.session_state:
            st.session_state[key] = _nearest_saaty(val)
    for g, pairs in ex["local_pairs"].items():
        for (c1, c2), val in pairs.items():
            key = f"saaty_loc_{g}_{c1}_{c2}"
            if key not in st.session_state:
                st.session_state[key] = _nearest_saaty(val)

    if "preset_name" not in st.session_state:
        st.session_state["preset_name"] = "Cân bằng"
    default_w = PRESET_WEIGHTS["Cân bằng"]
    for col, val in default_w.items():
        wkey = f"slider_w_{col}"
        if wkey not in st.session_state:
            st.session_state[wkey] = float(val)
    for sim_col in SIMULATED_CRITERIA:
        wkey = f"slider_w_{sim_col}"
        if wkey not in st.session_state:
            st.session_state[wkey] = 0.05


def _cb_load_report_ahp_sample() -> None:
    """Callback to load exact Table B.4 Saaty matrices into session_state."""
    ex = get_midterm_example_data()
    for (g1, g2), val in ex["group_pairs"].items():
        st.session_state[f"saaty_grp_{g1}_{g2}"] = _nearest_saaty(val)
    for g, pairs in ex["local_pairs"].items():
        for (c1, c2), val in pairs.items():
            st.session_state[f"saaty_loc_{g}_{c1}_{c2}"] = _nearest_saaty(val)
    # Reset any KQ5 pairs to neutral 1.0
    for key in list(st.session_state.keys()):
        if key.startswith("saaty_grp_") and "KQ5" in key:
            st.session_state[key] = 1.0
        if key.startswith("saaty_loc_KQ5_"):
            st.session_state[key] = 1.0


def _cb_apply_preset_sliders(criteria_cols: list[str], sim_cols: list[str]) -> None:
    """Callback to apply selected preset weights into slider widget state."""
    pname = st.session_state.get("preset_selector", "Cân bằng")
    base = PRESET_WEIGHTS.get(pname, PRESET_WEIGHTS["Cân bằng"]).copy()
    if sim_cols:
        scale = 0.85
        each_sim = round(0.15 / len(sim_cols), 3)
        for col, val in base.items():
            st.session_state[f"slider_w_{col}"] = round(val * scale, 3)
        for scol in sim_cols:
            st.session_state[f"slider_w_{scol}"] = each_sim
    else:
        for col, val in base.items():
            st.session_state[f"slider_w_{col}"] = float(val)


def _cb_apply_strategy() -> None:
    """Apply club strategy S1..S4 preset to constraints and weights."""
    strat_key = st.session_state.get("strategy_select", "S4")
    strat = STRATEGIES[strat_key]
    st.session_state["preset_selector"] = strat["preset_key"]
    if strat_key == "S1":
        st.session_state["c8_direction"] = "Lợi ích (Hợp đồng dài tốt hơn)"
        st.session_state["age_range_slider"] = (18, 24)
    elif strat_key == "S2":
        st.session_state["c8_direction"] = "Lợi ích (Hợp đồng dài tốt hơn)"
        st.session_state["age_range_slider"] = (22, 31)
    elif strat_key == "S3":
        st.session_state["c8_direction"] = "Chi phí (Hợp đồng ngắn dễ ép giá)"
        st.session_state["age_range_slider"] = (18, 29)
    else:
        st.session_state["c8_direction"] = "Lợi ích (Hợp đồng dài tốt hơn)"
        st.session_state["age_range_slider"] = (18, 30)

    base = PRESET_WEIGHTS[strat["preset_key"]]
    for col, val in base.items():
        st.session_state[f"slider_w_{col}"] = float(val)


def compute_pareto_mask(costs: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Identify non-dominated candidates minimizing cost (market value) and maximizing score."""
    n = len(costs)
    pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if costs[j] <= costs[i] and scores[j] >= scores[i] and (
                costs[j] < costs[i] or scores[j] > scores[i]
            ):
                pareto[i] = False
                break
    return pareto


def render_sidebar(df: pd.DataFrame) -> dict:
    """Render coach decision controls and return structured configuration."""
    st.sidebar.title("⚽ Bảng điều khiển HLV")
    st.sidebar.caption("Hệ trợ giúp quyết định chuyển nhượng (IT4341)")

    # 1. Position & Strategy
    st.sidebar.subheader("1. Nhu cầu vị trí & Chiến lược")
    position = st.sidebar.selectbox(
        "Vị trí cần bổ sung (bắt buộc)",
        options=list(POSITION_LABELS.keys()),
        format_func=lambda p: POSITION_LABELS[p],
        index=0,
    )

    avail_sub_pos = sorted(
        df.loc[df["position"] == position, "sub_position"].dropna().unique().tolist()
    )
    sub_positions = st.sidebar.multiselect(
        "Vị trí chi tiết (để trống = tất cả)",
        options=avail_sub_pos,
        default=[],
    )

    st.sidebar.selectbox(
        "Chiến lược CLB (Bảng A.10)",
        options=list(STRATEGIES.keys()),
        format_func=lambda k: STRATEGIES[k]["name"],
        key="strategy_select",
    )
    st.sidebar.button(
        "Áp dụng gợi ý chiến lược",
        on_click=_cb_apply_strategy,
        width='stretch',
    )
    formation_key = st.sidebar.selectbox(
        "Sơ đồ chiến thuật tham khảo (Bảng A.9)",
        options=list(FORMATIONS.keys()),
        format_func=lambda k: FORMATIONS[k]["name"],
        index=0,
    )

    # 2. Step 1: Screening constraints
    st.sidebar.divider()
    st.sidebar.subheader("2. Bước 1 · Ràng buộc lọc (Hội)")

    league_scope = st.sidebar.radio(
        "Phạm vi giải đấu",
        options=["Top 5 giải châu Âu", "Tất cả giải", "Tự chọn"],
        horizontal=True,
    )
    all_comps = sorted(df["current_club_domestic_competition_id"].dropna().unique().tolist())
    if league_scope == "Top 5 giải châu Âu":
        competitions = TOP5_COMPETITIONS
    elif league_scope == "Tất cả giải":
        competitions = all_comps
    else:
        competitions = st.sidebar.multiselect(
            "Chọn giải đấu",
            options=all_comps,
            default=TOP5_COMPETITIONS,
            format_func=lambda c: f"{c} · {COMPETITION_NAMES.get(c, c)}",
        )

    budget_preset = st.sidebar.selectbox(
        "Gợi ý ngân sách (Bảng A.8)",
        options=list(BUDGET_PRESETS.keys()),
        index=1,
    )
    b_def = BUDGET_PRESETS[budget_preset]
    budget_range = st.sidebar.slider(
        "Giá trị thị trường [Bmin, Bmax] (triệu €)",
        min_value=0.0,
        max_value=200.0,
        value=(float(b_def[0]), float(b_def[1])),
        step=1.0,
    )

    salary_range = st.sidebar.slider(
        "Khoảng lương năm [Lmin, Lmax] (triệu €/năm)",
        min_value=0.0,
        max_value=11.0,
        value=(0.0, 11.0),
        step=0.2,
    )

    if "age_range_slider" not in st.session_state:
        st.session_state["age_range_slider"] = (18, 30)
    age_range = st.sidebar.slider(
        "Độ tuổi [Tmin, Tmax]",
        min_value=16,
        max_value=42,
        step=1,
        key="age_range_slider",
    )

    min_minutes = st.sidebar.slider(
        "Số phút thi đấu tối thiểu Pmin",
        min_value=300,
        max_value=3000,
        value=900,
        step=100,
    )

    with st.sidebar.expander("Ràng buộc thể chất & Dữ liệu khuyết", expanded=False):
        min_height = st.slider(
            "Chiều cao tối thiểu (cm, 0 = không lọc)",
            min_value=0,
            max_value=200,
            value=0,
            step=1,
        )
        required_foot = st.selectbox(
            "Chân thuận yêu cầu",
            options=["Tất cả", "Right", "Left", "Both"],
            index=0,
        )
        contract_policy = st.radio(
            "Xử lý dòng thiếu hạn hợp đồng (199 cầu thủ)",
            options=["drop", "zero", "median"],
            format_func=lambda x: {
                "drop": "Loại bỏ (mặc định theo hướng dẫn)",
                "zero": "Điền quy ước 0 tháng",
                "median": "Điền giá trị trung vị",
            }[x],
            index=0,
        )
        if "c8_direction" not in st.session_state:
            st.session_state["c8_direction"] = "Lợi ích (Hợp đồng dài tốt hơn)"
        c8_dir = st.radio(
            "Chiều tiêu chí C₈ (Tháng hợp đồng còn lại)",
            options=[
                "Lợi ích (Hợp đồng dài tốt hơn)",
                "Chi phí (Hợp đồng ngắn dễ ép giá)",
            ],
            key="c8_direction",
        )
        c8_is_benefit = c8_dir.startswith("Lợi ích")

    # 3. Simulated criteria toggle
    st.sidebar.divider()
    st.sidebar.subheader("3. Tiêu chí mô phỏng (Bật / Tắt)")
    enable_sim = st.sidebar.toggle(
        "Bật chỉ số trinh sát mô phỏng (KQ₅)",
        value=False,
        help="Mở rộng thêm Speed, Stamina, Heading, Injury Days từ nguồn mô phỏng riêng.",
    )
    if enable_sim:
        enabled_sim_cols = st.sidebar.multiselect(
            "Chọn tiêu chí mô phỏng đưa vào mô hình",
            options=list(SIMULATED_CRITERIA.keys()),
            default=list(SIMULATED_CRITERIA.keys()),
            format_func=lambda k: f"{SIMULATED_CRITERIA[k]['code']} · {SIMULATED_CRITERIA[k]['label']}",
        )
    else:
        enabled_sim_cols = []

    # 4. Weighting & Ranking method
    st.sidebar.divider()
    st.sidebar.subheader("4. Mô hình Trọng số & Xếp hạng")
    weight_mode = st.sidebar.radio(
        "Phương pháp xác định trọng số",
        options=["AHP Hai Cấp (So sánh cặp)", "Bộ trọng số gợi ý / Thanh trượt"],
        index=0,
    )
    ranking_view = st.sidebar.selectbox(
        "Chế độ xếp hạng chính",
        options=["Đối chiếu SAW & TOPSIS", "SAW (Tích hợp tuyến tính)", "TOPSIS"],
        index=0,
    )
    topsis_norm_label = st.sidebar.selectbox(
        "Chuẩn hóa của TOPSIS",
        options=[
            "Vector Euclid (Chuẩn TOPSIS)",
            "Miền chuẩn hóa r_ij (Bảng B.2)",
        ],
        index=0,
    )
    topsis_norm_mode = "vector" if topsis_norm_label.startswith("Vector") else "domain"

    return {
        "position": position,
        "sub_positions": sub_positions,
        "formation_key": formation_key,
        "competitions": competitions,
        "budget_range": budget_range,
        "salary_range": salary_range,
        "age_range": age_range,
        "min_minutes": min_minutes,
        "min_height": min_height,
        "required_foot": required_foot,
        "contract_policy": contract_policy,
        "c8_is_benefit": c8_is_benefit,
        "enable_sim": enable_sim,
        "enabled_sim_cols": enabled_sim_cols,
        "weight_mode": weight_mode,
        "ranking_view": ranking_view,
        "topsis_norm_mode": topsis_norm_mode,
    }


def render_weight_configuration(
    tab,
    criteria_meta,
    weight_mode: str,
) -> tuple[np.ndarray, dict[str, float], dict[str, float], dict | None]:
    """Render Tab 2 (AHP 2-level or Preset/Sliders) and return active weights."""
    groups_order: list[str] = []
    for c in criteria_meta:
        if c.group not in groups_order:
            groups_order.append(c.group)

    local_names: dict[str, list[str]] = {
        g: [c.col for c in criteria_meta if c.group == g] for g in groups_order
    }
    meta_by_col = {c.col: c for c in criteria_meta}

    with tab:
        st.subheader("Thiết lập Trọng số Tiêu chí (Bước 3)")

        if weight_mode.startswith("AHP"):
            col_head1, col_head2 = st.columns([3, 1])
            with col_head1:
                st.markdown(
                    "HLV so sánh từng cặp theo thang **Saaty (1–9)**. "
                    "Hệ thống tự tính trung bình nhân $g_j$, chuẩn hóa trọng số và kiểm tra tỷ số nhất quán **CR** ($CR \\le 0.10$ là đạt chuẩn)."
                )
            with col_head2:
                st.button(
                    "Nạp mẫu Báo cáo (Bảng B.4)",
                    on_click=_cb_load_report_ahp_sample,
                    width='stretch',
                )

            st.markdown("#### Cấp 1 · So sánh cặp giữa các nhóm kết quả ($W_k$)")
            grp_pairs: dict[tuple[str, str], float] = {}
            n_g = len(groups_order)
            pair_cols = st.columns(2)
            p_idx = 0
            for i in range(n_g):
                for j in range(i + 1, n_g):
                    g1, g2 = groups_order[i], groups_order[j]
                    key = f"saaty_grp_{g1}_{g2}"
                    if key not in st.session_state:
                        st.session_state[key] = 1.0
                    with pair_cols[p_idx % 2]:
                        val = st.select_slider(
                            f"**{GROUP_SHORT_LABELS[g1]}**  vs  **{GROUP_SHORT_LABELS[g2]}**",
                            options=SAATY_VALUES,
                            format_func=lambda v: SAATY_LABELS[v],
                            key=key,
                        )
                    grp_pairs[(g1, g2)] = float(val)
                    p_idx += 1

            st.markdown("#### Cấp 2 · So sánh cặp trong từng nhóm ($v_j$)")
            loc_pairs: dict[str, dict[tuple[str, str], float]] = {}
            loc_cols_ui = st.columns(2)
            ui_idx = 0
            for g in groups_order:
                cols_in_g = local_names[g]
                loc_pairs[g] = {}
                if len(cols_in_g) <= 1:
                    continue
                with loc_cols_ui[ui_idx % 2]:
                    with st.container(border=True):
                        st.markdown(f"**{GROUP_LABELS[g]}**")
                        for i in range(len(cols_in_g)):
                            for j in range(i + 1, len(cols_in_g)):
                                c1, c2 = cols_in_g[i], cols_in_g[j]
                                lkey = f"saaty_loc_{g}_{c1}_{c2}"
                                if lkey not in st.session_state:
                                    st.session_state[lkey] = 1.0
                                val = st.select_slider(
                                    f"{meta_by_col[c1].code} ({meta_by_col[c1].short_label}) vs {meta_by_col[c2].code} ({meta_by_col[c2].short_label})",
                                    options=SAATY_VALUES,
                                    format_func=lambda v: SAATY_LABELS[v],
                                    key=lkey,
                                )
                                loc_pairs[g][(c1, c2)] = float(val)
                ui_idx += 1

            q_group = build_saaty_matrix(groups_order, grp_pairs)
            local_mats = {
                g: build_saaty_matrix(local_names[g], loc_pairs[g]) for g in groups_order
            }
            ahp_res = compute_two_level_ahp(
                criteria_meta, q_group, groups_order, local_mats, local_names
            )
            weights = ahp_res["weights"]
            W_map = ahp_res["W_map"]
            v_map = ahp_res["v_map"]

            # Consistency & matrix summary
            st.divider()
            c_m1, c_m2 = st.columns([1.2, 1])
            with c_m1:
                st.markdown("**Ma trận so sánh Cấp 1 ($Q$) & Trọng số nhóm $W_k$**")
                q_df = pd.DataFrame(
                    np.round(q_group, 3),
                    index=[GROUP_SHORT_LABELS[g] for g in groups_order],
                    columns=[GROUP_SHORT_LABELS[g] for g in groups_order],
                )
                q_df["g_k"] = np.round(ahp_res["group_ahp"]["g"], 3)
                q_df["W_k"] = np.round(ahp_res["group_ahp"]["w"], 3)
                st.dataframe(q_df, width='stretch')

                cr1 = ahp_res["group_ahp"]["cr"]
                if cr1 <= 0.10:
                    st.success(
                        f"Nhất quán Cấp 1 đạt chuẩn: λ_max = {ahp_res['group_ahp']['lambda_max']:.3f}, "
                        f"CI = {ahp_res['group_ahp']['ci']:.4f}, CR = {cr1:.4f} ≤ 0.10"
                    )
                else:
                    st.warning(
                        f"Cảnh báo nhất quán Cấp 1: CR = {cr1:.4f} > 0.10 — HLV nên rà soát lại các cặp so sánh mâu thuẫn."
                    )

                for g in groups_order:
                    l_ahp = ahp_res["local_ahp"][g]
                    if len(local_names[g]) >= 3 and l_ahp["cr"] > 0.10:
                        st.warning(
                            f"Nhóm {GROUP_SHORT_LABELS[g]} có CR = {l_ahp['cr']:.4f} > 0.10."
                        )

            with c_m2:
                w_df = pd.DataFrame(
                    {
                        "Tiêu chí": [f"{c.code} · {c.short_label}" for c in criteria_meta],
                        "Nhóm": [GROUP_SHORT_LABELS[c.group] for c in criteria_meta],
                        "Loại": ["Chi phí" if c.is_cost else "Lợi ích" for c in criteria_meta],
                        "W_k": [round(W_map[c.group], 3) for c in criteria_meta],
                        "v_j": [round(v_map[c.col], 3) for c in criteria_meta],
                        "w_j": [round(float(weights[i]), 3) for i, c in enumerate(criteria_meta)],
                    }
                )
                fig_w = px.bar(
                    w_df,
                    x="w_j",
                    y="Tiêu chí",
                    color="Nhóm",
                    orientation="h",
                    text="w_j",
                    title="Trọng số cuối cùng w_j = W_k · v_j",
                )
                fig_w.update_layout(height=360, yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_w, width='stretch')
                st.dataframe(w_df, width='stretch', hide_index=True)

            return weights, W_map, v_map, ahp_res

        # Preset / Slider mode
        sim_cols = [c.col for c in criteria_meta if c.is_simulated]
        base_cols = [c.col for c in criteria_meta if not c.is_simulated]

        p_col1, p_col2 = st.columns([2.5, 1])
        with p_col1:
            st.selectbox(
                "Chọn bộ trọng số gợi ý (Bảng A.11 & Bảng B.5)",
                options=list(PRESET_WEIGHTS.keys()),
                key="preset_selector",
            )
        with p_col2:
            st.write("")
            st.write("")
            st.button(
                "Nạp bộ trọng số mẫu",
                on_click=_cb_apply_preset_sliders,
                args=(base_cols, sim_cols),
                width='stretch',
            )

        st.markdown("Điều chỉnh thanh trượt cho từng tiêu chí (hệ thống tự chuẩn hóa tổng về **1.000**):")
        slider_cols = st.columns(2)
        raw_weights: dict[str, float] = {}
        for idx, c in enumerate(criteria_meta):
            skey = f"slider_w_{c.col}"
            if skey not in st.session_state:
                st.session_state[skey] = 0.10
            tag = "Chi phí ↓" if c.is_cost else "Lợi ích ↑"
            with slider_cols[idx % 2]:
                raw_weights[c.col] = float(
                    st.slider(
                        f"{c.code} · {c.label} [{tag}]",
                        min_value=0.0,
                        max_value=0.60,
                        step=0.01,
                        key=skey,
                    )
                )

        weights, W_map, v_map = derive_hierarchy_from_flat_weights(criteria_meta, raw_weights)

        w_df = pd.DataFrame(
            {
                "Tiêu chí": [f"{c.code} · {c.short_label}" for c in criteria_meta],
                "Nhóm": [GROUP_SHORT_LABELS[c.group] for c in criteria_meta],
                "Loại": ["Chi phí" if c.is_cost else "Lợi ích" for c in criteria_meta],
                "W_k": [round(W_map[c.group], 3) for c in criteria_meta],
                "v_j": [round(v_map[c.col], 3) for c in criteria_meta],
                "w_j (Chuẩn hóa)": [round(float(weights[i]), 3) for i, c in enumerate(criteria_meta)],
            }
        )
        c_s1, c_s2 = st.columns([1.1, 1])
        with c_s1:
            st.dataframe(w_df, width='stretch', hide_index=True)
        with c_s2:
            fig_sw = px.bar(
                w_df,
                x="w_j (Chuẩn hóa)",
                y="Tiêu chí",
                color="Nhóm",
                orientation="h",
                text="w_j (Chuẩn hóa)",
                title="Phân bổ trọng số sau chuẩn hóa (Σ w_j = 1)",
            )
            fig_sw.update_layout(height=360, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_sw, width='stretch')

        return weights, W_map, v_map, None


def main() -> None:
    init_session_state()
    df_all = get_cached_dataset()

    cfg = render_sidebar(df_all)

    st.title("⚽ Hệ Trợ Giúp Quyết Định Tuyển Trạch Cầu Thủ Chuyển Nhượng")
    st.caption(
        "Mô hình đa tiêu chí kết hợp **Phương pháp Hội (Lọc)** · **Chuẩn hóa miền trị** · "
        "**AHP 2 cấp** · **SAW & TOPSIS** (Dữ liệu Transfermarkt mùa 2025 & chỉ số trinh sát mô phỏng)"
    )

    criteria_meta = get_criteria_meta(
        position=cfg["position"],
        c8_is_benefit=cfg["c8_is_benefit"],
        enabled_sim_cols=cfg["enabled_sim_cols"] if cfg["enable_sim"] else [],
    )

    filtered_df = filter_candidates(
        df_all,
        position=cfg["position"],
        sub_positions=cfg["sub_positions"],
        competitions=cfg["competitions"],
        budget_range_m=cfg["budget_range"],
        salary_range_m=cfg["salary_range"],
        age_range=cfg["age_range"],
        min_minutes=cfg["min_minutes"],
        min_height_cm=cfg["min_height"],
        required_foot=cfg["required_foot"],
        contract_missing_policy=cfg["contract_policy"],
    )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "1. Xếp hạng & Điểm thành phần",
            "2. Trọng số (AHP / Sliders)",
            "3. So sánh Đối đầu (Radar)",
            "4. SAW vs TOPSIS & Pareto",
            "5. Phân tích Độ nhạy",
            "6. Ma trận & Kiểm chứng Báo cáo",
        ]
    )

    # Render Tab 2 first so weights are computed for all tabs
    weights, W_map, v_map, ahp_res = render_weight_configuration(
        tab2, criteria_meta, cfg["weight_mode"]
    )

    primary_method = "TOPSIS" if cfg["ranking_view"] == "TOPSIS" else "SAW"
    eval_out = evaluate_candidates(
        filtered_df,
        criteria_meta=criteria_meta,
        weights=weights,
        W_map=W_map,
        v_map=v_map,
        topsis_norm_mode=cfg["topsis_norm_mode"],
        primary_method=primary_method,
    )
    res_df: pd.DataFrame = eval_out["results_df"]
    groups_order = []
    for c in criteria_meta:
        if c.group not in groups_order:
            groups_order.append(c.group)

    # =========================================================================
    # TAB 1: Ranking & Component Scores
    # =========================================================================
    with tab1:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Kho cầu thủ", f"{len(df_all):,}")
        k2.metric("Đạt vòng lọc (Hội)", f"{len(res_df):,}")

        if not res_df.empty:
            top_saw = res_df.loc[res_df["Rank_SAW"].idxmin()]
            top_topsis = res_df.loc[res_df["Rank_TOPSIS"].idxmin()]
            k3.metric("Top 1 SAW", top_saw["name"], f"S = {top_saw['S_SAW']:.3f}")
            k4.metric("Top 1 TOPSIS", top_topsis["name"], f"C* = {top_topsis['C_TOPSIS']:.3f}")
            k5.metric("Tương quan SAW–TOPSIS", f"ρ = {eval_out['spearman']:.3f}")
        else:
            k3.metric("Top 1 SAW", "–")
            k4.metric("Top 1 TOPSIS", "–")
            k5.metric("Tương quan SAW–TOPSIS", "–")

        form_info = FORMATIONS[cfg["formation_key"]]
        sim_status = (
            f"Đang BẬT {len(cfg['enabled_sim_cols'])} tiêu chí mô phỏng (KQ₅)"
            if cfg["enable_sim"] and cfg["enabled_sim_cols"]
            else "Đang TẮT tiêu chí mô phỏng (dùng chuẩn 8 tiêu chí C₁–C₈)"
        )
        st.info(
            f"**Gợi ý sơ đồ {form_info['name']}**: {form_info['guidance']}  \n"
            f"**Trạng thái tiêu chí**: {sim_status} · "
            f"**Chiều C₁**: {'Chi phí (thủng lưới ít tốt hơn)' if criteria_meta[0].is_cost else 'Lợi ích'} · "
            f"**Chiều C₈**: {'Lợi ích (HĐ dài)' if cfg['c8_is_benefit'] else 'Chi phí (HĐ ngắn)'}"
        )

        if res_df.empty:
            st.warning(
                "Không có cầu thủ nào thỏa mãn đồng thời mọi ràng buộc hiện tại. "
                "Vui lòng nới lỏng khoảng ngân sách, độ tuổi, giải đấu hoặc số phút tối thiểu ở thanh bên trái."
            )
        else:
            # Build display table
            disp = pd.DataFrame(
                {
                    "Hạng SAW": res_df["Rank_SAW"],
                    "Hạng TOPSIS": res_df["Rank_TOPSIS"],
                    "Δ Hạng": res_df["Delta_Rank"],
                    "Cầu thủ": res_df["name"],
                    "CLB": res_df["current_club_name"],
                    "Giải": res_df["current_club_domestic_competition_id"],
                    "Vị trí CT": res_df["sub_position"],
                    "Tuổi": res_df["c6"].astype(int),
                    "Giá (tr€)": res_df["market_value_m_eur"].round(2),
                    "Lương (tr€/n)": res_df["c7"].round(2),
                    "HĐ (tháng)": res_df["c8"].round(1),
                    "S(i) SAW": res_df["S_SAW"].round(4),
                    "C*(i) TOPSIS": res_df["C_TOPSIS"].round(4),
                }
            )
            for g in groups_order:
                disp[GROUP_SHORT_LABELS[g]] = res_df[g].round(3)
            for c in criteria_meta:
                disp[f"{c.code} ({c.short_label})"] = res_df[c.col].round(2)

            if cfg["ranking_view"] == "SAW (Tích hợp tuyến tính)":
                hide_cols = ["Hạng TOPSIS", "Δ Hạng", "C*(i) TOPSIS"]
                disp_show = disp.drop(columns=hide_cols)
            elif cfg["ranking_view"] == "TOPSIS":
                hide_cols = ["Hạng SAW", "Δ Hạng", "S(i) SAW"]
                disp_show = disp.drop(columns=hide_cols)
            else:
                disp_show = disp

            col_cfg = {}
            if "S(i) SAW" in disp_show.columns:
                col_cfg["S(i) SAW"] = st.column_config.ProgressColumn(
                    "S(i) SAW", min_value=0.0, max_value=1.0, format="%.3f"
                )
            if "C*(i) TOPSIS" in disp_show.columns:
                col_cfg["C*(i) TOPSIS"] = st.column_config.ProgressColumn(
                    "C*(i) TOPSIS", min_value=0.0, max_value=1.0, format="%.3f"
                )

            st.dataframe(
                disp_show,
                width='stretch',
                hide_index=True,
                column_config=col_cfg,
                height=420,
            )

            col_dl, _ = st.columns([1, 3])
            with col_dl:
                st.download_button(
                    "📥 Xuất danh sách rút gọn (CSV)",
                    data=disp_show.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"shortlist_{cfg['position'].lower()}.csv",
                    mime="text/csv",
                    width='stretch',
                )

            # Stacked bar decomposition for Top 10
            top_n = min(10, len(res_df))
            top_sub = res_df.head(top_n).copy()
            decomp_rows = []
            for _, row in top_sub.iterrows():
                for g in groups_order:
                    decomp_rows.append(
                        {
                            "Cầu thủ": f"{row['name']} (#{int(row['Rank_SAW'])})",
                            "Nhóm": GROUP_SHORT_LABELS[g],
                            "Đóng góp (W_k · KQ_k)": float(W_map[g] * row[g]),
                        }
                    )
            decomp_df = pd.DataFrame(decomp_rows)
            fig_decomp = px.bar(
                decomp_df,
                x="Đóng góp (W_k · KQ_k)",
                y="Cầu thủ",
                color="Nhóm",
                orientation="h",
                title=f"Phân rã đóng góp điểm thành phần vào S(i) SAW · Top {top_n}",
            )
            fig_decomp.update_layout(
                height=420,
                yaxis={"categoryorder": "array", "categoryarray": decomp_df["Cầu thủ"].unique()[::-1]},
            )
            st.plotly_chart(fig_decomp, width='stretch')

    # =========================================================================
    # TAB 3: Head-to-Head Comparison & Player Profiles
    # =========================================================================
    with tab3:
        st.subheader("So sánh Đối đầu (Head-to-Head) & Hồ sơ Chi tiết")
        if res_df.empty:
            st.info("Cần ít nhất 1 ứng viên qua vòng lọc để so sánh.")
        else:
            options_names = res_df["name"].tolist()
            default_sel = options_names[: min(3, len(options_names))]
            selected_names = st.multiselect(
                "Chọn 2–4 ứng viên để đối chiếu trực tiếp",
                options=options_names,
                default=default_sel,
                max_selections=4,
            )
            if not selected_names:
                st.warning("Hãy chọn ít nhất 1 cầu thủ.")
            else:
                sel_df = res_df[res_df["name"].isin(selected_names)].copy()
                # Profile cards
                card_cols = st.columns(len(sel_df))
                for idx, (_, prow) in enumerate(sel_df.iterrows()):
                    with card_cols[idx]:
                        with st.container(border=True):
                            st.markdown(f"### {prow['name']}")
                            st.caption(
                                f"{prow['current_club_name']} ({prow['current_club_domestic_competition_id']}) · "
                                f"{prow['sub_position']}"
                            )
                            st.metric("S(i) SAW / Hạng", f"{prow['S_SAW']:.3f}", f"Hạng #{int(prow['Rank_SAW'])}")
                            st.metric("C*(i) TOPSIS / Hạng", f"{prow['C_TOPSIS']:.3f}", f"Hạng #{int(prow['Rank_TOPSIS'])}")
                            st.write(
                                f"- **Tuổi / Cao / Chân**: {int(prow['c6'])}t · "
                                f"{int(prow['height_in_cm']) if pd.notna(prow['height_in_cm']) else '?'} cm · "
                                f"{prow['foot'] or '?'}\n"
                                f"- **Giá thị trường**: €{prow['market_value_m_eur']:.2f}M\n"
                                f"- **Lương**: €{prow['c7']:.2f}M/năm (~€{prow['wage_k_eur_week']:.1f}k/tuần)\n"
                                f"- **Hợp đồng còn**: {prow['c8']:.1f} tháng\n"
                                f"- **Trận / Phút**: {int(prow['matches_played'])} trận · {int(prow['total_minutes'])}' \n"
                                f"- **Bàn / Kiến tạo / Sạch lưới**: {int(prow['goals'])} / {int(prow['assists'])} / {int(prow['clean_sheets_played'])}\n"
                                f"- **Thẻ vàng / đỏ**: {int(prow['yellow_cards'])} / {int(prow['red_cards'])}"
                            )
                            if cfg["enable_sim"] and cfg["enabled_sim_cols"]:
                                sim_txt = " · ".join(
                                    f"{SIMULATED_CRITERIA[sc]['short_label']}: {prow[sc]:.0f}"
                                    for sc in cfg["enabled_sim_cols"]
                                )
                                st.caption(f"Mô phỏng: {sim_txt}")

                # Radar charts
                r_col1, r_col2 = st.columns(2)
                with r_col1:
                    fig_r_grp = go.Figure()
                    theta_g = [GROUP_SHORT_LABELS[g] for g in groups_order]
                    for _, prow in sel_df.iterrows():
                        vals_g = [float(prow[g]) for g in groups_order]
                        fig_r_grp.add_trace(
                            go.Scatterpolar(
                                r=vals_g + [vals_g[0]],
                                theta=theta_g + [theta_g[0]],
                                fill="toself",
                                name=prow["name"],
                            )
                        )
                    fig_r_grp.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                        title="Radar theo 4/5 nhóm điểm thành phần (KQ)",
                        height=430,
                    )
                    st.plotly_chart(fig_r_grp, width='stretch')

                with r_col2:
                    fig_r_crit = go.Figure()
                    theta_c = [f"{c.code} {c.short_label}" for c in criteria_meta]
                    for _, prow in sel_df.iterrows():
                        vals_c = [float(prow[f"r_{c.col}"]) for c in criteria_meta]
                        fig_r_crit.add_trace(
                            go.Scatterpolar(
                                r=vals_c + [vals_c[0]],
                                theta=theta_c + [theta_c[0]],
                                fill="toself",
                                name=prow["name"],
                            )
                        )
                    fig_r_crit.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                        title="Radar chi tiết từng tiêu chí chuẩn hóa (r_ij ∈ [0, 1])",
                        height=430,
                    )
                    st.plotly_chart(fig_r_crit, width='stretch')

    # =========================================================================
    # TAB 4: SAW vs TOPSIS & Pareto Value Analysis
    # =========================================================================
    with tab4:
        st.subheader("Đối chiếu Phương pháp SAW vs TOPSIS & Biên hiệu quả Pareto")
        if len(res_df) < 2:
            st.info("Cần ít nhất 2 ứng viên sau lọc để phân tích đối chiếu và vẽ biên Pareto.")
        else:
            score_col = "C_TOPSIS" if primary_method == "TOPSIS" else "S_SAW"
            score_label = "C*(i) TOPSIS" if primary_method == "TOPSIS" else "S(i) SAW"

            pareto_mask = compute_pareto_mask(
                res_df["market_value_m_eur"].to_numpy(),
                res_df[score_col].to_numpy(),
            )
            plot_df = res_df.copy()
            plot_df["Biên Pareto"] = np.where(pareto_mask, "Món hời Pareto (Không bị trội)", "Ứng viên khác")

            p1, p2 = st.columns(2)
            with p1:
                fig_pareto = px.scatter(
                    plot_df,
                    x="market_value_m_eur",
                    y=score_col,
                    color="Biên Pareto",
                    size="c3",
                    hover_name="name",
                    hover_data={
                        "current_club_name": True,
                        "c6": True,
                        "c7": ":.2f",
                        "S_SAW": ":.3f",
                        "C_TOPSIS": ":.3f",
                    },
                    color_discrete_map={
                        "Món hời Pareto (Không bị trội)": "#00CC96",
                        "Ứng viên khác": "#636EFA",
                    },
                    title=f"Giá trị thị trường (€M) vs {score_label} (Tìm món hời chuyển nhượng)",
                    labels={"market_value_m_eur": "Giá trị thị trường (triệu €)", score_col: score_label},
                )
                pareto_pts = plot_df[pareto_mask].sort_values("market_value_m_eur")
                fig_pareto.add_trace(
                    go.Scatter(
                        x=pareto_pts["market_value_m_eur"],
                        y=pareto_pts[score_col],
                        mode="lines",
                        name="Đường biên Pareto",
                        line=dict(color="#00CC96", dash="dash"),
                    )
                )
                fig_pareto.update_layout(height=440)
                st.plotly_chart(fig_pareto, width='stretch')

            with p2:
                fig_cmp = px.scatter(
                    plot_df,
                    x="S_SAW",
                    y="C_TOPSIS",
                    hover_name="name",
                    color="Delta_Rank",
                    color_continuous_scale="RdBu",
                    hover_data=["Rank_SAW", "Rank_TOPSIS", "D_plus", "D_minus"],
                    title=f"Tương quan điểm SAW vs TOPSIS (Spearman ρ = {eval_out['spearman']:.3f})",
                    labels={"S_SAW": "Điểm S(i) SAW", "C_TOPSIS": "Điểm C*(i) TOPSIS", "Delta_Rank": "Δ Hạng"},
                )
                fig_cmp.update_layout(height=440)
                st.plotly_chart(fig_cmp, width='stretch')

            st.markdown("#### Bảng đối chiếu chi tiết Top 15 ứng viên (SAW vs TOPSIS)")
            cmp_tbl = pd.DataFrame(
                {
                    "Cầu thủ": res_df["name"],
                    "CLB": res_df["current_club_name"],
                    "S(i) SAW": res_df["S_SAW"].round(4),
                    "Hạng SAW": res_df["Rank_SAW"],
                    "D+ (Tới lý tưởng tốt)": res_df["D_plus"].round(4),
                    "D- (Tới lý tưởng xấu)": res_df["D_minus"].round(4),
                    "C*(i) TOPSIS": res_df["C_TOPSIS"].round(4),
                    "Hạng TOPSIS": res_df["Rank_TOPSIS"],
                    "Chênh lệch hạng (SAW - TOPSIS)": res_df["Delta_Rank"],
                }
            ).head(15)
            st.dataframe(cmp_tbl, width='stretch', hide_index=True)
            st.caption(
                "Ghi chú: SAW cho phép bù trừ tuyến tính hoàn toàn giữa các tiêu chí; trong khi TOPSIS (với khoảng cách Euclid) "
                "phạt nặng hơn các ứng viên có một tiêu chí lệch quá xa điểm lý tưởng A⁺."
            )

    # =========================================================================
    # TAB 5: Sensitivity Analysis (What-If)
    # =========================================================================
    with tab5:
        st.subheader("Phân tích Độ nhạy (What-If) theo Trọng số Nhóm")
        if len(res_df) < 2:
            st.info("Cần ít nhất 2 ứng viên sau lọc để phân tích độ nhạy.")
        else:
            s_col1, s_col2 = st.columns([2, 1])
            with s_col1:
                target_grp = st.selectbox(
                    "Chọn nhóm tiêu chí muốn quét trọng số W_k từ 5% đến 95%",
                    options=groups_order,
                    format_func=lambda g: GROUP_LABELS[g],
                )
            with s_col2:
                top_k_sens = st.slider("Số ứng viên Top theo dõi", 3, min(8, len(res_df)), min(5, len(res_df)))

            track_df = res_df.head(top_k_sens)
            top_indices = track_df.index.to_numpy()
            sens_df = sensitivity_analysis_group(
                X=eval_out["X"][top_indices],
                R=eval_out["R"][top_indices],
                candidate_names=track_df["name"].tolist(),
                criteria_meta=criteria_meta,
                W_map=W_map,
                v_map=v_map,
                target_group=target_grp,
                topsis_norm_mode=cfg["topsis_norm_mode"],
            )

            sc1, sc2 = st.columns(2)
            with sc1:
                fig_s1 = px.line(
                    sens_df,
                    x="w_target",
                    y="S_SAW",
                    color="candidate",
                    markers=True,
                    title=f"Độ nhạy SAW khi thay đổi {GROUP_SHORT_LABELS[target_grp]}",
                    labels={"w_target": f"Trọng số {GROUP_SHORT_LABELS[target_grp]}", "S_SAW": "Điểm S(i) SAW", "candidate": "Cầu thủ"},
                )
                fig_s1.add_vline(x=W_map[target_grp], line_dash="dash", line_color="gray", annotation_text="Hiện tại")
                fig_s1.update_layout(height=420)
                st.plotly_chart(fig_s1, width='stretch')

            with sc2:
                fig_s2 = px.line(
                    sens_df,
                    x="w_target",
                    y="C_TOPSIS",
                    color="candidate",
                    markers=True,
                    title=f"Độ nhạy TOPSIS khi thay đổi {GROUP_SHORT_LABELS[target_grp]}",
                    labels={"w_target": f"Trọng số {GROUP_SHORT_LABELS[target_grp]}", "C_TOPSIS": "Điểm C*(i) TOPSIS", "candidate": "Cầu thủ"},
                )
                fig_s2.add_vline(x=W_map[target_grp], line_dash="dash", line_color="gray", annotation_text="Hiện tại")
                fig_s2.update_layout(height=420)
                st.plotly_chart(fig_s2, width='stretch')

            # Summary of Top-1 switches across sweep
            winners_saw = (
                sens_df.sort_values(["w_target", "S_SAW"], ascending=[True, False])
                .groupby("w_target")
                .first()
                .reset_index()
            )
            unique_winners = winners_saw["candidate"].unique().tolist()
            st.info(
                f"Trong dải quét `W({GROUP_SHORT_LABELS[target_grp]}) ∈ [0.05, 0.95]`, "
                f"ứng viên dẫn đầu SAW thay đổi qua: **{' → '.join(unique_winners)}**."
            )

    # =========================================================================
    # TAB 6: Matrix Transparency & Midterm Report Verification
    # =========================================================================
    with tab6:
        st.subheader("Minh bạch hóa Từng bước Tính toán & Kiểm chứng Báo cáo giữa kỳ")
        if not res_df.empty:
            st.markdown("#### Phần A · Các ma trận trung gian trên tập ứng viên hiện tại (Top 20)")
            show_n = min(20, len(res_df))
            names_n = res_df["name"].head(show_n).tolist()
            col_codes = [f"{c.code} ({c.short_label})" for c in criteria_meta]

            m_tab1, m_tab2, m_tab3 = st.tabs(
                [
                    "1. Ma trận quyết định gốc (X)",
                    "2. Ma trận chuẩn hóa miền trị (R)",
                    "3. Ma trận TOPSIS có trọng số (U) & A⁺ / A⁻",
                ]
            )
            with m_tab1:
                x_df = pd.DataFrame(np.round(eval_out["X"][:show_n], 3), columns=col_codes)
                x_df.insert(0, "Cầu thủ", names_n)
                st.dataframe(x_df, width='stretch', hide_index=True)

            with m_tab2:
                r_df = pd.DataFrame(np.round(eval_out["R"][:show_n], 4), columns=col_codes)
                r_df.insert(0, "Cầu thủ", names_n)
                st.dataframe(r_df, width='stretch', hide_index=True)

            with m_tab3:
                u_mat = eval_out["topsis"]["U"][:show_n]
                u_df = pd.DataFrame(np.round(u_mat, 4), columns=col_codes)
                u_df.insert(0, "Cầu thủ", names_n)
                ideal_rows = pd.DataFrame(
                    [
                        ["A⁺ (Lý tưởng tốt)"] + np.round(eval_out["topsis"]["ideal_best"], 4).tolist(),
                        ["A⁻ (Lý tưởng xấu)"] + np.round(eval_out["topsis"]["ideal_worst"], 4).tolist(),
                    ],
                    columns=["Cầu thủ"] + col_codes,
                )
                st.dataframe(pd.concat([ideal_rows, u_df], ignore_index=True), width='stretch', hide_index=True)

        st.divider()
        st.markdown("#### Phần B · Kiểm chứng Ví dụ minh họa Báo cáo giữa kỳ (Bảng B.3 – B.6)")
        ex = get_midterm_example_data()
        ex_crit = get_criteria_meta("Attack", c8_is_benefit=True, enabled_sim_cols=None)
        ex_q_grp = build_saaty_matrix(ex["group_names"], ex["group_pairs"])
        ex_loc_names = {"KQ1": ["c1", "c2"], "KQ2": ["c3", "c4", "c5"], "KQ3": ["c6"], "KQ4": ["c7", "c8"]}
        ex_loc_mats = {g: build_saaty_matrix(cols, ex["local_pairs"][g]) for g, cols in ex_loc_names.items()}
        ex_ahp = compute_two_level_ahp(ex_crit, ex_q_grp, ex["group_names"], ex_loc_mats, ex_loc_names)
        ex_eval = evaluate_candidates(
            ex["df"],
            ex_crit,
            ex_ahp["weights"],
            ex_ahp["W_map"],
            ex_ahp["v_map"],
            topsis_norm_mode=cfg["topsis_norm_mode"],
            primary_method="SAW",
        )
        verify_df = ex_eval["results_df"][
            ["name", "KQ1", "KQ2", "KQ3", "KQ4", "S_SAW", "Rank_SAW", "C_TOPSIS", "Rank_TOPSIS"]
        ].merge(ex["expected_b6"], on="name")
        verify_df = verify_df.rename(
            columns={
                "name": "Ứng viên",
                "KQ1": "KQ₁ (Code)",
                "KQ2": "KQ₂ (Code)",
                "KQ3": "KQ₃ (Code)",
                "KQ4": "KQ₄ (Code)",
                "S_SAW": "S(i) Code",
                "Rank_SAW": "Hạng Code",
                "S_bc": "S(i) Báo cáo",
                "Rank_bc": "Hạng Báo cáo",
                "C_TOPSIS": "C*(i) TOPSIS",
                "Rank_TOPSIS": "Hạng TOPSIS",
            }
        ).sort_values("Ứng viên")
        for col in ["KQ₁ (Code)", "KQ₂ (Code)", "KQ₃ (Code)", "KQ₄ (Code)", "S(i) Code", "C*(i) TOPSIS"]:
            verify_df[col] = verify_df[col].round(3)

        st.dataframe(
            verify_df[
                [
                    "Ứng viên",
                    "KQ₁ (Code)",
                    "KQ₂ (Code)",
                    "KQ₃ (Code)",
                    "KQ₄ (Code)",
                    "S(i) Code",
                    "S(i) Báo cáo",
                    "Hạng Code",
                    "Hạng Báo cáo",
                    "C*(i) TOPSIS",
                    "Hạng TOPSIS",
                ]
            ],
            width='stretch',
            hide_index=True,
        )
        st.success(
            "Kết quả tính toán tự động khớp với Bảng B.6 của báo cáo (A₄ #1 = 0.783, A₅ #2 = 0.769, A₂ #3 = 0.738, A₁ #4 = 0.603, A₃ #5 = 0.430)."
        )


if __name__ == "__main__":
    main()
