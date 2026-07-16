import pandas as pd
import streamlit as st

# =========================================================
# 페이지 설정
# =========================================================
st.set_page_config(
    page_title="카드거래 이상탐지 대시보드",
    page_icon="💳",
    layout="wide",
)

st.title("💳 카드거래 이상탐지 대시보드")
st.write(
    "AIHub 카드거래 데이터를 분석해 **전체 거래의 3.69%에 해당하는 이상거래가 "
    "어떤 특징을 보이는지** 탐색하는 프로젝트입니다."
)
st.info(
    "배포 환경에서는 원본 대용량 CSV 대신 노트북에서 계산한 집계 결과를 사용합니다. "
    "이 페이지는 분석 결과를 설명하는 포트폴리오용 대시보드이며, "
    "실시간 금융 탐지 서비스가 아닙니다."
)

# =========================================================
# 분석 결과 데이터
# =========================================================
TOTAL = 1_735_885
NORMAL = 1_671_878
FRAUD = 64_007
FRAUD_RATE = 3.69

target_df = pd.DataFrame(
    {
        "거래 유형": ["정상거래", "이상거래"],
        "거래 건수": [NORMAL, FRAUD],
        "비율(%)": [96.31, 3.69],
    }
).set_index("거래 유형")

amount_df = pd.DataFrame(
    {
        "거래 유형": ["정상거래", "이상거래"],
        "평균 승인금액(원)": [24_927.89, 1_045_139.0],
        "중앙값(원)": [9_000.0, 1_360_000.0],
        "최댓값(원)": [2_601_000, 2_812_000],
    }
).set_index("거래 유형")

hour_df = pd.DataFrame(
    {
        "승인시간대": list(range(24)),
        "전체거래건수": [
            2004,
            53,
            44,
            12,
            6,
            1,
            133,
            807,
            17785,
            82386,
            39792,
            159760,
            255451,
            185333,
            86995,
            177789,
            161408,
            131528,
            174658,
            67552,
            110541,
            46274,
            29471,
            6102,
        ],
        "이상거래건수": [
            48,
            1,
            0,
            0,
            0,
            0,
            11,
            27,
            393,
            6436,
            2648,
            7478,
            4758,
            5333,
            3613,
            5065,
            9009,
            5900,
            3213,
            2140,
            2735,
            3551,
            1303,
            345,
        ],
        "이상거래율(%)": [
            2.40,
            1.89,
            0.00,
            0.00,
            0.00,
            0.00,
            8.27,
            3.35,
            2.21,
            7.81,
            6.65,
            4.68,
            1.86,
            2.88,
            4.15,
            2.85,
            5.58,
            4.49,
            1.84,
            3.17,
            2.47,
            7.67,
            4.42,
            5.65,
        ],
    }
).set_index("승인시간대")

type_df = pd.DataFrame(
    {
        "이상거래 유형": [
            "최근패턴 대비 고액결제",
            "고매출가맹점 고액결제",
            "소형가맹점 반복결제",
            "법인가맹점 매출급증",
        ],
        "건수": [28_532, 23_773, 10_169, 1_533],
        "비율(%)": [44.58, 37.14, 15.89, 2.40],
    }
).set_index("이상거래 유형")

ratio_df = pd.DataFrame(
    {
        "비율 구간": [f"{i}구간" for i in range(1, 10)],
        "전체거래건수": [
            303_224,
            147_453,
            107_444,
            184_507,
            70_323,
            131_095,
            206_162,
            67_968,
            127_406,
        ],
        "이상거래건수": [
            768,
            247,
            324,
            329,
            2_587,
            3_430,
            1_892,
            5_387,
            44_782,
        ],
        "평균 한도 대비 승인금액 비율": [
            0.000622,
            0.000900,
            0.001549,
            0.001799,
            0.002543,
            0.004154,
            0.008460,
            0.011814,
            0.171891,
        ],
        "이상거래율(%)": [
            0.25,
            0.17,
            0.30,
            0.18,
            3.68,
            2.62,
            0.92,
            7.93,
            35.15,
        ],
    }
).set_index("비율 구간")

model_df = pd.DataFrame(
    {
        "모델": ["모두 정상으로 예측", "의사결정나무"],
        "정확도": [0.9631, 0.9018],
        "이상거래 정밀도": [0.00, 0.27],
        "이상거래 재현율": [0.00, 0.95],
        "이상거래 F1": [0.00, 0.42],
    }
).set_index("모델")

# =========================================================
# 핵심 지표
# =========================================================
metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

metric_col1.metric("전체 거래", f"{TOTAL:,}건")
metric_col2.metric("정상거래", f"{NORMAL:,}건")
metric_col3.metric("이상거래", f"{FRAUD:,}건")
metric_col4.metric("이상거래 비율", f"{FRAUD_RATE:.2f}%")

# =========================================================
# 탭 구성
# =========================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 데이터 개요",
        "🕒 이상거래 패턴",
        "🌳 분류 모델",
        "🔎 나만의 분석",
        "🧪 위험도 체험",
    ]
)

# =========================================================
# 탭 1: 데이터 개요
# =========================================================
with tab1:
    st.subheader("1. 심한 클래스 불균형")

    overview_col1, overview_col2 = st.columns([1.2, 1])

    with overview_col1:
        st.bar_chart(target_df["거래 건수"])

    with overview_col2:
        st.dataframe(
            target_df.style.format(
                {
                    "거래 건수": "{:,.0f}",
                    "비율(%)": "{:.2f}",
                }
            ),
            use_container_width=True,
        )

        st.write(
            "정상거래가 96.31%이므로 모든 거래를 정상으로 예측해도 "
            "높은 정확도가 나옵니다. 따라서 정확도만으로 이상탐지 모델을 "
            "평가하면 안 됩니다."
        )

    st.subheader("2. 승인금액 차이")

    st.dataframe(
        amount_df.style.format(
            {
                "평균 승인금액(원)": "{:,.0f}",
                "중앙값(원)": "{:,.0f}",
                "최댓값(원)": "{:,.0f}",
            }
        ),
        use_container_width=True,
    )

    mean_multiple = (
        amount_df.loc["이상거래", "평균 승인금액(원)"]
        / amount_df.loc["정상거래", "평균 승인금액(원)"]
    )

    st.success(
        f"이상거래의 평균 승인금액은 정상거래보다 약 "
        f"**{mean_multiple:.1f}배** 높았습니다."
    )

# =========================================================
# 탭 2: 이상거래 패턴
# =========================================================
with tab2:
    st.subheader("시간대별 이상거래 패턴")

    chart_metric = st.radio(
        "그래프에서 확인할 지표를 선택하세요.",
        ["이상거래율(%)", "이상거래건수", "전체거래건수"],
        horizontal=True,
    )

    start_hour, end_hour = st.slider(
        "표시할 시간 범위",
        min_value=0,
        max_value=23,
        value=(0, 23),
    )

    filtered_hour_df = hour_df.loc[start_hour:end_hour]

    st.bar_chart(filtered_hour_df[chart_metric])

    selected_hour = st.select_slider(
        "상세 정보를 확인할 시간대를 선택하세요.",
        options=list(filtered_hour_df.index),
        value=start_hour,
    )

    selected_hour_data = hour_df.loc[selected_hour]

    hour_col1, hour_col2, hour_col3, hour_col4 = st.columns(4)

    hour_col1.metric("선택 시간대", f"{selected_hour}시")
    hour_col2.metric(
        "전체 거래",
        f"{int(selected_hour_data['전체거래건수']):,}건",
    )
    hour_col3.metric(
        "이상거래",
        f"{int(selected_hour_data['이상거래건수']):,}건",
    )
    hour_col4.metric(
        "이상거래율",
        f"{selected_hour_data['이상거래율(%)']:.2f}%",
    )

    st.caption(
        "거래량이 적은 시간대는 이상거래율이 크게 변할 수 있으므로 "
        "비율과 거래 건수를 함께 확인해야 합니다."
    )

    if selected_hour_data["전체거래건수"] < 1_000:
        st.warning(
            "현재 선택한 시간대는 전체 거래 건수가 1,000건 미만입니다. "
            "높은 이상거래율이 작은 표본의 영향을 받았을 수 있습니다."
        )

    st.subheader("이상거래 유형")

    type_metric = st.selectbox(
        "이상거래 유형 그래프의 지표를 선택하세요.",
        ["건수", "비율(%)"],
    )

    st.bar_chart(type_df[type_metric])

    st.dataframe(
        type_df.style.format(
            {
                "건수": "{:,.0f}",
                "비율(%)": "{:.2f}",
            }
        ),
        use_container_width=True,
    )

# =========================================================
# 탭 3: 분류 모델
# =========================================================
with tab3:
    st.subheader("정확도 96%의 함정")

    st.dataframe(
        model_df.style.format("{:.2%}"),
        use_container_width=True,
    )

    selected_model = st.radio(
        "평가할 모델을 선택하세요.",
        list(model_df.index),
        horizontal=True,
    )

    selected_model_data = model_df.loc[selected_model]

    model_col1, model_col2, model_col3, model_col4 = st.columns(4)

    model_col1.metric(
        "정확도",
        f"{selected_model_data['정확도']:.2%}",
    )
    model_col2.metric(
        "이상거래 정밀도",
        f"{selected_model_data['이상거래 정밀도']:.2%}",
    )
    model_col3.metric(
        "이상거래 재현율",
        f"{selected_model_data['이상거래 재현율']:.2%}",
    )
    model_col4.metric(
        "이상거래 F1",
        f"{selected_model_data['이상거래 F1']:.2%}",
    )

    if selected_model == "모두 정상으로 예측":
        st.error(
            "정확도는 높지만 이상거래 재현율이 0%입니다. "
            "즉, 이상거래를 한 건도 탐지하지 못합니다."
        )
    else:
        st.success(
            "정확도는 기준 모델보다 낮지만 이상거래 재현율이 95%로 "
            "대부분의 이상거래를 탐지했습니다."
        )

    st.write(
        "이상탐지에서는 놓친 이상거래의 비용이 크므로 정확도뿐 아니라 "
        "재현율, 정밀도, F1-score와 혼동행렬을 함께 봐야 합니다."
    )

    st.caption(
        "사용 피처: 통합승인금액, 승인시간대, 연령, 카드이용한도금액 / "
        "DecisionTreeClassifier(max_depth=4, class_weight='balanced')"
    )

# =========================================================
# 탭 4: 나만의 분석
# =========================================================
with tab4:
    st.subheader("한도 대비 승인금액 비율과 이상거래")

    st.write(
        "가설: **카드 한도에 비해 승인금액이 큰 거래일수록 "
        "이상거래율이 높을 것이다.**"
    )

    analysis_metric = st.radio(
        "비율 구간별로 확인할 지표를 선택하세요.",
        ["이상거래율(%)", "이상거래건수", "전체거래건수"],
        horizontal=True,
    )

    st.bar_chart(ratio_df[analysis_metric])

    selected_ratio_section = st.selectbox(
        "상세 정보를 확인할 비율 구간을 선택하세요.",
        list(ratio_df.index),
        index=len(ratio_df) - 1,
    )

    selected_ratio_data = ratio_df.loc[selected_ratio_section]

    ratio_col1, ratio_col2, ratio_col3, ratio_col4 = st.columns(4)

    ratio_col1.metric("선택 구간", selected_ratio_section)
    ratio_col2.metric(
        "전체 거래",
        f"{int(selected_ratio_data['전체거래건수']):,}건",
    )
    ratio_col3.metric(
        "이상거래",
        f"{int(selected_ratio_data['이상거래건수']):,}건",
    )
    ratio_col4.metric(
        "이상거래율",
        f"{selected_ratio_data['이상거래율(%)']:.2f}%",
    )

    st.dataframe(
        ratio_df.style.format(
            {
                "전체거래건수": "{:,.0f}",
                "이상거래건수": "{:,.0f}",
                "평균 한도 대비 승인금액 비율": "{:.4f}",
                "이상거래율(%)": "{:.2f}",
            }
        ),
        use_container_width=True,
    )

    st.success(
        "가장 높은 9구간의 이상거래율은 **35.15%**였습니다. "
        "정상거래의 한도 대비 승인금액 비율 중앙값은 0.18%, "
        "이상거래는 15.3%로 큰 차이를 보였습니다."
    )

    st.write(
        "다만 이 결과는 상관관계 분석이며, 높은 승인금액 비율만으로 "
        "이상거래를 단정할 수는 없습니다. 다른 거래 특징과 함께 "
        "판단해야 합니다."
    )

# =========================================================
# 탭 5: 위험도 체험
# =========================================================
with tab5:
    st.subheader("가상 카드거래 위험 신호 체험")

    st.write(
        "승인금액과 거래 조건을 변경하면서 어떤 조건에서 "
        "위험 신호가 커지는지 확인해 보세요."
    )

    st.warning(
        "이 기능은 분석 결과를 이해하기 위한 규칙 기반 시뮬레이터입니다. "
        "실제 금융기관의 이상거래 판정이나 학습 모델의 예측 결과가 아닙니다."
    )

    input_col1, input_col2 = st.columns(2)

    with input_col1:
        amount = st.number_input(
            "승인금액",
            min_value=0,
            max_value=10_000_000,
            value=100_000,
            step=10_000,
            format="%d",
        )

        card_limit = st.number_input(
            "카드 이용한도",
            min_value=1,
            max_value=100_000_000,
            value=5_000_000,
            step=100_000,
            format="%d",
        )

        usual_amount = st.number_input(
            "평소 평균 결제금액",
            min_value=1,
            max_value=10_000_000,
            value=50_000,
            step=10_000,
            format="%d",
        )

    with input_col2:
        transaction_hour = st.slider(
            "승인 시간",
            min_value=0,
            max_value=23,
            value=14,
        )

        repeated_count = st.slider(
            "최근 10분 내 동일 가맹점 결제 횟수",
            min_value=1,
            max_value=10,
            value=1,
        )

    limit_ratio = amount / card_limit
    usual_ratio = amount / usual_amount

    risk_score = 0
    risk_reasons = []

    # 카드 한도 대비 승인금액
    if limit_ratio >= 0.15:
        risk_score += 40
        risk_reasons.append(
            "카드 한도 대비 승인금액 비율이 매우 높습니다."
        )
    elif limit_ratio >= 0.05:
        risk_score += 25
        risk_reasons.append(
            "카드 한도 대비 승인금액 비율이 높은 편입니다."
        )
    elif limit_ratio >= 0.01:
        risk_score += 10
        risk_reasons.append(
            "카드 한도 대비 승인금액 비율이 다소 높습니다."
        )

    # 평소 결제금액 대비 승인금액
    if usual_ratio >= 10:
        risk_score += 30
        risk_reasons.append(
            "승인금액이 평소 평균 결제금액의 10배 이상입니다."
        )
    elif usual_ratio >= 5:
        risk_score += 20
        risk_reasons.append(
            "승인금액이 평소 평균 결제금액의 5배 이상입니다."
        )
    elif usual_ratio >= 2:
        risk_score += 10
        risk_reasons.append(
            "승인금액이 평소 평균 결제금액의 2배 이상입니다."
        )

    # 반복 결제
    if repeated_count >= 5:
        risk_score += 20
        risk_reasons.append(
            "짧은 시간 동안 동일 가맹점 결제가 반복되었습니다."
        )
    elif repeated_count >= 3:
        risk_score += 10
        risk_reasons.append(
            "동일 가맹점 결제가 여러 번 발생했습니다."
        )

    # 분석 결과에서 비교적 이상거래율이 높았던 시간대
    high_risk_hours = [6, 9, 10, 16, 21, 22, 23]

    if transaction_hour in high_risk_hours:
        risk_score += 10
        risk_reasons.append(
            "분석 데이터에서 이상거래율이 비교적 높았던 시간대입니다."
        )

    risk_score = min(risk_score, 100)

    if risk_score >= 70:
        risk_level = "높음"
    elif risk_score >= 40:
        risk_level = "주의"
    else:
        risk_level = "낮음"

    st.divider()

    result_col1, result_col2, result_col3 = st.columns(3)

    result_col1.metric(
        "한도 대비 승인금액",
        f"{limit_ratio:.1%}",
    )
    result_col2.metric(
        "평소 결제금액 대비",
        f"{usual_ratio:.1f}배",
    )
    result_col3.metric(
        "위험 신호 수준",
        risk_level,
    )

    st.progress(risk_score)
    st.write(f"위험 신호 점수: **{risk_score} / 100**")

    if risk_level == "높음":
        st.error("여러 위험 신호가 동시에 발견되었습니다.")
    elif risk_level == "주의":
        st.warning("일부 위험 신호가 발견되었습니다.")
    else:
        st.success(
            "현재 입력에서는 강한 위험 신호가 발견되지 않았습니다."
        )

    if risk_reasons:
        st.write("#### 감지된 위험 신호")

        for reason in risk_reasons:
            st.write(f"- {reason}")
    else:
        st.write("특별한 위험 신호가 감지되지 않았습니다.")

# =========================================================
# 하단 정보
# =========================================================
st.divider()

st.caption(
    "기술: Python · pandas · scikit-learn · Streamlit | "
    "데이터: AIHub 금융거래 이상판별 데이터 기반 분석"
)