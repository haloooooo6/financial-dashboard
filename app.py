# app.py

import streamlit as st
import pandas as pd
from sqlalchemy import create_engine
import plotly.express as px
import plotly.graph_objects as go

# --- 1. 页面初始化与配置 ---
st.set_page_config(page_title="A股行业财务分析", layout="wide")
st.title("📈 A股行业财务分析与杜邦分析仪表盘")
st.markdown("我的第一个部署项目")


# --- 2. 数据加载与缓存 ---

@st.cache_resource
def get_db_engine():
    try:
        # st.secrets 会安全地读取你在Streamlit Cloud上配置的密码
        engine_str = (
            f"mysql+pymysql://{st.secrets['db_credentials']['user']}:"
            f"{st.secrets['db_credentials']['password']}@"
            f"{st.secrets['db_credentials']['host']}:"
            f"{st.secrets['db_credentials']['port']}/"
            f"{st.secrets['db_credentials']['database']}"
        )
        engine = create_engine(engine_str)
        return engine
    except Exception as e:
        # 如果在云端运行且Secrets未配置，会在这里提示
        st.error(f"数据库连接失败，请检查Streamlit Cloud上的Secrets配置。错误: {e}")
        return None


# 从数据库加载所有数据，并缓存结果，避免每次交互都查询数据库
@st.cache_data(ttl=3600)  # 缓存1小时
def load_all_data():
    engine = get_db_engine()
    if engine is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    company_info = pd.read_sql('SELECT * FROM company_info', con=engine)
    income = pd.read_sql('SELECT * FROM income_statement', con=engine)
    balance = pd.read_sql('SELECT * FROM balance_sheet', con=engine)
    return company_info, income, balance


# --- 3. 核心分析逻辑与指标计算 ---

@st.cache_data
def perform_analysis(company_info, income, balance):
    """
    这是项目的分析大脑：合并数据表，计算所有核心财务指标，特别是杜邦分析的组件。
    """
    # 使用内连接(inner)确保数据是匹配的
    df = pd.merge(income, balance, on=['stock_code', 'report_date'], how='inner')
    df = pd.merge(df, company_info, on='stock_code')

    # 类型转换并排序，为计算同比数据做准备
    df['report_date'] = pd.to_datetime(df['report_date'])
    df = df.sort_values(by=['stock_code', 'report_date'])

    # 定义一个极小数，防止计算中出现除以零的错误
    epsilon = 1e-9

    # --- 杜邦分析(DuPont Analysis)核心指标计算 ---
    # 1. 销售净利率 = 净利润 / 营业收入 (衡量盈利能力)
    df['net_profit_margin'] = (df['net_profit'] / (df['revenue'] + epsilon)) * 100

    # 2. 总资产周转率 = 营业收入 / 平均总资产 (衡量运营效率)
    #   平均总资产 = (期初总资产 + 期末总资产) / 2
    df['avg_assets'] = df.groupby('stock_code')['total_assets'].transform(lambda x: (x + x.shift(1)) / 2)
    df['asset_turnover'] = df['revenue'] / (df['avg_assets'] + epsilon)

    # 3. 权益乘数 = 平均总资产 / 平均股东权益 (衡量财务杠杆)
    df['avg_equity'] = df.groupby('stock_code')['equity'].transform(lambda x: (x + x.shift(1)) / 2)
    df['equity_multiplier'] = df['avg_assets'] / (df['avg_equity'] + epsilon)

    # 最终ROE (杜邦公式) = 销售净利率 * 总资产周转率 * 权益乘数
    df['roe_dupont'] = (df['net_profit_margin'] / 100) * df['asset_turnover'] * df['equity_multiplier'] * 100

    # --- 其他关键成长性指标 ---
    # 同比增长率 (Year-over-Year Growth)
    df['revenue_growth_yoy'] = df.groupby('stock_code')['revenue'].pct_change(periods=4) * 100
    df['net_profit_growth_yoy'] = df.groupby('stock_code')['net_profit'].pct_change(periods=4) * 100

    # 删除因计算平均值或同比增长而产生的空值行
    return df.dropna(subset=['roe_dupont', 'revenue_growth_yoy'])


# --- 4. Streamlit 页面渲染 ---

# 加载并处理数据
company_info_df, income_df, balance_df = load_all_data()

if not company_info_df.empty:
    full_df = perform_analysis(company_info_df, income_df, balance_df)

    # --- 侧边栏筛选器 ---
    st.sidebar.header("🔍 分析设置")

    # 行业选择器
    selected_industry = st.sidebar.selectbox(
        '请选择要分析的行业:',
        options=full_df['industry'].unique()
    )

    # 根据所选行业，动态生成公司选择器
    industry_stocks = full_df[full_df['industry'] == selected_industry]
    top_companies = industry_stocks.loc[industry_stocks.groupby('stock_code')['report_date'].idxmax()] \
        .sort_values('total_assets', ascending=False)['company_name'].tolist()

    selected_companies = st.sidebar.multiselect(
        '请选择要对比的公司 (最多5家):',
        options=industry_stocks['company_name'].unique(),
        default=top_companies[:3] if len(top_companies) >= 3 else top_companies,
        max_selections=5
    )

    if not selected_companies:
        st.warning("请在左侧侧边栏中至少选择一家公司。")
    else:
        display_df = industry_stocks[industry_stocks['company_name'].isin(selected_companies)].copy()

        # --- 使用选项卡(Tabs)让页面结构更清晰 ---
        tab1, tab2, tab3 = st.tabs(["📊 核心指标横向对比", "🔬 杜邦分析深度拆解", "📈 历史趋势分析"])

        with tab1:
            st.subheader(f"最新财报期核心指标对比 ({selected_industry}行业)")
            latest_data = display_df.loc[display_df.groupby('company_name')['report_date'].idxmax()]
            st.dataframe(latest_data[[
                'company_name', 'report_date', 'roe_dupont', 'net_profit_margin',
                'asset_turnover', 'equity_multiplier', 'revenue_growth_yoy'
            ]].rename(columns={
                'company_name': '公司', 'report_date': '报告期', 'roe_dupont': 'ROE(杜邦法,%)',
                'net_profit_margin': '销售净利率(%)', 'asset_turnover': '总资产周转率(次)',
                'equity_multiplier': '权益乘数', 'revenue_growth_yoy': '营收同比增长(%)'
            }).set_index('公司'))

        with tab2:
            st.subheader("杜邦分析 - ROE驱动因素拆解")
            st.info(
                "杜邦分析是经典的财务分析框架，它将净资产收益率(ROE)拆解为三个核心驱动力，帮助我们看透公司盈利的本质。")

            dupont_company = st.selectbox("选择一家公司进行杜邦分析:", selected_companies)

            # 筛选出所选公司，并只看年度报告（报告日期为12月31日）
            company_data = display_df[display_df['company_name'] == dupont_company]
            annual_data = company_data[company_data['report_date'].dt.month == 12]

            if annual_data.empty:
                st.warning(f"未找到 {dupont_company} 的年度报告数据，无法进行杜邦分析。")
            else:
                fig = go.Figure()
                # ROE 用柱状图表示
                fig.add_trace(
                    go.Bar(x=annual_data['report_date'], y=annual_data['roe_dupont'], name='ROE(%)', yaxis='y1'))
                # 三个驱动因子用折线图表示，并使用次坐标轴
                fig.add_trace(
                    go.Scatter(x=annual_data['report_date'], y=annual_data['net_profit_margin'], name='销售净利率(%)',
                               mode='lines+markers', yaxis='y2'))
                fig.add_trace(
                    go.Scatter(x=annual_data['report_date'], y=annual_data['asset_turnover'], name='总资产周转率(次)',
                               mode='lines+markers', yaxis='y2'))
                fig.add_trace(
                    go.Scatter(x=annual_data['report_date'], y=annual_data['equity_multiplier'], name='权益乘数',
                               mode='lines+markers', yaxis='y2'))

                fig.update_layout(
                    title_text=f"<b>{dupont_company} - 杜邦分析趋势图</b>",
                    xaxis_title="财报年份",
                    yaxis=dict(title="ROE (%)", titlefont=dict(color="#1f77b4"), tickfont=dict(color="#1f77b4")),
                    yaxis2=dict(title="比率 / 乘数", overlaying='y', side='right', titlefont=dict(color="#ff7f0e"),
                                tickfont=dict(color="#ff7f0e")),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("""
                **如何解读这张图:**
                *   **ROE (左轴, 柱状图):** 衡量股东投资回报的核心指标。
                *   **销售净利率 (右轴, 线图):** 代表公司的**盈利能力**。越高说明产品越能赚钱。
                *   **总资产周转率 (右轴, 线图):** 代表公司的**运营效率**。越高说明公司用同样的资产能做更多生意。
                *   **权益乘数 (右轴, 线图):** 代表公司的**财务杠杆**。越高说明公司越依赖借债发展，风险和潜在收益都更大。
                """)

        with tab3:
            st.subheader("关键指标历史趋势对比")
            metric_options = {
                'ROE(杜邦法,%)': 'roe_dupont', '销售净利率(%)': 'net_profit_margin',
                '总资产周转率(次)': 'asset_turnover', '权益乘数': 'equity_multiplier',
                '营收同比增长(%)': 'revenue_growth_yoy', '净利同比增长(%)': 'net_profit_growth_yoy'
            }
            selected_metric_label = st.selectbox("选择要对比的指标:", list(metric_options.keys()))
            selected_metric = metric_options[selected_metric_label]

            fig = px.line(
                display_df, x='report_date', y=selected_metric, color='company_name',
                title=f'{selected_metric_label} 历史趋势', markers=True
            )
            st.plotly_chart(fig, use_container_width=True)
else:
    st.error("数据加载失败，请先成功运行 `data_updater.py` 脚本并检查数据库连接。")