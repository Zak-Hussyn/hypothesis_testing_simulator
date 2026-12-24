import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import f as f_dist

st.set_page_config(
    page_title="F-Test Simulator",
    page_icon="📊",
    layout="wide"
)

st.title("F-Test Simulator")
st.caption(
    "A learning tool for testing two population variances "
    "and comparing multiple population means."
)


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def parse_values(raw, label):
    try:
        values = np.array(
            [float(x.strip()) for x in raw.split(",") if x.strip()],
            dtype=float
        )
    except ValueError:
        raise ValueError(
            f"{label}: Please enter valid numerical values separated by commas."
        )

    if len(values) < 2:
        raise ValueError(
            f"{label}: At least two observations are required."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"{label}: Values must be finite numbers."
        )

    return values


def format_value(value):
    return f"{value:.6g}"


def f_plot(
    df1,
    df2,
    statistic,
    alpha,
    tail,
    mode="critical",
    pvalue=None
):
    x_max = max(
        float(f_dist.ppf(0.999, df1, df2)),
        statistic * 1.5,
        5
    )

    x = np.linspace(0, x_max, 1000)
    y = f_dist.pdf(x, df1, df2)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name="F distribution"
        )
    )

    if mode == "critical":

        if tail == "right":
            critical = f_dist.ppf(1 - alpha, df1, df2)
            mask = x >= critical

        elif tail == "left":
            critical = f_dist.ppf(alpha, df1, df2)
            mask = x <= critical

        else:
            critical = f_dist.ppf(1 - alpha / 2, df1, df2)
            mask = x >= critical

        fig.add_trace(
            go.Scatter(
                x=x[mask],
                y=y[mask],
                fill="tozeroy",
                mode="lines",
                line=dict(width=0),
                name="Rejection region",
                hoverinfo="skip"
            )
        )

        fig.add_vline(
            x=critical,
            line_dash="dash",
            annotation_text=f"Critical value = {critical:.4f}"
        )

    else:

        if tail == "right":
            mask = x >= statistic
            area_label = (
                f"Upper-tail area ({pvalue:.5g})"
            )

        elif tail == "left":
            mask = x <= statistic
            area_label = (
                f"Lower-tail area ({pvalue:.5g})"
            )

        else:
            mask = x >= statistic
            area_label = (
                f"Upper-tail component ({pvalue:.5g})"
            )

        fig.add_trace(
            go.Scatter(
                x=x[mask],
                y=y[mask],
                fill="tozeroy",
                mode="lines",
                line=dict(width=0),
                name=area_label,
                hoverinfo="skip"
            )
        )

        fig.add_vline(
            x=statistic,
            line_dash="dash",
            annotation_text=f"Observed F = {statistic:.4f}"
        )

    fig.update_layout(
        title="F Distribution",
        xaxis_title="F value",
        yaxis_title="Probability density",
        height=430,
        legend=dict(orientation="h")
    )

    return fig


def display_results(
    title,
    h0,
    h1,
    formula,
    substitution,
    statistic,
    df1,
    df2,
    alpha,
    tail,
    pvalue,
    critical,
    conclusion,
    alternative_label=None
):

    st.divider()
    st.subheader("Results")

    st.markdown(f"### {title}")

    st.markdown(f"**1. Null hypothesis:** {h0}")
    st.markdown(f"**2. Alternative hypothesis:** {h1}")

    st.markdown(
        f"**3. Significance level:** α = {alpha:g} | "
        f"**Alternative:** "
        f"{alternative_label or tail.title()}-tailed"
    )

    st.markdown("**4. Test statistic formula:**")
    st.latex(formula)

    st.markdown("**5. Substitution:**")
    st.latex(substitution)

    st.markdown(
        f"**6. Calculated F-statistic:** "
        f"F = {statistic:.6g}"
    )

    st.markdown(
        f"**7. Degrees of freedom:** "
        f"df₁ = {df1}, df₂ = {df2}"
    )

    st.markdown(
        f"**8. Critical value(s):** "
        f"{', '.join(format_value(x) for x in critical)}"
    )

    st.markdown(
        f"**9. P-value:** {pvalue:.6g}"
    )

    st.markdown("**10. Decision:**")

    if pvalue <= alpha:
        st.success(
            "Reject the null hypothesis. " + conclusion[0]
        )
    else:
        st.info(
            "Fail to reject the null hypothesis. " + conclusion[1]
        )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Critical-value approach**")
        st.plotly_chart(
            f_plot(
                df1,
                df2,
                statistic,
                alpha,
                tail,
                mode="critical"
            ),
            use_container_width=True
        )

    with col2:
        st.markdown("**P-value approach**")

        plot_pvalue = (
            pvalue / 2
            if alternative_label == "Two"
            else pvalue
        )

        st.plotly_chart(
            f_plot(
                df1,
                df2,
                statistic,
                alpha,
                tail,
                mode="pvalue",
                pvalue=plot_pvalue
            ),
            use_container_width=True
        )


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

st.sidebar.header("Select F-test")

test_choice = st.sidebar.radio(
    "Choose a procedure",
    [
        "F-test for Two Population Variances",
        "F-test for Multiple Population Means (ANOVA)"
    ]
)

alpha = st.sidebar.selectbox(
    "Significance level (α)",
    [0.01, 0.05, 0.10],
    index=1
)


# =========================================================
# PROCEDURE 1: F-TEST FOR TWO POPULATION VARIANCES
# =========================================================

if test_choice == "F-test for Two Population Variances":

    st.header("F-test for Two Population Variances")

    st.write(
        "This test examines whether two population variances "
        "are equal or whether one population variance is "
        "greater or smaller than the other."
    )

    st.markdown("### Step 1: Enter observations")

    col1, col2 = st.columns(2)

    with col1:
        raw1 = st.text_area(
            "Sample 1 observations",
            "12, 15, 14, 18, 16, 20",
            key="variance_sample1"
        )

    with col2:
        raw2 = st.text_area(
            "Sample 2 observations",
            "10, 11, 13, 12, 14, 15",
            key="variance_sample2"
        )

    st.markdown("### Step 2: Select the alternative hypothesis")

    alternative = st.selectbox(
        "Choose the alternative hypothesis",
        [
            "Two-tailed: Population variances are unequal",
            "Right-tailed: Population variance 1 is greater",
            "Left-tailed: Population variance 1 is smaller"
        ]
    )

    try:
        sample1 = parse_values(raw1, "Sample 1")
        sample2 = parse_values(raw2, "Sample 2")

        n1 = len(sample1)
        n2 = len(sample2)

        s1_2 = float(np.var(sample1, ddof=1))
        s2_2 = float(np.var(sample2, ddof=1))

        if s1_2 <= 0 or s2_2 <= 0:
            raise ValueError(
                "Both samples must have positive sample variances."
            )

        with st.expander("View sample statistics"):

            stats_table = pd.DataFrame(
                {
                    "Sample 1": [
                        n1,
                        np.mean(sample1),
                        s1_2,
                        np.sqrt(s1_2)
                    ],
                    "Sample 2": [
                        n2,
                        np.mean(sample2),
                        s2_2,
                        np.sqrt(s2_2)
                    ]
                },
                index=[
                    "Sample size",
                    "Mean",
                    "Sample variance",
                    "Sample standard deviation"
                ]
            )

            st.dataframe(stats_table, use_container_width=True)

        # Hypotheses and calculation

        if alternative.startswith("Two-tailed"):

            h0 = r"\sigma_1^2 = \sigma_2^2"
            h1 = r"\sigma_1^2 \ne \sigma_2^2"

            tail = "right"

            # Larger sample variance goes in numerator
            if s1_2 >= s2_2:
                numerator = s1_2
                denominator = s2_2
                df1 = n1 - 1
                df2 = n2 - 1
            else:
                numerator = s2_2
                denominator = s1_2
                df1 = n2 - 1
                df2 = n1 - 1

            statistic = numerator / denominator

            formula = (
                r"F=\frac{\text{Larger sample variance}}"
                r"{\text{Smaller sample variance}}"
            )

            substitution = (
                f"F=\\frac{{{numerator:.6g}}}"
                f"{{{denominator:.6g}}}"
            )

            critical = [
                float(
                    f_dist.ppf(
                        1 - alpha / 2,
                        df1,
                        df2
                    )
                )
            ]

            pvalue = min(
                1.0,
                2 * float(
                    f_dist.sf(
                        statistic,
                        df1,
                        df2
                    )
                )
            )

            conclusion = [
                "There is sufficient statistical evidence "
                "that the two population variances differ.",
                "There is insufficient statistical evidence "
                "to conclude that the two population variances differ."
            ]

        else:

            # Preserve sample order for directional hypotheses
            df1 = n1 - 1
            df2 = n2 - 1

            statistic = s1_2 / s2_2

            formula = r"F=\frac{s_1^2}{s_2^2}"

            substitution = (
                f"F=\\frac{{{s1_2:.6g}}}"
                f"{{{s2_2:.6g}}}"
            )

            if alternative.startswith("Right-tailed"):

                h0 = r"\sigma_1^2 \leq \sigma_2^2"
                h1 = r"\sigma_1^2 > \sigma_2^2"

                tail = "right"

                critical = [
                    float(
                        f_dist.ppf(
                            1 - alpha,
                            df1,
                            df2
                        )
                    )
                ]

                pvalue = float(
                    f_dist.sf(
                        statistic,
                        df1,
                        df2
                    )
                )

                conclusion = [
                    "There is sufficient statistical evidence "
                    "that population variance 1 is greater "
                    "than population variance 2.",
                    "There is insufficient statistical evidence "
                    "that population variance 1 is greater "
                    "than population variance 2."
                ]

            else:

                h0 = r"\sigma_1^2 \geq \sigma_2^2"
                h1 = r"\sigma_1^2 < \sigma_2^2"

                tail = "left"

                critical = [
                    float(
                        f_dist.ppf(
                            alpha,
                            df1,
                            df2
                        )
                    )
                ]

                pvalue = float(
                    f_dist.cdf(
                        statistic,
                        df1,
                        df2
                    )
                )

                conclusion = [
                    "There is sufficient statistical evidence "
                    "that population variance 1 is smaller "
                    "than population variance 2.",
                    "There is insufficient statistical evidence "
                    "that population variance 1 is smaller "
                    "than population variance 2."
                ]

        display_results(
            "F-test for Two Population Variances",
            h0,
            h1,
            formula,
            substitution,
            statistic,
            df1,
            df2,
            alpha,
            tail,
            pvalue,
            critical,
            conclusion,
            alternative_label=(
                "Two"
                if alternative.startswith("Two-tailed")
                else None
            )
        )

    except ValueError as e:
        st.error(str(e))


# =========================================================
# PROCEDURE 2: ONE-WAY ANOVA
# =========================================================

else:

    st.header("F-test for Multiple Population Means")

    st.write(
        "One-way ANOVA uses the F-test to determine whether "
        "there is a statistically significant difference among "
        "the means of three or more independent populations."
    )

    st.markdown("### Step 1: Enter observations for each group")

    number_groups = st.number_input(
        "Number of groups",
        min_value=3,
        max_value=10,
        value=3,
        step=1
    )

    group_values = []

    columns = st.columns(2)

    for i in range(int(number_groups)):

        with columns[i % 2]:

            raw = st.text_area(
                f"Group {i + 1} observations",
                value=(
                    "12, 14, 15, 13, 16"
                    if i == 0
                    else "18, 17, 19, 16, 20"
                    if i == 1
                    else "22, 21, 24, 23, 25"
                    if i == 2
                    else ""
                ),
                key=f"anova_group_{i}"
            )

            group_values.append(raw)

    try:

        groups = [
            parse_values(raw, f"Group {i + 1}")
            for i, raw in enumerate(group_values)
        ]

        k = len(groups)

        group_sizes = [len(g) for g in groups]
        group_means = [float(np.mean(g)) for g in groups]
        group_variances = [
            float(np.var(g, ddof=1))
            for g in groups
        ]

        total_n = sum(group_sizes)

        grand_mean = float(
            np.mean(np.concatenate(groups))
        )

        # Sum of squares between groups
        ss_between = sum(
            len(g) * (np.mean(g) - grand_mean) ** 2
            for g in groups
        )

        # Sum of squares within groups
        ss_within = sum(
            np.sum((g - np.mean(g)) ** 2)
            for g in groups
        )

        ss_total = ss_between + ss_within

        df_between = k - 1
        df_within = total_n - k
        df_total = total_n - 1

        ms_between = ss_between / df_between
        ms_within = ss_within / df_within

        if ms_within <= 0:
            raise ValueError(
                "Within-group variation must be positive."
            )

        statistic = ms_between / ms_within

        pvalue = float(
            f_dist.sf(
                statistic,
                df_between,
                df_within
            )
        )

        critical_value = float(
            f_dist.ppf(
                1 - alpha,
                df_between,
                df_within
            )
        )

        with st.expander("View descriptive statistics"):

            descriptive_table = pd.DataFrame(
                {
                    "Group": [
                        f"Group {i + 1}"
                        for i in range(k)
                    ],
                    "Sample size": group_sizes,
                    "Mean": group_means,
                    "Variance": group_variances
                }
            )

            st.dataframe(
                descriptive_table,
                use_container_width=True
            )

            st.markdown(
                f"**Grand mean:** {grand_mean:.6g}"
            )

        with st.expander("View ANOVA calculations"):

            st.markdown(
                "**Sum of squares between groups:**"
            )

            st.latex(
                r"SSB=\sum n_i(\bar{x}_i-\bar{x})^2"
            )

            st.write(
                f"SSB = {ss_between:.6g}"
            )

            st.markdown(
                "**Sum of squares within groups:**"
            )

            st.latex(
                r"SSW=\sum\sum(x_{ij}-\bar{x}_i)^2"
            )

            st.write(
                f"SSW = {ss_within:.6g}"
            )

            st.markdown(
                "**Total sum of squares:**"
            )

            st.write(
                f"SST = {ss_total:.6g}"
            )

        st.markdown("### Step 2: Hypotheses")

        h0 = (
            r"\mu_1=\mu_2=\cdots=\mu_k"
        )

        h1 = (
            "At least one population mean is different."
        )

        st.markdown(
            f"**Null hypothesis:** "
        )
        st.latex(h0)

        st.markdown(
            f"**Alternative hypothesis:** {h1}"
        )

        st.markdown("### Step 3: ANOVA table")

        anova_table = pd.DataFrame(
            {
                "Source of variation": [
                    "Between groups",
                    "Within groups",
                    "Total"
                ],
                "Sum of Squares": [
                    ss_between,
                    ss_within,
                    ss_total
                ],
                "df": [
                    df_between,
                    df_within,
                    df_total
                ],
                "Mean Square": [
                    ms_between,
                    ms_within,
                    np.nan
                ],
                "F": [
                    statistic,
                    np.nan,
                    np.nan
                ]
            }
        )

        st.dataframe(
            anova_table,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Step 4: Test statistic")

        formula = (
            r"F=\frac{MSB}{MSW}"
        )

        substitution = (
            f"F=\\frac{{{ms_between:.6g}}}"
            f"{{{ms_within:.6g}}}"
        )

        st.latex(formula)
        st.latex(substitution)

        conclusion = [
            "There is sufficient statistical evidence "
            "that at least one population mean differs.",
            "There is insufficient statistical evidence "
            "to conclude that the population means differ."
        ]

        display_results(
            "One-Way ANOVA",
            h0,
            h1,
            formula,
            substitution,
            statistic,
            df_between,
            df_within,
            alpha,
            "right",
            pvalue,
            [critical_value],
            conclusion
        )

    except ValueError as e:
        st.error(str(e))


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------

st.divider()

st.caption(
    "Developed by Zakir Hussain | "
    "Government College of Management Sciences, Dir KP"
)
