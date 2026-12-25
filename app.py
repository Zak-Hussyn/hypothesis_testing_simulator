import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import f as f_dist

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="F-Test Simulator",
    page_icon="📊",
    layout="wide"
)
st.success("Developed By: Zakir Hussain | Government College of Management Sciences, Dir KP")
st.divider()
st.title("F-Test Simulator")
st.caption(
    "An interactive simulator for comparing two population "
    "variances and testing multiple population means using "
    "one-way ANOVA."
)

# --------------------------------------------------
# INTRODUCTION
# --------------------------------------------------

with st.expander("Welcome! Start here before using the simulator"):
    st.markdown("""
    This simulator covers two important applications of the
    F-distribution.

    **1. F-test for two population variances**
    - Compares the variances of two independent populations.
    - Uses the ratio of two sample variances.
    - Can be left-tailed, right-tailed, or two-tailed.

    **2. One-way ANOVA**
    - Compares the means of three or more independent populations.
    - Tests whether all population means are equal.
    - Uses the ratio of between-group variation to within-group variation.

    **Two approaches to decision-making**
    - Critical-value approach
    - P-value approach

    Remember that statistical significance does not automatically
    indicate practical importance.
    """)

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def parse_values(raw, label):
    try:
        values = np.array(
            [
                float(v.strip())
                for v in raw.replace("\n", ",").split(",")
                if v.strip() != ""
            ],
            dtype=float
        )
    except ValueError:
        raise ValueError(
            f"{label}: enter numeric observations separated by commas or new lines."
        )

    if len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError(
            f"{label}: enter at least two valid numeric observations."
        )

    return values


def format_value(x, digits=5):
    if np.isinf(x):
        return "∞"
    return f"{x:.{digits}f}"


def f_plot(df1, df2, statistic, alpha, tail, mode, critical=None,
           pvalue=None):

    upper = max(
        8,
        float(f_dist.ppf(0.999, df1, df2)),
        float(statistic) * 1.25 if np.isfinite(statistic) else 8
    )

    x = np.linspace(0, upper, 1000)
    y = f_dist.pdf(x, df1, df2)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name="F-distribution",
            line=dict(width=3)
        )
    )

    if mode == "critical":
        if tail == "two":
            mask = (x <= critical[0]) | (x >= critical[1])
        elif tail == "left":
            mask = x <= critical[0]
        else:
            mask = x >= critical[0]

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

        for c in critical:
            fig.add_vline(
                x=c,
                line_dash="dash",
                line_color="firebrick",
                annotation_text=f"Critical = {c:.4g}"
            )

    else:
        if tail == "two":
            lower = f_dist.ppf(pvalue / 2, df1, df2)
            upper_tail = f_dist.isf(pvalue / 2, df1, df2)
            mask = (x <= lower) | (x >= upper_tail)
        elif tail == "left":
            mask = x <= statistic
        else:
            mask = x >= statistic

        fig.add_trace(
            go.Scatter(
                x=x[mask],
                y=y[mask],
                fill="tozeroy",
                mode="lines",
                line=dict(width=0),
                name=f"P-value area ({pvalue:.5g})",
                hoverinfo="skip"
            )
        )

    fig.add_vline(
        x=statistic,
        line_color="darkorange",
        line_width=3,
        annotation_text=f"Observed F = {statistic:.4g}",
        annotation_position="top"
    )

    fig.update_layout(
        height=430,
        margin=dict(l=20, r=20, t=55, b=20),
        xaxis_title="F statistic",
        yaxis_title="Probability density",
        legend=dict(orientation="h", y=1.12),
        hovermode="x"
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
    pvalue_plot=None
):

    st.subheader(title)

    st.markdown("**1. Hypotheses**")
    st.latex(r"H_0: " + h0)
    st.latex(r"H_1: " + h1)

    st.markdown(
        f"**2. Significance level:** α = {alpha:g}"
    )

    st.markdown("**3. Test statistic**")
    st.latex(formula)
    st.markdown(f"Substitution: `{substitution}`")

    st.markdown(
        f"**Observed statistic:** F = **{format_value(statistic)}**"
    )

    st.markdown(
        f"**Degrees of freedom:** "
        f"df₁ = {df1}, df₂ = {df2}"
    )

    # Critical-value decision

    st.markdown("**4. Critical-value approach**")

    st.write(
        "Critical value(s):",
        ", ".join(format_value(c) for c in critical)
    )

    if tail == "left":
        reject_critical = statistic <= critical[0]
        region = (
            f"Reject H₀ when F ≤ {critical[0]:.5f}."
        )

    elif tail == "right":
        reject_critical = statistic >= critical[0]
        region = (
            f"Reject H₀ when F ≥ {critical[0]:.5f}."
        )

    else:
        reject_critical = (
            statistic <= critical[0]
            or statistic >= critical[1]
        )
        region = (
            f"Reject H₀ when F ≤ {critical[0]:.5f} "
            f"or F ≥ {critical[1]:.5f}."
        )

    st.write(region)

    st.write(
        f"Critical-value decision: **"
        f"{'Reject H₀' if reject_critical else 'Do not reject H₀'}**"
    )

    st.plotly_chart(
        f_plot(
            df1, df2, statistic, alpha, tail,
            "critical", critical=critical
        ),
        use_container_width=True
    )

    # P-value decision

    st.markdown("**5. P-value approach**")

    st.write(
        f"P-value = **{pvalue:.6g}**; "
        f"α = **{alpha:g}**."
    )

    reject_p = pvalue <= alpha

    st.write(
        f"Since p-value {'≤' if reject_p else '>'} α, "
        f"the decision is **"
        f"{'Reject H₀' if reject_p else 'Do not reject H₀'}**."
    )

    # For the two-tailed variance test, the statistic is ordered
    # so that the larger variance is in the numerator.
    # The graph therefore displays the upper-tail component
    # of the two-tailed p-value.

    graph_pvalue = (
        pvalue_plot if pvalue_plot is not None else pvalue
    )

    st.plotly_chart(
        f_plot(
            df1, df2, statistic, alpha, tail,
            "pvalue", pvalue=graph_pvalue
        ),
        use_container_width=True
    )

    # Conclusion

    st.markdown("**6. Conclusion**")

    if reject_p:
        st.success(conclusion)
    else:
        st.info(conclusion)


# --------------------------------------------------
# TEST SELECTION
# --------------------------------------------------

test_name = st.sidebar.selectbox(
    "Select F-test procedure",
    [
        "F-test for two population variances",
        "One-way ANOVA: testing multiple means"
    ]
)

alpha = st.sidebar.selectbox(
    "Significance level (α)",
    [0.01, 0.05, 0.10],
    index=1
)

st.divider()


# ==================================================
# PROCEDURE 1: F-TEST FOR TWO VARIANCES
# ==================================================

if test_name == "F-test for two population variances":

    st.header("F-test for Equality of Two Population Variances")

    st.markdown("""
    **Use when:** determining whether the variances of two
    independent populations are equal.
    """)

    st.warning(
        "This classical F-test assumes that both populations "
        "are normally distributed. It is sensitive to departures "
        "from normality."
    )

    entry = st.radio(
        "Data entry method",
        ["Raw observations", "Summary statistics"],
        horizontal=True,
        key="variance_entry"
    )

    c1, c2 = st.columns(2)

    if entry == "Raw observations":

        with c1:
            raw1 = st.text_area(
                "Population 1 sample observations",
                "12, 15, 14, 18, 16, 13",
                key="variance_raw1"
            )

        with c2:
            raw2 = st.text_area(
                "Population 2 sample observations",
                "10, 13, 12, 15, 14, 11",
                key="variance_raw2"
            )

        try:
            v1 = parse_values(raw1, "Sample 1")
            v2 = parse_values(raw2, "Sample 2")
        except ValueError as e:
            st.error(str(e))
            st.stop()

        n1 = len(v1)
        n2 = len(v2)

        s1_2 = float(np.var(v1, ddof=1))
        s2_2 = float(np.var(v2, ddof=1))

        with st.expander("Show calculated values"):

            st.write(f"Sample 1 size: n₁ = {n1}")
            st.write(f"Sample 1 variance: s₁² = {s1_2:.6g}")

            st.write(f"Sample 2 size: n₂ = {n2}")
            st.write(f"Sample 2 variance: s₂² = {s2_2:.6g}")

    else:

        with c1:
            n1 = st.number_input(
                "Sample 1 size",
                min_value=2,
                value=10,
                key="variance_n1"
            )

            s1_2 = st.number_input(
                "Sample 1 variance",
                min_value=0.000001,
                value=16.0,
                key="variance_s1"
            )

        with c2:
            n2 = st.number_input(
                "Sample 2 size",
                min_value=2,
                value=12,
                key="variance_n2"
            )

            s2_2 = st.number_input(
                "Sample 2 variance",
                min_value=0.000001,
                value=9.0,
                key="variance_s2"
            )

    if s1_2 <= 0 or s2_2 <= 0:
        st.error("Both sample variances must be positive.")
        st.stop()

    alternative = st.radio(
        "Alternative hypothesis",
        [
            "Two-tailed: variances are different",
            "Right-tailed: variance 1 is greater",
            "Left-tailed: variance 1 is smaller"
        ],
        horizontal=False,
        key="variance_alternative"
    )

    if alternative.startswith("Two-tailed"):
        tail = "two"
        h0 = r"\sigma_1^2=\sigma_2^2"
        h1 = r"\sigma_1^2\ne\sigma_2^2"

    elif alternative.startswith("Right-tailed"):
        tail = "right"
        h0 = r"\sigma_1^2=\sigma_2^2"
        h1 = r"\sigma_1^2>\sigma_2^2"

    else:
        tail = "left"
        h0 = r"\sigma_1^2=\sigma_2^2"
        h1 = r"\sigma_1^2<\sigma_2^2"

    # --------------------------------------------------
    # F-TEST CALCULATIONS
    # --------------------------------------------------

    if tail == "two":

        # Place the larger sample variance in the numerator.

        if s1_2 >= s2_2:
            numerator = s1_2
            denominator = s2_2
            df1 = int(n1) - 1
            df2 = int(n2) - 1

        else:
            numerator = s2_2
            denominator = s1_2
            df1 = int(n2) - 1
            df2 = int(n1) - 1

        statistic = numerator / denominator

        formula = (
            r"F=\frac{\text{Larger sample variance}}"
            r"{\text{Smaller sample variance}}"
        )

        substitution = (
            f"{numerator:.6g} / {denominator:.6g}"
        )

        # Upper-tail critical value at alpha/2.

        critical = [
            float(
                f_dist.ppf(1 - alpha / 2, df1, df2)
            )
        ]

        # Two-tailed p-value.

        pvalue = min(
            1.0,
            2 * float(
                f_dist.sf(statistic, df1, df2)
            )
        )

        # The graph shows the upper-tail component, p/2.

        pvalue_plot = pvalue / 2

    else:

        # Preserve sample order for directional tests.

        df1 = int(n1) - 1
        df2 = int(n2) - 1

        statistic = s1_2 / s2_2

        formula = r"F=\frac{s_1^2}{s_2^2}"

        substitution = (
            f"{s1_2:.6g} / {s2_2:.6g}"
        )

        pvalue_plot = None

        if tail == "right":

            critical = [
                float(
                    f_dist.ppf(1 - alpha, df1, df2)
                )
            ]

            pvalue = float(
                f_dist.sf(statistic, df1, df2)
            )

        else:

            critical = [
                float(
                    f_dist.ppf(alpha, df1, df2)
                )
            ]

            pvalue = float(
                f_dist.cdf(statistic, df1, df2)
            )

    # --------------------------------------------------
    # CONCLUSION
    # --------------------------------------------------

    if tail == "two":

        conclusion = (
            "There is sufficient statistical evidence that the two "
            "population variances differ."
            if pvalue <= alpha
            else
            "There is insufficient statistical evidence to conclude "
            "that the two population variances differ."
        )

    elif tail == "right":

        conclusion = (
            "There is sufficient statistical evidence that population "
            "variance 1 is greater than population variance 2."
            if pvalue <= alpha
            else
            "There is insufficient statistical evidence that "
            "population variance 1 is greater than population variance 2."
        )

    else:

        conclusion = (
            "There is sufficient statistical evidence that population "
            "variance 1 is smaller than population variance 2."
            if pvalue <= alpha
            else
            "There is insufficient statistical evidence that "
            "population variance 1 is smaller than population variance 2."
        )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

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
        "right" if tail == "two" else tail,
        pvalue,
        critical,
        conclusion,
        pvalue_plot=pvalue_plot
    )


# ==================================================
# PROCEDURE 2: ONE-WAY ANOVA
# ==================================================

else:

    st.header("One-way ANOVA: Testing Multiple Population Means")

    st.markdown("""
    **Use when:** comparing the means of three or more
    independent populations or groups.
    """)

    st.info(
        "One-way ANOVA is always a right-tailed test. "
        "A significant result indicates that at least one "
        "population mean differs."
    )

    k = st.selectbox(
        "Number of groups",
        [3, 4, 5, 6, 7, 8],
        index=0,
        key="anova_k"
    )

    st.markdown("**Enter the observations for each group.**")
    st.caption(
        "Enter at least two numeric observations per group, "
        "separated by commas or new lines."
    )

    raw_groups = []

    for i in range(k):

        if i % 2 == 0:
            columns = st.columns(2)

        with columns[i % 2]:

            default_values = {
                0: "12, 14, 15, 13, 16",
                1: "18, 17, 19, 16, 20",
                2: "22, 21, 24, 23, 20",
                3: "15, 16, 14, 17, 18",
                4: "25, 23, 24, 26, 22",
                5: "19, 20, 18, 21, 22",
                6: "28, 27, 29, 26, 30",
                7: "32, 31, 30, 33, 34"
            }

            raw = st.text_area(
                f"Group {i+1} observations",
                default_values[i],
                key=f"anova_group_{i+1}"
            )

            raw_groups.append(raw)

    groups = []

    try:

        for i, raw in enumerate(raw_groups):
            values = parse_values(raw, f"Group {i+1}")
            groups.append(values)

    except ValueError as e:
        st.error(str(e))
        st.stop()

    # ANOVA calculations

    sample_sizes = [len(g) for g in groups]
    means = [float(np.mean(g)) for g in groups]
    variances = [float(np.var(g, ddof=1)) for g in groups]

    total_n = sum(sample_sizes)
    grand_mean = float(
        np.sum([np.sum(g) for g in groups]) / total_n
    )

    ss_between = sum(
        len(g) * (np.mean(g) - grand_mean) ** 2
        for g in groups
    )

    ss_within = sum(
        np.sum((g - np.mean(g)) ** 2)
        for g in groups
    )

    ss_total = ss_between + ss_within

    df_between = k - 1
    df_within = total_n - k

    ms_between = ss_between / df_between
    ms_within = ss_within / df_within

    if ms_within <= 0:
        st.error(
            "Within-group variation is zero. "
            "The F statistic cannot be calculated."
        )
        st.stop()

    statistic = ms_between / ms_within

    pvalue = float(
        f_dist.sf(statistic, df_between, df_within)
    )

    critical = [
        float(
            f_dist.ppf(
                1 - alpha,
                df_between,
                df_within
            )
        )
    ]

    # Hypotheses

    h0 = (
        r"\mu_1=\mu_2=\cdots=\mu_k"
    )

    h1 = (
        r"\text{At least one population mean differs}"
    )

    # Results

    st.subheader("Group summaries")

    summary = pd.DataFrame({
        "Group": [f"Group {i+1}" for i in range(k)],
        "Sample size": sample_sizes,
        "Sample mean": means,
        "Sample variance": variances
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    with st.expander("Show ANOVA calculations"):

        st.write(f"Total number of observations: N = {total_n}")
        st.write(f"Grand mean = {grand_mean:.6g}")

        st.latex(
            r"SS_B=\sum_{i=1}^{k}n_i(\bar X_i-\bar X)^2"
        )

        st.write(f"Between-group sum of squares = {ss_between:.6g}")

        st.latex(
            r"SS_W=\sum_{i=1}^{k}\sum_{j=1}^{n_i}"
            r"(X_{ij}-\bar X_i)^2"
        )

        st.write(f"Within-group sum of squares = {ss_within:.6g}")

        st.write(f"Total sum of squares = {ss_total:.6g}")

    # ANOVA table

    st.subheader("ANOVA table")

    anova_table = pd.DataFrame({
        "Source of variation": [
            "Between groups",
            "Within groups",
            "Total"
        ],
        "Sum of squares": [
            ss_between,
            ss_within,
            ss_total
        ],
        "Degrees of freedom": [
            df_between,
            df_within,
            total_n - 1
        ],
        "Mean square": [
            ms_between,
            ms_within,
            np.nan
        ],
        "F statistic": [
            statistic,
            np.nan,
            np.nan
        ]
    })

    st.dataframe(
        anova_table,
        use_container_width=True,
        hide_index=True
    )

    formula = (
        r"F=\frac{MS_B}{MS_W}"
        r"=\frac{SS_B/(k-1)}{SS_W/(N-k)}"
    )

    substitution = (
        f"{ms_between:.6g} / {ms_within:.6g}"
    )

    conclusion = (
        "There is insufficient statistical evidence to conclude "
        "that the population means are not all equal."
    )

    if pvalue <= alpha:
        conclusion = (
            "There is sufficient statistical evidence that at least "
            "one population mean differs from the others. "
            "ANOVA does not identify which groups differ; "
            "a suitable post-hoc test is needed."
        )

    display_results(
        "One-way ANOVA",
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
        critical,
        conclusion
    )

    st.markdown("### Assumptions of one-way ANOVA")

    st.markdown("""
    1. Observations are independent within and between groups.
    2. The populations (or model residuals) are approximately normal.
    3. Population variances are approximately equal.
    4. The dependent variable is quantitative.

    **Important:** If ANOVA is statistically significant, use a
    suitable post-hoc procedure, such as Tukey's HSD, to identify
    which group means differ.
    """)
    with st.expander("LICENSE", expanded=False):
    st.markdown("""
    F TEST SIMULATOR
    
    **Copyright (c) 2026 Zakir Hussain**
    
    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:
    
    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.
    
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
    
    **Zakir Hussain**
    \nGovernment College of Management Science, Dir KPK Pakistan.
    \nEmail: zakk.services01@gmail.com
""")
