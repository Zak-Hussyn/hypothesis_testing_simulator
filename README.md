# Interactive F Test Simulator

A Streamlit teaching application for undergraduate students who are studying Statistics. It covers testing of hypothesis about equality of two population variances and ANOVA procedures, with critical-value and p-value methods and Plotly distribution graphics.

## Included procedures
- Hypothesis testing about equality of two population variances
- Analysis of variance (ANOVA)

## About the Project
Understanding hypothesis testing requires more than calculating a test statistic. Students must also understand how hypotheses are formulated, how the appropriate test statistic is calculated, how rejection regions are determined, and how statistical evidence is interpreted.
The F-Test Simulator was developed to make these concepts more accessible through an interactive learning environment.
Students can enter their own observations or summary statistics, select the appropriate alternative hypothesis, choose a significance level, and explore the results using both the critical-value and p-value approaches.
The application also provides graphical representations of the F-distribution to help students understand rejection regions and the location of the observed F-statistic.

## Statistical notes and limitations
- The classical F-test for two population variances is sensitive to non-normality.
- The one-way ANOVA procedure assumes independent observations and approximately equal population variances.
- The current ANOVA procedure does not include automatic post-hoc comparisons.
- The application focuses on classical parametric F-tests and does not currently implement alternatives such as Welch's ANOVA or Levene's test.

## Developer
### Zakir Hussain
Government College of Management Sciences, Dir Upper, Khyber Pakhtunkhwa, Pakistan.
Developed as an educational initiative to support the teaching and learning of Statistics through interactive computational tools.

## License
- This project is available for educational and learning purposes. A formal open-source license can be added to the repository if redistribution and reuse permissions are to be specified.


## Run locally
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a GitHub account and a new **public** repository.
2. Upload `app.py` and `requirements.txt` to the repository root.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select the repository, branch, and `app.py`.
5. Deploy. Streamlit will provide a public URL that can be shared with students.
6. After updates are pushed to GitHub, the deployed app will normally rebuild automatically.

No API key or secret is required. Do not upload student-identifiable or confidential data to a public demo app.
