---
title: Claim frequency GLM vs XGBoost
emoji: 🚗
colorFrom: blue
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
short_description: Motor claim frequency from a Poisson GLM and XGBoost
---

# Claim frequency: GLM vs XGBoost

A FastAPI service in Docker. Enter a motor insurance policy and compare the
expected number of claims in one policy year from a Poisson GLM and an XGBoost
model (Poisson objective).

- Web page: `/`
- API documentation: `/docs`
- Source code, notebooks and tests: https://github.com/vujadinovic/glms_in_insurance

**Note on the data.** The models use a much smaller subset of the dataset
(7,038 one-year policies) because of an unusual pattern in the claim counts.
I am in contact with the authors of the dataset. The predictions are a demo,
not a real tariff.

This Space is deployed automatically by GitHub Actions from the repository above.
