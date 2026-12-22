# WFLW detection geometry report

Source: [WFLW](https://wywu.github.io/projects/LAB/WFLW.html) / [OpenMMLab mirror](https://download.openmmlab.com/mmpose/datasets/wflw_annotations.tar).
License: CC BY-NC 4.0 for extended WFLW / LaPa (see `opentrack/neuralnet-tracker-traincode/license.md`); non-commercial research use only.

| Subset | n | nose x p1..p99 | nose y p1..p99 | nose vis | eye AR p50 | mouth p50/p95 | face diag p50 |
|---|---:|---|---|---:|---:|---|---:|
| test | 2482 | 0.1817..0.8341 | 0.3722..0.6794 | 1.000 | 0.343 | 0.3936/0.9706 | 170.5798 |
| test_blur | 770 | 0.1974..0.8347 | 0.3721..0.7194 | 1.000 | 0.3168 | 0.3776/0.9146 | 131.218 |
| test_expression | 314 | 0.1844..0.8095 | 0.3277..0.6218 | 1.000 | 0.3017 | 0.7809/1.5106 | 182.7222 |
| test_illumination | 694 | 0.1859..0.8337 | 0.3753..0.6875 | 1.000 | 0.3553 | 0.3748/0.8281 | 167.2139 |
| test_largepose | 326 | 0.1557..0.8586 | 0.396..0.7309 | 1.000 | 0.4103 | 0.5588/1.3875 | 177.8306 |
| test_makeup | 204 | 0.2166..0.7582 | 0.3883..0.6466 | 1.000 | 0.3602 | 0.4158/0.8261 | 206.0659 |
| test_occlusion | 736 | 0.1965..0.8198 | 0.3692..0.6817 | 1.000 | 0.3475 | 0.3781/1.0075 | 166.9188 |
| train | 7418 | 0.2004..0.8083 | 0.406..0.6744 | 1.000 | 0.3407 | 0.3699/0.7125 | 177.2099 |

Use: hard-slice nose x/y ranges set geometry reject bounds; eye/mouth ranges validate calibration defaults; pose offset bounds inform jump rejection.
