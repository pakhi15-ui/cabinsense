
**Road**

| Metric | base | lora |
|---|---|---|
| Strict JSON | 0.835 | 1.000 |
| Schema-valid | 0.995 | 1.000 |
| Hazard F1 (type+position) | 0.219 | 0.565 |
| Hazard F1 (type) | 0.332 | 0.634 |
| Hallucinated hazards ↓ | 0.533 | 0.119 |
| Risk accuracy | 0.355 | 0.780 |
| Weather accuracy | 0.570 | 0.825 |
| Time-of-day accuracy | 0.710 | 0.890 |

**Cabin**

| Metric | base | lora |
|---|---|---|
| Strict JSON | 1.000 | 1.000 |
| Schema-valid | 0.975 | 1.000 |
| Driver-state accuracy | 0.320 | 0.820 |
| Driver-state macro-F1 | 0.256 | 0.818 |
| Distraction F1 | 0.800 | 0.958 |
| Risk accuracy | 0.665 | 0.875 |
